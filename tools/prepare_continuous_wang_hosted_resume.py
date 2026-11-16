"""Prepare a local notebook that resumes a completely preserved private Wang session."""

import argparse
import ast
import json
from pathlib import Path
import re

from tools import continuous_wang_hosted_loop as loop
from tools import review_continuous_wang_hosted as review
from tools import watch_continuous_wang_hosted as watch
from tools.kaggle_parallel_vision import notebook_fingerprint, state_lock
from tools.propose_final_wang_fit import bind, checked, require, save
from tools.windows_artifact_inventory import WindowsArtifactInventory


SCHEMA = 'continuous_wang_hosted_resume_preparation_v1'


def validate_mount(ref, mount):
    match = watch.REF.fullmatch(ref)
    require(match is not None, 'Use the prior exact owner/notebook reference')
    owner, slug = match.groups()
    choices = (f'/kaggle/input/{slug}/wang_fit', f'/kaggle/input/notebooks/{owner}/{slug}/wang_fit')
    require(mount in choices, 'Use the canonical wang_fit mount for the exact prior notebook output')
    return mount


def notebook_assignments(contents):
    document = json.loads(contents)
    cells = [cell for cell in document['cells'] if cell['cell_type'] == 'code']
    require(len(cells) == 1, 'Use the registered one-cell continuous notebook')
    source = cells[0]['source']
    tree = ast.parse(source if isinstance(source, str) else ''.join(source))
    contract = {}
    for statement in tree.body:
        if not isinstance(statement, ast.Assign):
            continue
        for target in statement.targets:
            if isinstance(target, ast.Name) and target.id in ('PAYLOAD', 'PAYLOAD_SHA256', 'RESUME_FROM'):
                require(target.id not in contract and isinstance(statement.value, ast.Constant)
                        and isinstance(statement.value.value, str), 'The bootstrap assignment differs')
                contract[target.id] = statement.value.value
    require(set(contract) == {'PAYLOAD', 'PAYLOAD_SHA256', 'RESUME_FROM'}, 'The bootstrap identity is incomplete')
    return contract


def patch_notebook(contents, input_capsule, mount):
    source = notebook_assignments(contents)
    require(source == dict(PAYLOAD=Path(input_capsule['path']).name, PAYLOAD_SHA256=input_capsule['sha256'],
                           RESUME_FROM=''), 'The original notebook does not bind the same frozen input capsule')
    before = json.dumps('RESUME_FROM = ""')[1:-1].encode()
    after = json.dumps(f'RESUME_FROM = "{mount}"')[1:-1].encode()
    require(contents.count(before) == 1, 'The original resume line must occur exactly once')
    patched = contents.replace(before, after, 1)
    require(notebook_assignments(patched) == dict(source, RESUME_FROM=mount),
            'Only the previously empty resume path may change')
    return patched


def validate_prepared(path):
    """Read-only provenance a future watcher can use when checking the new exact version."""
    receipt = bind(path)
    value = checked(receipt)
    checkpoint = value['required_checkpoint_attachment']
    recover_saved_snapshot = value.get('recovery_only_if_editor_stopped', False)
    require(value['schema'] == SCHEMA and value['status'] == 'prepared_offline'
            and value['task'] in watch.OWNERS and type(recover_saved_snapshot) is bool
            and checkpoint['owner'] == value['target_owner'] == watch.owner_for(value['task'], checkpoint['ref']),
            'Use an offline resume preparation for the assigned task owner')
    handoff, tasks = watch.validate_handoff(value['handoff']['path'])
    original = tasks[value['task']]
    require(handoff == value['handoff'] and value['input_capsule'] == original['input_capsule']
            and value['original_notebook'] == original['notebook']
            and type(checkpoint['version']) is int and checkpoint['version'] > 0
            and checkpoint['ref'].split('/')[0] == value['target_owner']
            and checkpoint['is_private'] is True,
            'Resume package was moved to a different study, owner or private source')
    mount = validate_mount(checkpoint['ref'], value['resume_from'])
    before = Path(original['notebook']['path']).read_bytes()
    output = Path(value['notebook']['path'])
    require(bind(output) == value['notebook'] and output.read_bytes() == patch_notebook(
                before, original['input_capsule'], mount)
            and notebook_fingerprint(output.read_text(encoding='utf-8')) == value['notebook_fingerprint'],
            'The resume notebook changed after preparation')
    prior = value['previous_resume']
    if prior:
        checked(prior)
    origin = checked(value['exact_run'])
    replay = checked(value['source_review'])
    dataset = verify_origin(value['task'], handoff, original, origin, replay, prior['path'] if prior else None)
    require(dataset == value['required_input_dataset'] and replay['inventory'] == value['source_inventory']
            and checkpoint['ref'] == origin['ref'] and checkpoint['version'] == origin['version']
            and replay['local_objective_registration'] == checked(handoff)['objective']
            and verify_checkpoint(origin, replay, recover_saved_snapshot=recover_saved_snapshot)
            == value['checkpoint_files_sha256'],
            'Linked release, private attachments or interrupted checkpoint changed')
    return receipt, value


def verify_origin(task, handoff, original, attempt, source_review, previous_resume):
    ref, version = attempt['ref'], attempt['version']
    owner = watch.owner_for(task, ref)
    require(watch.REF.fullmatch(ref) and ref.split('/')[0] == attempt['owner'] == owner
            and type(version) is int and version > 0 and attempt['task'] == task
            and attempt['private_gpu'] is True and attempt['handoff'] == handoff,
            'Use the official private exact run of the assigned owner')
    expected = notebook_fingerprint(Path(original['notebook']['path']).read_text(encoding='utf-8'))
    if previous_resume:
        pointer, lineage = validate_prepared(previous_resume)
        require(lineage['task'] == task and lineage['handoff'] == handoff
                and lineage['input_capsule'] == original['input_capsule'],
                'Previous resume proof belongs to another task or capsule')
        require(attempt.get('resume_preparation') in (None, pointer), 'The exact saved run declares another lineage')
        parent = lineage['required_checkpoint_attachment']
        require(ref != parent['ref'] or version > parent['version'], 'A resumed run must have a new saved identity')
        expected = lineage['notebook_fingerprint']
    require(attempt['source_fingerprint'] == expected, 'Official prior notebook source does not match the sealed code')
    dataset = attempt['input_readback']
    file = dataset['payload']
    local = Path(original['input_capsule']['path'])
    require(attempt['dataset'] == dataset['dataset'] and dataset['version'] == 1 and dataset['is_private'] is True
            and dataset['files'] == 1 and file == dict(remote_name=local.name, bytes=local.stat().st_size,
                                                       sha256=original['input_capsule']['sha256']),
            'The saved run lacks a verified readback of the same private capsule')
    require(source_review['schema'] == review.SCHEMA and source_review['task'] == task
            and source_review['input_capsule'] == original['input_capsule']
            and source_review['package_sha256'] == original['input_capsule']['sha256']
            and source_review['kaggle_ref'] == ref and source_review['kaggle_version'] == version
            and source_review['whole_version_preserved'] is True
            and source_review['verified_disposition'] is None and source_review['final_release_complete'] is False,
            'Need the complete independent review of a stopped run without accepted R10')
    return dict(ref=dataset['dataset'], version=dataset['version'], is_private=True)


def verify_checkpoint(exact, source_review, *, recover_saved_snapshot=False):
    inventory_ref = source_review['inventory']
    checked(inventory_ref)
    path = Path(inventory_ref['path'])
    job = watch.expected_job(exact['task'], exact['ref'])
    archive = WindowsArtifactInventory(path, job, dict(version_number=exact['version']), path.parent.parent)
    status = archive.value['session_status']
    require(archive.value['backup_complete'] is True and archive.value['listing_stale'] is False
            and not archive.unavailable and status in ('COMPLETE', 'CANCELLED', 'CANCEL_ACKNOWLEDGED'),
            'The previous exact version must be stopped and its entire output preserved')
    names = ('source_identity.json', 'optimization/checkpoint.json')
    archived = [archive.verified.get('wang_fit/'+name) for name in names]
    require(all(archived), 'The verified backup needs its source identity and optimizer checkpoint')
    identity, state = [watch.read(file) for file in archived]
    package = source_review['input_capsule']['sha256']
    require(identity == dict(task=exact['task'], package_sha256=package,
                             objective=source_review['local_objective_registration']['sha256'])
            and state['schema'] == loop.SCHEMA and state['task'] == exact['task']
            and state['incarnation'] == package and state['final'] is None
            and state['pending'] == source_review['pending'],
            'Captured checkpoint differs from the independently verified unfinished fit')
    pause = archive.verified.get('wang_fit/paused_checkpoint.json')
    if recover_saved_snapshot:
        pending = state['pending']
        require(status == 'COMPLETE' and pause is None and isinstance(pending, dict)
                and set(pending) == {'parameters', 'repeat_ids'}
                and isinstance(pending['parameters'], dict) and bool(pending['parameters'])
                and pending['repeat_ids'] in (list(loop.R1), list(loop.R3), list(loop.R10)),
                'Snapshot recovery requires a completed export with an independently verified pending trial and no pause marker')
        specification = state.get('specification')
        require(isinstance(specification, str) and re.fullmatch(r'[0-9a-f]{64}', specification) is not None
                and source_review.get('checkpoint_specification_validation') in (
                    'exact_local_recomputation', 'exact_worker_digest_with_equivalent_no_image_arm'),
                'Snapshot recovery requires independent verification of the exact optimizer specification')
    elif status == 'COMPLETE':
        require(pause is not None and watch.read(pause).get('status') == 'session_checkpoint_saved',
                'A completed version without the registered pause marker cannot be resumed')
    require(bind(path) == inventory_ref, 'The exact backup inventory changed')
    return {name: archive.files['wang_fit/'+name]['sha256'] for name in names}


def prepare(handoff, review_receipt, exact_run, mount, output, *, previous_resume=None, recover_saved_snapshot=False):
    handoff_ref, tasks = watch.validate_handoff(handoff)
    review_ref, exact_ref = bind(review_receipt), bind(exact_run)
    source_review, attempt = checked(review_ref), checked(exact_ref)
    task = source_review['task']
    require(task in tasks and source_review['local_objective_registration'] == checked(handoff_ref)['objective'],
            'The previous replay uses a different task or local objective')
    original = tasks[task]
    dataset = verify_origin(task, handoff_ref, original, attempt, source_review, previous_resume)
    checkpoint_files = verify_checkpoint(attempt, source_review, recover_saved_snapshot=recover_saved_snapshot)
    mount = validate_mount(attempt['ref'], mount)
    output = Path(output).resolve()
    require(not output.exists(), 'Use a fresh offline preparation folder')
    contents = patch_notebook(Path(original['notebook']['path']).read_bytes(), original['input_capsule'], mount)
    with state_lock(output):
        output.mkdir(parents=True, exist_ok=False)
        action = 'recover_if_editor_stopped' if recover_saved_snapshot else 'resume'
        notebook = output/f"{Path(original['notebook']['path']).stem}_{action}_after_v{attempt['version']}.ipynb"
        notebook.write_bytes(contents)
        return save(output/'resume.json', dict(
            schema=SCHEMA, status='prepared_offline', task=task, target_owner=attempt['owner'], handoff=handoff_ref,
            original_notebook=original['notebook'], notebook=bind(notebook),
            notebook_fingerprint=notebook_fingerprint(contents.decode('utf-8')), input_capsule=original['input_capsule'],
            required_input_dataset=dataset, required_checkpoint_attachment=dict(
                ref=attempt['ref'], version=attempt['version'], owner=attempt['owner'], is_private=True),
            resume_from=mount, exact_run=exact_ref, source_review=review_ref,
            source_inventory=source_review['inventory'], checkpoint_files_sha256=checkpoint_files,
            previous_resume=bind(previous_resume) if previous_resume else None, source=bind(__file__),
            recovery_only_if_editor_stopped=recover_saved_snapshot,
            remote_submissions=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('handoff', 'review-receipt', 'exact-run', 'output', 'previous-resume'):
        parser.add_argument('--' + field, type=Path, required=field != 'previous-resume')
    parser.add_argument('--mount', required=True)
    parser.add_argument('--recover-saved-snapshot', action='store_true',
                        help='Prepare local recovery from a COMPLETE export without a pause marker. Use only after the editor has stopped.')
    args = parser.parse_args()
    print(json.dumps(prepare(args.handoff, args.review_receipt, args.exact_run, args.mount, args.output,
                             previous_resume=args.previous_resume,
                             recover_saved_snapshot=args.recover_saved_snapshot), ensure_ascii=False))


if __name__ == '__main__':
    main()
