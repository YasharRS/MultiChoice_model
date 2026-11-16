"""Verify that a recovered Wang version retained the exact native and optimizer history."""

from argparse import ArgumentParser
from pathlib import Path, PurePosixPath

from tools import continuous_wang_hosted_loop as loop
from tools import prepare_continuous_wang_hosted_resume as resume
from tools import review_continuous_wang_hosted as review
from tools import watch_continuous_wang_hosted as watch
from tools.propose_final_wang_fit import bind, checked, read, require, save
from tools.windows_artifact_inventory import WindowsArtifactInventory


def checkpoint_prefix(parent, child):
    identities = ('schema', 'task', 'incarnation', 'specification')
    require(parent['schema'] == loop.SCHEMA and parent['final'] is None
            and all(parent[key] == child[key] for key in identities),
            'Recovered optimizer belongs to another study or capsule')
    previous, recovered = parent['waves'], child['waves']
    require(len(recovered) >= len(previous), 'Recovery lost earlier R1 waves')
    for index, earlier in enumerate(previous):
        later = recovered[index]
        if earlier['records'] or index != len(previous) - 1:
            require(later == earlier, 'Recovery modified a previous wave or its measured R1 cost')
        else:
            require({k: v for k, v in later.items() if k != 'records'} ==
                    {k: v for k, v in earlier.items() if k != 'records'}
                    and len(later['records']) <= 1, 'Recovery changed the outstanding R1 proposal')
    for key in ('R3', 'R10_attempts'):
        require(child[key][:len(parent[key])] == parent[key], 'Recovery altered a saved paired confirmation')


def preserved_prefix(parent_files, child_files):
    def protected(name):
        return (name == 'wang_fit/source_identity.json'
                or name.startswith(('wang_fit/optimization/evaluations/', 'wang_fit/native/')))

    previous = {name: item['sha256'] for name, item in parent_files.items() if protected(name)}
    require('wang_fit/source_identity.json' in previous, 'The parent snapshot is missing its source identity')
    for name, fingerprint in previous.items():
        require(child_files.get(name, {}).get('sha256') == fingerprint,
                f'Recovery lost or rewrote a previously saved artifact: {name}')
    return len(previous), sum(protected(name) and name not in previous for name in child_files)


def inventory(reference, task, ref, version):
    descriptor = checked(reference)
    require(descriptor['backup_complete'] is True and descriptor['listing_stale'] is False,
            'Both exact native inventories must be fully preserved')
    path = Path(reference['path'])
    store = WindowsArtifactInventory(path, watch.expected_job(task, ref), dict(version_number=version), path.parent.parent)
    require(not store.unavailable and bind(path) == reference, 'The complete exact-version inventory changed')
    return store


def snapshot_artifacts(store):
    """Keep sealed science, excluding working logs that an editor can append to."""
    names = {'wang_fit/source_identity.json'}
    for name in store.files:
        if name.startswith('wang_fit/optimization/evaluations/'):
            names.add(name)
        if not name.startswith('wang_fit/native/'):
            continue
        proof_path = PurePosixPath(name)
        if proof_path.name == 'complete.json' and name.startswith('wang_fit/native/trials/'):
            names.add(name)
        if proof_path.name != 'verified.json':
            continue
        proof = read(store.verified[name])
        activity = PurePosixPath(proof['activity'])
        require(not activity.is_absolute() and '..' not in activity.parts,
                'A sealed activity path escaped its original batch')
        activity = proof_path.parent / activity
        raw = activity.as_posix()
        arguments = (activity.parent / 'runtime_arguments.json').as_posix()
        require(store.files[raw]['sha256'] == proof['activity_sha256']
                and store.files[arguments]['sha256'] == proof['argument_receipt_sha256'],
                'Batch checkpoint and native file hashes disagree')
        names.update((name, raw, arguments))
    return {name: store.files[name] for name in names}


def audit_snapshot(saved_parent, parent_review, saved_child, child_review, output):
    """Compare two independently audited saves of the same unmodified notebook."""
    receipts = [bind(path) for path in (saved_parent, parent_review, saved_child, child_review)]
    older, first, newer, second = (checked(ref) for ref in receipts)
    task, ref = older['task'], older['ref']
    handoff, items = watch.validate_handoff(older['handoff']['path'])
    capsule = items[task]['input_capsule']
    fingerprint = watch.notebook_fingerprint(Path(items[task]['notebook']['path']).read_text(encoding='utf-8'))
    objective = checked(handoff)['objective']
    for pinned, result in ((older, first), (newer, second)):
        dataset = pinned['input_readback']
        require(pinned['task'] == result['task'] == task and pinned['ref'] == result['kaggle_ref'] == ref
                and pinned['handoff'] == handoff and pinned['owner'] == watch.owner_for(task, ref)
                and pinned['source_fingerprint'] == fingerprint and pinned['private_gpu'] is True
                and pinned.get('resume_preparation') is None and pinned['dataset'] == dataset['dataset']
                and dataset['is_private'] is True and dataset['version'] == 1 and dataset['files'] == 1
                and dataset['payload']['sha256'] == capsule['sha256']
                and result['schema'] == review.SCHEMA and result['whole_version_preserved'] is True
                and result['input_capsule'] == capsule and result['local_objective_registration'] == objective
                and type(pinned['version']) is int and pinned['version'] == result['kaggle_version'],
                'A snapshot does not bind the exact original private notebook and independent replay')
    require(newer['version'] > older['version'] > 0 and newer['dataset'] == older['dataset'],
            'Compare two ordered saves of the same exact original input')
    stores = [inventory(result['inventory'], task, ref, result['kaggle_version']) for result in (first, second)]
    previous, current = (read(store.verified['wang_fit/optimization/checkpoint.json']) for store in stores)
    checkpoint_prefix(previous, current)
    old_files, current_files = (snapshot_artifacts(store) for store in stores)
    unchanged, additional = preserved_prefix(old_files, current_files)
    require(all(bind(receipt['path']) == receipt for receipt in (*receipts, first['inventory'], second['inventory'])),
            'A reviewed snapshot changed during the append-only audit')
    return save(output, dict(schema='continuous_wang_save_snapshot_extension_v1',
                status='verified_append_only_optimizer_and_native_evidence', source=bind(__file__), task=task, ref=ref,
                parent_version=older['version'], child_version=newer['version'], parent_exact=receipts[0],
                parent_review=receipts[1], child_exact=receipts[2], child_review=receipts[3],
                previously_sealed_artifacts_retained=unchanged, newly_sealed_artifacts=additional,
                newly_resolved_R1=sum(bool(w['records']) for w in current['waves']) -
                                  sum(bool(w['records']) for w in previous['waves']),
                newly_resolved_R3=len(current['R3'])-len(previous['R3']),
                newly_resolved_R10=len(current['R10_attempts'])-len(previous['R10_attempts']),
                final_disposition=second['verified_disposition'], new_remote_submissions=0))


def audit(preparation, saved_child, child_review, output):
    prepared, plan = resume.validate_prepared(preparation)
    adopted, verified = bind(saved_child), bind(child_review)
    child, result = checked(adopted), checked(verified)
    parent = plan['required_checkpoint_attachment']
    task, ref, version = plan['task'], child['ref'], child['version']
    require(child['task'] == task and child['owner'] == plan['target_owner'] == watch.owner_for(task, ref)
            and type(version) is int and version > 0 and (ref != parent['ref'] or version > parent['version'])
            and child['private_gpu'] is True and child['handoff'] == plan['handoff']
            and child['source_fingerprint'] == plan['notebook_fingerprint'] and child['resume_preparation'] == prepared,
            'The saved recovery does not bind the verified local preparation')
    attachment = child['parent_kernel_attachment']
    parent_version = attachment['version']
    require(attachment['ref'] == parent['ref'] and (parent_version is None or
            type(parent_version) is int and parent_version == parent['version']),
            'The recovered notebook mounted another prior version')
    dataset = child['input_readback']
    capsule = plan['input_capsule']
    payload = Path(capsule['path'])
    require(child['dataset'] == dataset['dataset'] == plan['required_input_dataset']['ref']
            and dataset['is_private'] is True and dataset['version'] == plan['required_input_dataset']['version']
            and dataset['files'] == 1 and dataset['payload'] == dict(remote_name=payload.name,
                bytes=payload.stat().st_size, sha256=capsule['sha256']), 'The private input changed during recovery')
    parent_review = checked(plan['source_review'])
    require(result['schema'] == review.SCHEMA and result['task'] == task
            and result['kaggle_ref'] == ref and result['kaggle_version'] == version
            and result['whole_version_preserved'] is True and result['input_capsule'] == capsule
            and result['local_objective_registration'] == parent_review['local_objective_registration'],
            'The independent native replay belongs to another exact run or objective')

    original = inventory(plan['source_inventory'], task, parent['ref'], parent['version'])
    later = inventory(result['inventory'], task, ref, version)
    key = 'wang_fit/optimization/checkpoint.json'
    previous_state, recovered_state = (read(store.verified[key]) for store in (original, later))
    checkpoint_prefix(previous_state, recovered_state)
    unchanged, additional = preserved_prefix(original.files, later.files)
    require(bind(plan['source_inventory']['path']) == plan['source_inventory']
            and bind(result['inventory']['path']) == result['inventory']
            and bind(saved_child) == adopted and bind(child_review) == verified,
            'A source record changed during the lineage audit')
    return save(output, dict(schema='continuous_wang_exact_resume_lineage_v1', status='verified_retained_checkpoint',
                source=bind(__file__), preparation=prepared, parent_private_checkpoint=parent,
                exact_child=adopted, independent_child_review=verified, child_ref=ref, child_version=version,
                versioned_attachment_visible=attachment['version'] is not None,
                retained_artifact_hashes=unchanged, additional_artifacts=additional,
                parent_R1_waves=len(previous_state['waves']), child_R1_waves=len(recovered_state['waves']),
                final_disposition=result['verified_disposition'], new_remote_submissions=0))


def main():
    parser = ArgumentParser(description=__doc__)
    parent = parser.add_mutually_exclusive_group(required=True)
    parent.add_argument('--preparation', type=Path)
    parent.add_argument('--saved-parent', type=Path)
    parser.add_argument('--parent-review', type=Path)
    for key in ('saved-child', 'child-review', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    arg = parser.parse_args()
    if arg.preparation:
        require(arg.parent_review is None, 'A prepared recovery already binds its parent review')
        result = audit(arg.preparation, arg.saved_child, arg.child_review, arg.output)
    else:
        require(arg.parent_review is not None, 'Supply the independent review of the earlier saved version')
        result = audit_snapshot(arg.saved_parent, arg.parent_review, arg.saved_child, arg.child_review, arg.output)
    print(result)


if __name__ == '__main__':
    main()
