"""Merge one independently verified hosted Wang save into a new optimizer history."""

from argparse import ArgumentParser
from pathlib import Path

from tools import merge_continuous_wang_hosted_feedback as feedback
from tools import review_continuous_wang_hosted as review
from tools import watch_continuous_wang_hosted as watch
from tools.propose_final_wang_fit import SCHEMA, TASKS, bind, checked, read, require, save


STATUS_SCHEMA = 'continuous_wang_hosted_snapshot_finalizer_v1'
LINEAGE_SCHEMA = 'continuous_wang_save_snapshot_extension_v1'


def scoped(ref, directory, name):
    """Open only the receipt at the expected, resolved evidence location."""
    expected = directory / name
    require(expected.resolve() == expected and ref['path'] == str(expected),
            f'Receipt escapes its expected task scope: {name}')
    return checked(ref)


def pinned_snapshot(pin_ref, review_ref, pin_folder, review_folder, task, handoff, objective, item):
    pin = scoped(pin_ref, pin_folder, 'exact_saved_run.json')
    result = scoped(review_ref, review_folder, 'review.json')
    ref, version = pin['ref'], pin['version']
    owner = watch.owner_for(task, ref)
    capsule = item['input_capsule']
    notebook = Path(item['notebook']['path'])
    fingerprint = watch.notebook_fingerprint(notebook.read_text(encoding='utf-8'))
    input_copy = pin['input_readback']
    require(watch.REF.fullmatch(ref) and ref.split('/')[0] == pin['owner'] == owner
            and pin['task'] == result['task'] == task and pin['handoff'] == handoff
            and type(version) is int and version > 0 and result['kaggle_version'] == version
            and result['kaggle_ref'] == ref and pin['private_gpu'] is True
            and pin.get('resume_preparation') is None and pin['source_fingerprint'] == fingerprint
            and input_copy['is_private'] is True and input_copy['files'] == input_copy['version'] == 1
            and input_copy['dataset'] == pin['dataset']
            and input_copy['payload'] == dict(remote_name=Path(capsule['path']).name,
                bytes=Path(capsule['path']).stat().st_size, sha256=capsule['sha256'])
            and result['schema'] == review.SCHEMA and result['whole_version_preserved'] is True
            and result['local_objective_registration'] == objective and result['objective'] == objective['sha256']
            and result['input_capsule'] == capsule and result['package_sha256'] == capsule['sha256'],
            'Saved source, private input, exact version or independent replay does not match the study')

    file_ref = result['inventory']
    name = Path(file_ref['path']).name
    base = f'hosted-{task}'
    require(name in (f'{base}.json', f"{base}--{file_ref['sha256']}.json"),
            'Independent replay has an unexpected inventory identity')
    files = scoped(file_ref, pin_folder / 'artifact_inventory', name)
    require(files['schema'] == 'vision_artifact_inventory_v1' and files['job'] == base
            and files['ref'] == ref and files['account'] == owner and files['version_number'] == version
            and files['session_status'] in ('COMPLETE', 'CANCEL_ACKNOWLEDGED')
            and files['backup_complete'] is True and files['listing_stale'] is False
            and files['available_files'] == files['downloaded_files'] > 0,
            'Require a complete nonfailed exact-version backup for each review')
    return pin


def merge_one(finalizer, task, output):
    finalizer = Path(finalizer).resolve(strict=True)
    snapshot = read(finalizer)
    require(finalizer.name == 'status.json' and snapshot['schema'] == STATUS_SCHEMA and task in TASKS,
            'Expected the hosted snapshot finalizer status and a registered task')
    selected = snapshot['tasks'].get(task, {})
    require(selected.get('status') == 'independently_verified',
            'This task has not independently passed both the replay and append-only audit')
    inputs = snapshot['inputs']
    handoff, items = watch.validate_handoff(inputs['handoff']['path'])
    objective = checked(handoff)['objective']
    require(handoff == inputs['handoff'], 'The finalizer handoff changed')
    checked(objective)
    prior = checked(inputs['prior_history'])
    require(prior['schema'] == SCHEMA and prior['objective_registration'] == objective,
            'Prior optimizer history belongs to another objective')

    child_folder = finalizer.parent / task
    lineage = scoped(selected['continuation'], child_folder, 'save_extension.json')
    require(lineage['schema'] == LINEAGE_SCHEMA and lineage['task'] == task
            and lineage['status'] == 'verified_append_only_optimizer_and_native_evidence'
            and lineage['child_review'] == selected['independent'] and lineage['new_remote_submissions'] == 0
            and all(lineage[f'newly_resolved_R{tier}'] == selected[f'newly_verified_R{tier}']
                    for tier in (1, 3, 10)),
            'The finalizer has no matching append-only confirmation for this exact review')
    item = items[task]
    parent = pinned_snapshot(lineage['parent_exact'], lineage['parent_review'],
                             Path(inputs['parent_watch']).resolve(strict=True) / task,
                             Path(inputs['parent_reviews']).resolve(strict=True) / task, task, handoff, objective, item)
    child = pinned_snapshot(lineage['child_exact'], lineage['child_review'],
                            Path(inputs['child_watch']).resolve(strict=True) / task,
                            child_folder, task, handoff, objective, item)
    require(parent['ref'] == child['ref'] == lineage['ref'] and parent['dataset'] == child['dataset']
            and parent['version'] == lineage['parent_version'] < child['version'] == lineage['child_version']
            == inputs['version'], 'The append-only proof binds different saved versions, owners or input')

    snapshots = [row for row in prior['tasks'][task].get('hosted_snapshot_feedback', [])
                 if row['ref'] == parent['ref']]
    require(sum(row['version'] == parent['version'] and row['review'] == lineage['parent_review']
                for row in snapshots) == 1 and max(row['version'] for row in snapshots) == parent['version'],
            'The exact predecessor must be the latest accepted snapshot for this task in the prior history')

    output = Path(output).resolve()
    scoped_folders = [finalizer.parent / name for name in (*TASKS, 'feedback')]
    require(output != finalizer.parent and not output.exists()
            and all(not output.is_relative_to(folder) for folder in scoped_folders),
            'Use a fresh output directory outside the finalizer task and feedback directories')
    merge_receipt = feedback.merge(inputs['prior_history']['path'], handoff['path'],
                                   [lineage['child_review']['path']], output)
    merged = checked(merge_receipt)
    updated = checked(merged['updated_history'])
    require(merged['source_history'] == inputs['prior_history'] and set(merged['tasks']) == {task}
            and all(updated['tasks'][other] == prior['tasks'][other] for other in TASKS if other != task),
            'The feedback must update only the verified task')

    return save(output / 'verified_save_merge.json', dict(
        schema='continuous_wang_single_verified_save_merge_v1', task=task, finalizer_path=str(finalizer),
        objective=objective, handoff=handoff, ref=child['ref'], parent_version=parent['version'],
        child_version=child['version'], prior_history=inputs['prior_history'],
        saved_parent=lineage['parent_exact'], saved_child=lineage['child_exact'],
        review=selected['independent'], append_only_extension=selected['continuation'],
        feedback=merge_receipt, updated_history=merged['updated_history']))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--finalizer', type=Path, required=True)
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(merge_one(args.finalizer, args.task, args.output))


if __name__ == '__main__':
    main()
