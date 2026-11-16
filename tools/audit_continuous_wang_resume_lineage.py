"""Verify that a recovered Wang version retained the exact native and optimizer history."""

from argparse import ArgumentParser
from pathlib import Path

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
    for key in ('preparation', 'saved-child', 'child-review', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    arg = parser.parse_args()
    print(audit(arg.preparation, arg.saved_child, arg.child_review, arg.output))


if __name__ == '__main__':
    main()
