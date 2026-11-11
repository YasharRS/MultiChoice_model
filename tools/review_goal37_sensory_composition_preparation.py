"""Verify both complete K4 preparation shards before their first submission."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.build_goal37_sensory_composition_jobs import (
    ACCOUNTS, ARCHIVED_ENDPOINTS, FIXTURE, PROTOCOL, STAGE, archive_sources,
    checked_binding, checked_registration, inspect_archive, parent_job, require, source_inventory, source_shards,
)

import numpy as np

from behavioral.research.paired_sensory_native_input import BOUNDARIES, batch_input, independent_batch_input
from behavioral.research.paired_sensory_native_plan import (
    DATA_PHASE, NATIVE_SEED, TECHNICAL_BATCHES, dispatch, load_capsule, validate_cached_baseline,
)
from decision.config import WangConfig
from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import prepare_job, write_json
from tools.paired_sensory_native_source import verify as verify_source
from tools.protected_kinetic_api import bind, read, sha


def bootstrap_code(path):
    document = read(path)
    cell, = (item for item in document['cells'] if item['cell_type'] == 'code')
    code = ''.join(cell['source'])
    assignment, = (node for node in ast.parse(code).body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == 'JOB' for target in node.targets))
    lines = code.splitlines(keepends=True)
    return ''.join(lines[:assignment.lineno - 1] + lines[assignment.end_lineno:])


def verified_kernel_metadata(job, pinned, pinned_meta):
    path = Path(job['directory']) / 'kernel-metadata.json'
    binding = bind(path)
    metadata, _, _ = prepare_job(job)
    spec = job['bundle_input']
    owner, slug = spec['ref'].split('/')
    require(binding == bind(path) and owner == job['account'] and spec['is_private'] is True
            and type(spec['version']) is int and spec['version'] == 1
            and job['expected_input_versions'] == {slug: dict(owner=owner, version=1)}
            and metadata['dataset_sources'] == [spec['ref']]
            and metadata['kernel_sources'] == metadata['competition_sources'] == []
            and metadata['is_private'] is True and metadata['enable_gpu'] is True
            and metadata['enable_tpu'] is False and metadata['enable_internet'] is True
            and metadata['machine_shape'] == job['requested_machine_shape']
            == pinned_meta['machine_shape'] == pinned['requested_machine_shape']
            and metadata['docker_image'] == job['required_docker_image']
            == pinned_meta['docker_image'] == pinned['required_docker_image']
            and metadata['docker_image_pinning_type'] == pinned_meta['docker_image_pinning_type'] == 'original',
            'Kernel metadata must use the exact private own-account source and pinned GPU runtime')
    return metadata, binding


def verified_members(bundle, portable, old, pinned, fixtures, registration):
    expected, _ = source_inventory(old, pinned, fixtures)
    with ZipFile(bundle) as archive:
        manifest = inspect_archive(archive)
        require(manifest['files'] == expected and manifest['registration_sha256'] == registration['sha256']
                and manifest['raw_human_records_included'] is False and manifest['fixed_SNN_and_connector'] is True
                and manifest['contains_human_TRAIN_learned_class_transfer'] is True
                and manifest['parent_bundle_sha256'] == old['bundle_sha256']
                and manifest['technical_parent_bundle_sha256'] == pinned['bundle_sha256'],
                'Source ZIP differs from the exact registered allowlist')
        expected_names = set(expected) | {'source_manifest.json'}
        require({path.relative_to(portable).as_posix() for path in portable.rglob('*') if path.is_file()} == expected_names,
                'Portable capsule contains an unregistered source')
        for name, digest in expected.items():
            with archive.open(name) as stream:
                require(hashlib.file_digest(stream, 'sha256').hexdigest() == digest and sha(portable / name) == digest,
                        'An immutable source member differs from its verified original: ' + name)
        require(archive.read('source_manifest.json') == (portable / 'source_manifest.json').read_bytes(),
                'Source ZIP and portable manifest differ')
    return len(expected_names)


def archived_batch_inputs(inventory):
    rows = {row['name']: row for row in inventory['files'] if row['backup_status'] == 'verified'}
    root = Path(inventory['local_directory']).resolve()
    cache = {}

    def get(index):
        if index not in cache:
            row = rows[f'human_outputs/batches/batch_{index:04d}/activity.npz']
            path = Path(row['local_path']).resolve(strict=True)
            require(path.is_relative_to(root) and path.stat().st_size == row['size_bytes']
                    and sha(path) == row['sha256'], 'Original physical activity backup changed')
            with np.load(path, allow_pickle=False) as source:
                evidence, gain = source['input_evidence'].copy(), float(source['gain_hz'])
            require(evidence.shape == (20, 30, 4) and evidence.dtype == np.float64,
                    'Original archived physical evidence shape changed')
            cache[index] = (evidence, gain)
        return cache[index]

    return get


def review_schedules(job, origin, original_batch):
    plan = job['native_plan']
    dispatch(plan)
    matches = validate_cached_baseline(plan, ARCHIVED_ENDPOINTS)
    capsule = load_capsule(origin.parent, job['evidence_capsule']['manifest_sha256'], '4class',
                           job['expected_checkpoint_sha256']['4class'])
    cfg = WangConfig(4, batch_size=20, seed=NATIVE_SEED, stim_on_ms=50., stim_off_ms=1050.)
    checked_indices = set()
    maximum = 0.
    technical = []
    for batch in plan['batches']:
        e, gain, slots, _, rates, audit = independent_batch_input(capsule, batch, cfg)
        require(np.isfinite(rates).all() and np.min(rates) >= 0 and np.max(rates) <= 10000,
                'Physical Poisson domain violated')
        if batch['phase'] != DATA_PHASE:
            technical.append(batch['phase'])
            if batch['index'] < FIXTURE['batch']:
                continue
            original, original_gain = original_batch(FIXTURE['batch'])
            np.testing.assert_array_equal(e[slots], original[slots])
            require(gain == original_gain, 'Technical archived gain changed')
            empty = sorted(set(range(20)) - set(slots))
            if empty:
                require(not np.any(e[empty]) and not np.any(rates[:, empty]), 'Masked technical slots must have zero extra drive')
            continue
        before_e, before_gain, before_slots, _, before, _ = batch_input(capsule, dict(batch, composition_arm='baseline'), cfg)
        original, original_gain = original_batch(batch['archived_baseline_batch'])
        np.testing.assert_array_equal(before_e[slots], original[slots])
        require(before_gain == original_gain == gain and before_slots == slots,
                'Reference and candidate no longer pair to the same physical drive and slots')
        empty = sorted(set(range(20)) - set(slots))
        require(not np.any(rates[:, empty]) and not np.any(rates[:500]) and not np.any(rates[10500:]),
                'Padding or an interval outside the sensory gate received additional drive')
        before_bins, candidate_bins = before[BOUNDARIES[:-1]], rates[BOUNDARIES[:-1]]
        np.testing.assert_array_equal(candidate_bins == 0., before_bins == 0.)
        np.testing.assert_allclose(candidate_bins.sum(-1), before_bins.sum(-1), rtol=1e-13, atol=1e-13)
        require(audit['composition']['additional_native_random_draws'] == 0, 'Random streams are not physically paired')
        for slot in slots:
            item = batch['items'][slot]
            row = matches[item['index']]
            require(item['index'] not in checked_indices and row['native_seed'] == NATIVE_SEED and row['slot'] == slot,
                    'An original R0 physical slot is duplicated or changed')
            checked_indices.add(item['index'])
        maximum = max(maximum, float(np.max(rates)))
    require(checked_indices == set(matches) and len(checked_indices) == 100 and len(technical) == TECHNICAL_BATCHES,
            'All images and both technical a1.5 replay designs are required per shard')
    return dict(job=job['job'], checked_images=len(checked_indices), technical_phases=technical,
                max_candidate_hz=maximum, exact_archived_per_bin_input=True)


def review(path):
    path = Path(path).resolve(strict=True)
    prep = read(path)
    require(prep['schema'] == 'goal37_sensory_composition_offline_preparation_v1'
            and prep['status'] == 'prepared_not_submitted' and prep['source_uploads'] == prep['notebook_submissions'] == 0,
            'A complete offline unsubmitted preparation is required')
    output = Path(prep['independent_preflight_path']).resolve()
    require(output.parent == path.parent and not output.exists(), 'Do not overwrite an independent review')
    registration = checked_binding(prep['registration'])
    checked_registration(registration)
    jobs_path = checked_binding(prep['jobs_manifest'])
    state_path = checked_binding(prep['state'])
    bundle = checked_binding(prep['source_bundle'])
    builder_receipt = read(checked_binding(prep['builder_physical_input_proof']))
    manifest, state = read(jobs_path), read(state_path)
    design = read(checked_binding(manifest['native_measurement_design']))
    require(manifest['stage'] == STAGE == design['stage'] and manifest['run_id'] == state['run_id'] == design['run_id']
            and design['protocol'] == bind(PROTOCOL) and design['registration'] == prep['registration']
            and manifest['registration_sha256'] == prep['registration']['sha256']
            and state['jobs_manifest'] == str(jobs_path) and len(manifest['jobs']) == 2,
            'Task, authority or unsubmitted state do not correspond')
    old, fixtures, inventory_path = archive_sources()
    pinned, _ = parent_job('4class')
    shards, support = source_shards(pinned)
    require(design['original_source_table_sha256'] == support['table_sha256']
            and design['source_derivation'] == verify_source(ROOT), 'Original source support or worker provenance changed')
    portable = bundle.parent / 'source_portable'
    members = verified_members(bundle, portable, old, pinned, fixtures, prep['registration'])
    pinned_meta, _, _ = prepare_job(pinned)
    pinned_code = bootstrap_code(Path(pinned['directory']) / pinned_meta['code_file'])
    expected_bootstrap = pinned_code.replace('import behavioral.research.column_joint_gpu as worker',
                                            'import behavioral.research.paired_sensory_native_gpu as worker')
    original_batch = archived_batch_inputs(read(inventory_path))
    seen_sources, seen_images = set(), set()
    checks = []
    kernel_metadata = {}
    start = time.process_time()
    for job, (account, profile), sources in zip(manifest['jobs'], ACCOUNTS, shards, strict=True):
        plan = job['native_plan']
        require((job['account'], job['profile']) == (account, profile)
                and job['kernel_slug'].startswith(account + '/') and job['bundle_path'] == str(bundle)
                and job['bundle_sha256'] == prep['source_bundle']['sha256']
                and job['registration_sha256'] == prep['registration']['sha256']
                and plan['selected_source_ids'] == sources and plan['coverage']['source_counts_by_class'] == dict.fromkeys('0123', 5)
                and design['jobs'][job['job']]['native_plan_sha256'] == plan['plan_sha256']
                and design['jobs'][job['job']]['cached_baseline_endpoints'] == bind(ARCHIVED_ENDPOINTS),
                'K4 shard account, pinned source or physical comparison differs')
        require(state['jobs'][job['job']] == dict(ref=job['kernel_slug'], account=account, profile=profile,
                                                   version_number=None, status='PREPARED_NOT_SUBMITTED'),
                'A version was already submitted or is ambiguous')
        require(set(sources).isdisjoint(seen_sources) and set(plan['coverage']['image_indices']).isdisjoint(seen_images),
                'Shards must never share a source or image')
        seen_sources.update(sources)
        seen_images.update(plan['coverage']['image_indices'])
        origin = Path(job['evidence_origin_manifest']).resolve(strict=True)
        require(origin == portable / job['evidence_capsule']['relative_directory'] / 'manifest.json'
                and sha(origin) == job['evidence_capsule']['manifest_sha256'] == job['evidence_origin_manifest_sha256'],
                'Portable frozen sensory capsule changed')
        metadata, kernel_metadata[job['job']] = verified_kernel_metadata(job, pinned, pinned_meta)
        notebook = Path(job['directory']) / metadata['code_file']
        verify_notebook_job(notebook, job)
        require(bootstrap_code(notebook) == expected_bootstrap
                and job['required_nvcc_version'] == pinned['required_nvcc_version'] == '12.8.93'
                and job['raw_human_records_included'] is False,
                'Notebook changed beyond embedded job and worker substitution')
        checks.append(review_schedules(job, origin, original_batch))
    require(seen_images == set(support['image_indices']) and seen_sources == set(support['selected_source_ids'])
            and len(seen_images) == 200 and set(state['jobs']) == {job['job'] for job in manifest['jobs']}
            and [item['paired_native_images'] for item in builder_receipt['shards']] == [100, 100],
            'Union of two shard receipts does not cover the preregistered pilot')
    result = dict(schema='goal37_sensory_composition_independent_preflight_v1', status='verified_not_submitted',
                  preparation=bind(path), jobs_manifest=prep['jobs_manifest'], source_bundle=prep['source_bundle'],
                  prepared_state=prep['state'], new_native_paths=200, original_source_shards_disjoint=True,
                  kernel_metadata=kernel_metadata,
                  human_outcomes_read=False, raw_human_records_included=False, archive_member_count=members,
                  verified_shards=checks, process_seconds=time.process_time() - start, remote_operations=0)
    write_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preparation', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(review(args.preparation)))
