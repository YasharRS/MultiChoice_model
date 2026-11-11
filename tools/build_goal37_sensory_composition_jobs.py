"""Prepare the paired K4 sensory composition pilot without contacting Kaggle."""

import argparse
import ast
import base64
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import lzma
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

from behavioral.pilot.common import fingerprint
from behavioral.research.paired_sensory_native_input import (
    ANCHOR_READOUT_MEMBER, ANCHOR_READOUT_SHA256, MASKED_ANCHOR_PHASE, MASKED_ANCHOR_SLOTS,
    independent_batch_input,
)
from behavioral.research.paired_sensory_native_plan import (
    BACKEND, BASELINE_SHA256, CIRCUIT_VARIANT, DATA_PHASE, FIXTURE, NATIVE_SEED,
    NOISE_LEVELS, STAGE, TECHNICAL_BATCHES, check_owntrain_sources, load_capsule, make_plan, validate_cached_baseline,
)
from decision.config import WangConfig
from tools.build_goal37_recurrence_jobs import parent_job
from tools.column_joint_source import verify_notebook_job
from tools.kaggle_parallel_vision import prepare_job, write_json
from tools.paired_sensory_native_source import verify as verify_worker_source
from tools.protected_kinetic_api import bind, read, sha
from tools.verify_private_gpu_submission import pinned_runtime


WORK = ROOT.parent / 'work'
PROTOCOL = WORK / 'pooled_human_fit_20261101/protocol_01.json'
GOAL = ROOT / 'research/HUMAN_FIT_GOAL_20261111_v37.json'
PHYSICAL_PROOF = WORK / 'pooled_human_fit_20261111_v37/sensory_composition_physical_preflight_01.json'
PHYSICAL_REVIEW = WORK / 'pooled_human_fit_20261111_v37/sensory_composition_physical_preflight_review_01.json'
ARCHIVED_RUN = 'goal34-incumbent-precision-20261105t074200z'
ARCHIVED_JOB = 'wang-g34p-4c-a1p5'
ARCHIVED_MANIFEST = ROOT / 'dist/kaggle_parallel_vision' / ARCHIVED_RUN / 'jobs_manifest.json'
ARCHIVED_WORK = WORK / 'kaggle_parallel_vision' / ARCHIVED_RUN
ARCHIVED_BANK = ARCHIVED_WORK / 'verified_native_01/comparison.json'
ARCHIVED_ENDPOINTS = ARCHIVED_WORK / 'verified_native_01' / (ARCHIVED_JOB + '_endpoints.jsonl')
ACCOUNTS = (('ibrainbytes', 'ibrainbytes'), ('yasharrshahir', 'personal'))
TECHNICAL_OVERRIDES = ('decision/cuda_toolchain.py', 'decision/protected_kinetic_validation.py')
NATIVE_MODULES = tuple('behavioral/research/paired_sensory_' + name + '.py'
                       for name in ('composition', 'native_input', 'native_plan', 'native_gpu'))
REQUIRED_REGISTRATION_SOURCES = (*NATIVE_MODULES, 'tools/paired_sensory_native_source.py',
                                 'tools/build_goal37_sensory_composition_jobs.py',
                                 'tools/review_goal37_sensory_composition_preparation.py')
PRIVATE_FLAGS = ('contains_human_data', 'human_outcomes_included', 'contains_vision_weights',
                 'human_response_targets_included')
DATASET_FILENAME = 'goal37_sensory_composition_source.bin'
ARCHIVE_MEMBERS = {
    FIXTURE['relative_path']: ('activity.npz', FIXTURE['sha256']),
    ANCHOR_READOUT_MEMBER: ('selected_readout.npz', ANCHOR_READOUT_SHA256),
}
SAVE_RESERVE = 512 * 2**20
OUTPUT_ALLOWANCE = 2 * 65 * 2**20
JOURNAL_ALLOWANCE = 8 * 2**20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_binding(reference):
    path = Path(reference['path']).resolve(strict=True)
    require(bind(path) == reference, 'Registered artifact changed: ' + path.name)
    return path


def checked_registration(path):
    registration = read(path)
    require(registration['schema'] == 'goal37_k4_sensory_composition_native_registration_v1'
            and registration['task'] == '4class' and registration['context'] == 'source_0'
            and registration['strength'] == .40 and registration['pilot_sources_per_class'] == 10,
            'Exact registered K4 source_0 composition design required')
    for name, expected in {'goal': GOAL, 'protocol': PROTOCOL, 'physical_preflight': PHYSICAL_PROOF,
                           'physical_preflight_review': PHYSICAL_REVIEW}.items():
        require(checked_binding(registration[name]) == expected.resolve(), 'Registered authority changed: ' + name)
    review = read(PHYSICAL_REVIEW)
    require(review['status'] == 'verified' and review['producer'] == bind(PHYSICAL_PROOF),
            'Independent physical replay has to agree with the original receipt')
    observed = {checked_binding(value) for value in registration['source_bindings']}
    require({ROOT / name for name in REQUIRED_REGISTRATION_SOURCES}.issubset(observed),
            'Register all new native source files before preparing')
    require(bool(registration['prior_costs']), 'Retain the prior charges')
    return registration


def archive_sources():
    manifest = read(ARCHIVED_MANIFEST)
    old, = (job for job in manifest['jobs'] if job['job'] == ARCHIVED_JOB)
    bank = read(ARCHIVED_BANK)
    recorded, = (job for job in bank['jobs'] if job['job'] == ARCHIVED_JOB)
    inventory_path = checked_binding(recorded['inventory'])
    inventory = read(inventory_path)
    require(bank['status'] == 'verified' and bank['jobs_manifest'] == bind(ARCHIVED_MANIFEST)
            and inventory['ref'] == old['kernel_slug'] == FIXTURE['ref'] and inventory['version_number'] == 1
            and old['account'] == 'ibrainbytes' and inventory['backup_complete'] is True,
            'Original exact-v1 archive and preserved output inventory required')
    fixtures = {}
    for member, (file_name, digest) in ARCHIVE_MEMBERS.items():
        row, = (item for item in inventory['files'] if item['name'] == 'human_outputs/batches/batch_0007/' + file_name)
        fixture = Path(row['local_path']).resolve(strict=True)
        require(fixture.is_relative_to(Path(inventory['local_directory']).resolve())
                and row['backup_status'] == 'verified' and fixture.stat().st_size == row['size_bytes']
                and sha(fixture) == row['sha256'] == digest, 'Exact original a1.5 R0 native fixture required')
        fixtures[member] = fixture
    require(sha(old['bundle_path']) == old['bundle_sha256'] and sha(ARCHIVED_ENDPOINTS) == BASELINE_SHA256,
            'Archived source or exact paired baseline changed')
    return old, fixtures, inventory_path


def inspect_archive(archive):
    manifest = json.loads(archive.read('source_manifest.json'))
    names = archive.namelist()
    require(len(names) == len(set(names)) and set(names) == set(manifest['files']) | {'source_manifest.json'}
            and all(manifest.get(name) is False for name in PRIVATE_FLAGS), 'Only inventoried private source is allowed')
    for name in names:
        member = PurePosixPath(name)
        require(not member.is_absolute() and '..' not in member.parts and '\\' not in name and ':' not in name
                and member.as_posix() == name and not archive.getinfo(name).is_dir(), 'Unsafe source archive member')
    return manifest


def source_inventory(old, pinned, fixtures):
    files = {}
    sizes = {}
    with ZipFile(old['bundle_path']) as archive:
        manifest = inspect_archive(archive)
        for name, digest in manifest['files'].items():
            if name.startswith('wheelhouse/'):
                continue
            with archive.open(name) as stream:
                require(hashlib.file_digest(stream, 'sha256').hexdigest() == digest, 'Original retained member changed: ' + name)
            files[name] = digest
            sizes[name] = archive.getinfo(name).file_size
    require(manifest.get('raw_human_records_included', False) is False, 'Original source contains raw human records')
    with ZipFile(pinned['bundle_path']) as archive:
        verified_manifest = inspect_archive(archive)
        for name in TECHNICAL_OVERRIDES:
            digest = hashlib.sha256(archive.read(name)).hexdigest()
            require(digest == verified_manifest['files'][name], 'Pinned CUDA support changed: ' + name)
            files[name] = digest
            sizes[name] = archive.getinfo(name).file_size
    for name in NATIVE_MODULES:
        path = ROOT / name
        require(name not in files, 'New source would overwrite original member: ' + name)
        files[name] = sha(path)
        sizes[name] = path.stat().st_size
    for name, fixture in fixtures.items():
        require(name not in files, 'New fixture would overwrite original source: ' + name)
        files[name] = ARCHIVE_MEMBERS[name][1]
        sizes[name] = fixture.stat().st_size
    for name in ('baseline_anchor', 'parent_anchor', 'precision_input_anchor'):
        spec = old[name]
        require(files[spec['relative_path']] == spec['sha256'], 'Original native anchor changed: ' + name)
    cpu = old['synaptic_CPU_reference']
    require(files[cpu['relative_directory'] + '/report.json'] == cpu['manifest_sha256']
            and files[cpu['relative_directory'] + '/index.json'] == old['CPU_portable_index_sha256'],
            'Original CPU fixture provenance changed')
    return files, sizes


def source_shards(pinned):
    support = pinned['column_joint_spec']['pilot_selection']
    rows = support['rows']
    require(support['human_outcomes_used'] is False and fingerprint(rows) == support['table_sha256']
            and len(rows) == 200 and sorted(row['index'] for row in rows) == sorted(support['image_indices']),
            'Reuse exactly the preselected source_0 pilot without outcomes')
    by_source = defaultdict(list)
    for row in rows:
        by_source[row['source_id']].append(row)
    require(set(by_source) == set(support['selected_source_ids']) and len(by_source) == 40,
            'Existing source pilot must have 40 distinct sources')
    check_owntrain_sources(PROTOCOL, list(by_source))
    by_class = defaultdict(list)
    for source, images in by_source.items():
        labels = {row['label'] for row in images}
        require(len(labels) == 1 and len(images) == 5 and {row['noise_level'] for row in images} == NOISE_LEVELS,
                'Keep every original noise together in its source shard')
        by_class[labels.pop()].append(source)
    require({label: len(values) for label, values in by_class.items()} == dict.fromkeys(range(4), 10),
            'Exactly ten sources per class required')
    shards = [sorted(source for values in by_class.values() for source in sorted(values)[offset:offset + 5])
              for offset in (0, 5)]
    require(set(shards[0]).isdisjoint(shards[1]) and set(shards[0] + shards[1]) == set(by_source),
            'Account shards must partition the original support')
    return shards, support


def physical_preflight(old, fixture, plans):
    """Check all candidate and archived comparator inputs before writing an archive."""
    path = Path(old['evidence_origin_manifest'])
    spec = old['evidence_capsule']
    capsule = load_capsule(path.parent, spec['manifest_sha256'], '4class', old['expected_checkpoint_sha256']['4class'])
    config = WangConfig(4, batch_size=20, seed=NATIVE_SEED, stim_on_ms=50., stim_off_ms=1050.)
    with np.load(fixture, allow_pickle=False) as archive:
        fixture_evidence, fixture_gain = archive['input_evidence'].copy(), float(archive['gain_hz'])
    start = time.process_time()
    receipts = []
    for plan in plans:
        matches = validate_cached_baseline(plan, ARCHIVED_ENDPOINTS)
        maximum = 0.
        verified = 0
        for batch in plan['batches']:
            evidence, gain, slots, _, rates, audit = independent_batch_input(capsule, batch, config)
            require(np.isfinite(rates).all() and float(rates.min()) >= 0. and float(rates.max()) <= 10000.,
                    'Native input outside Poisson generator domain')
            if batch['index'] == FIXTURE['batch']:
                require(np.array_equal(evidence, fixture_evidence) and gain == fixture_gain,
                        'Exact native a1.5 technical replay input differs from archived bytes')
            if batch['phase'] == MASKED_ANCHOR_PHASE:
                require(tuple(slots) == MASKED_ANCHOR_SLOTS and gain == fixture_gain
                        and np.array_equal(evidence[slots], fixture_evidence[slots]) and not np.any(evidence[1::2]),
                        'Neutral masking must retain the exact archived drive on each even slot')
            if batch['phase'] != DATA_PHASE:
                continue
            baseline_batch = dict(batch, composition_arm='baseline')
            baseline = independent_batch_input(capsule, baseline_batch, config)[4]
            for slot in slots:
                row = matches[batch['items'][slot]['index']]
                np.testing.assert_allclose(baseline[500:10500, slot].mean(axis=0), row['input_mean_hz'],
                                           rtol=0., atol=1e-8)
            require(audit['composition']['additional_native_random_draws'] == 0,
                    'Do not perturb the native random stream')
            maximum = max(maximum, float(rates.max()))
            verified += len(slots)
        require(verified == len(matches) == 100, 'Exactly 100 original R0 matches per shard are required')
        receipts.append(dict(native_plan_sha256=plan['plan_sha256'], paired_native_images=verified,
                             maximum_hz=maximum, exact_a1p5_input_verified=True,
                             masked_a1p5_input_verified=True, technical_batches=TECHNICAL_BATCHES,
                             archived_baseline_bin_average_verified=True))
    return dict(shards=receipts, process_seconds=time.process_time() - start, human_outcomes_read=False)


def storage_forecast(sizes):
    extracted_bytes = sum(sizes.values())
    metadata_allowance = 4 * 2**20
    # Conservative upper bound includes DEFLATE block expansion and ZIP headers.
    archive_upper_bytes = extracted_bytes + extracted_bytes // 64 + 256 * len(sizes) + metadata_allowance
    remaining = SAVE_RESERVE + OUTPUT_ALLOWANCE + JOURNAL_ALLOWANCE + archive_upper_bytes
    return dict(source_staging_bytes=extracted_bytes, source_archive_upper_bytes=archive_upper_bytes,
                notebook_plan_and_receipt_allowance=metadata_allowance, future_published_native_outputs=OUTPUT_ALLOWANCE,
                private_upload_additional_payload_copy_allowance=archive_upper_bytes,
                private_upload_journals_and_logs_allowance=JOURNAL_ALLOWANCE, save_reserve=SAVE_RESERVE,
                remaining_forecast_bytes_including_512MiB_save_reserve=remaining,
                total_bytes=remaining + extracted_bytes + archive_upper_bytes + metadata_allowance)


def stage_source(old, pinned, fixtures, portable, bundle, files, registration):
    portable.mkdir()
    with ZipFile(old['bundle_path']) as base, ZipFile(pinned['bundle_path']) as technical:
        for name, digest in sorted(files.items()):
            target = (portable / name).resolve()
            require(target.is_relative_to(portable.resolve()), 'Source member escaped staging')
            target.parent.mkdir(parents=True, exist_ok=True)
            if name in NATIVE_MODULES:
                shutil.copyfile(ROOT / name, target)
            elif name in fixtures:
                shutil.copyfile(fixtures[name], target)
            else:
                archive = technical if name in TECHNICAL_OVERRIDES else base
                with archive.open(name) as source, target.open('xb') as destination:
                    shutil.copyfileobj(source, destination, 1024 * 1024)
            require(sha(target) == digest, 'Source member bytes changed during staging: ' + name)
    manifest = dict(schema='goal37_sensory_composition_immutable_source_v1', files=files,
                    parent_bundle_sha256=old['bundle_sha256'], technical_parent_bundle_sha256=pinned['bundle_sha256'],
                    registration_sha256=registration['sha256'], raw_human_records_included=False,
                    contains_human_TRAIN_learned_class_transfer=True, fixed_SNN_and_connector=True,
                    **dict.fromkeys(PRIVATE_FLAGS, False))
    write_json(portable / 'source_manifest.json', manifest)
    with ZipFile(bundle, 'x', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for name in [*sorted(files), 'source_manifest.json']:
            archive.write(portable / name, name)
    with ZipFile(bundle) as archive:
        require(archive.testzip() is None and inspect_archive(archive) == manifest, 'Source ZIP failed verification')
    return bind(bundle)


def notebook(pinned, job):
    metadata, _, _ = prepare_job(pinned)
    path = Path(pinned['directory']) / metadata['code_file']
    verify_notebook_job(path, pinned)
    document = read(path)
    cell, = (item for item in document['cells'] if item['cell_type'] == 'code')
    code = ''.join(cell['source'])
    assignment, = (node for node in ast.parse(code).body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == 'JOB' for target in node.targets))
    payload = base64.b64encode(lzma.compress(json.dumps(job, sort_keys=True, separators=(',', ':')).encode())).decode()
    lines = code.splitlines(keepends=True)
    code = (''.join(lines[:assignment.lineno - 1]) + f'JOB=json.loads(lzma.decompress(base64.b64decode({payload!r})))\n'
            + ''.join(lines[assignment.end_lineno:]))
    old_import = 'import behavioral.research.column_joint_gpu as worker'
    require(code.count(old_import) == 1 and 'pinned_cuda_environment.json' in code
            and "code/'validation_evidence/protected_kinetics'" in code, 'Exact pinned bootstrap required')
    cell['source'] = code.replace(old_import, 'import behavioral.research.paired_sensory_native_gpu as worker')
    ast.parse(cell['source'])
    return document


def prepare(registration_path=None, stamp=None, *, check_only=False):
    registration = None
    if registration_path is not None:
        checked_registration(registration_path)
        registration = bind(registration_path)
    require(check_only or (registration is not None and re.fullmatch(r'\d{8}t\d{6}z', stamp or '')),
            'Preparation requires an immutable registration and a fresh UTC stamp')
    source_derivation = verify_worker_source(ROOT)
    old, fixtures, inventory = archive_sources()
    pinned, pinned_bank = parent_job('4class')
    files, sizes = source_inventory(old, pinned, fixtures)
    shards, support = source_shards(pinned)
    plans = [make_plan(old['native_plan'], sources) for sources in shards]
    require(set(support['image_indices']) == {i for plan in plans for i in plan['coverage']['image_indices']},
            'New native plans do not cover exactly the registered pilot')
    forecast = storage_forecast(sizes)
    free_before = shutil.disk_usage(ROOT.anchor).free
    require(free_before >= forecast['total_bytes'], 'Insufficient space for both output sets and the save reserve')
    local_proof = physical_preflight(old, fixtures[FIXTURE['relative_path']], plans)
    preview = dict(status='verified_not_written', stage=STAGE, source_derivation=source_derivation,
                   physical_preflight=local_proof, storage_forecast=forecast, free_before_bytes=free_before,
                   required_registration_sources=[bind(ROOT / name) for name in REQUIRED_REGISTRATION_SOURCES],
                   source_uploads=0, notebook_submissions=0)
    if check_only:
        return preview

    run_id = 'goal37-sensory-composition-' + stamp
    target = ROOT / 'dist/kaggle_parallel_vision' / run_id
    work = WORK / 'kaggle_parallel_vision' / run_id
    require(not target.exists() and not work.exists(), 'Never overwrite an immutable preparation')
    require(shutil.disk_usage(ROOT.anchor).free >= forecast['total_bytes'], 'Storage changed during preflight')
    work.mkdir()
    target.mkdir()
    portable = work / 'source_portable'
    bundle = work / 'sensory_composition_4class.zip'
    bundle_binding = stage_source(old, pinned, fixtures, portable, bundle, files, registration)
    origin = portable / old['evidence_capsule']['relative_directory'] / 'manifest.json'
    require(sha(origin) == old['evidence_capsule']['manifest_sha256'], 'Frozen evidence capsule changed in staging')
    local_proof_path = work / 'builder_physical_input_proof.json'
    write_json(local_proof_path, local_proof)

    jobs = []
    designs = {}
    retained = ('n_choices', 'tasks', 'profiles', 'expected_checkpoint_sha256', 'packages', 'gpu_required',
                'baseline_anchor', 'parent_anchor', 'precision_input_anchor', 'decision_readout',
                'synaptic_CPU_reference', 'CPU_portable_index_sha256', 'evidence_capsule', 'human_supervised_connector')
    for ordinal, ((account, profile), plan) in enumerate(zip(ACCOUNTS, plans, strict=True)):
        name = f'wang-g37comp-4c-s{ordinal}'
        directory = target / account
        directory.mkdir()
        job = {key: deepcopy(old[key]) for key in retained}
        for key in ('required_docker_image', 'required_nvcc_version', 'requested_machine_shape'):
            job[key] = pinned[key]
        job.update(job=name, account=account, profile=profile, directory=str(directory), run_id=run_id,
                   round_id='20261031t201300z', stage=STAGE, kernel_slug=f'{account}/{name}-{stamp}',
                   operation='paired_native_path_composition', family='Goal37: paired K4 sensory composition',
                   circuit_variant=CIRCUIT_VARIANT, native_execution=BACKEND, native_plan=plan, native_seed=NATIVE_SEED,
                   expected_version_number=1, stimulus_envelope_ms=1050., exact_a1p5_anchor=deepcopy(FIXTURE),
                   evidence_origin_manifest=str(origin), evidence_origin_manifest_sha256=sha(origin),
                   required_GPU_workers=2, native_control_paths=old['native_control_paths'],
                   native_anchor_paths=sum(item is not None for batch in plan['batches'][:TECHNICAL_BATCHES]
                                           if batch['phase'] not in ('background_control', 'rotating_control')
                                           for item in batch['items']),
                   new_native_image_paths=100, changed_parameters=[],
                   varied_sensory_parameters=['path_persistent_class_composition'], connector_weights_changed=False,
                   recurrent_fitting=False, coupling_fitting=False, snn_training=False, human_fitting=False,
                   human_data_uploaded=False, raw_human_records_included=False, no_automatic_next_stage=True,
                   software_gpu_account_cap_seconds=None, software_notebook_cap_seconds=None,
                   platform_notebook_limit_seconds=43200, registration_sha256=registration['sha256'],
                   bundle_path=str(bundle), bundle_sha256=bundle_binding['sha256'],
                   source_publication_policy=dict(mode='full_published_immutable_source', receipt=None),
                   source_manifest_sha256=sha(portable / 'source_manifest.json'))
        slug = 'g37comp-src-' + bundle_binding['sha256'][:12]
        job['bundle_input'] = dict(ref=f'{account}/{slug}', file_name=DATASET_FILENAME,
                                   sha256=bundle_binding['sha256'], is_private=True, version=1)
        job['expected_input_versions'] = {slug: dict(owner=account, version=1)}
        runtime = pinned_runtime(job)
        notebook_path = directory / 'native_images.ipynb'
        write_json(notebook_path, notebook(pinned, job))
        job['notebook_sha256'] = sha(notebook_path)
        verify_notebook_job(notebook_path, job)
        metadata, _, _ = prepare_job(pinned)
        metadata.update(id=job['kernel_slug'], title=job['kernel_slug'].split('/')[1],
                        code_file=notebook_path.name, dataset_sources=[job['bundle_input']['ref']])
        require(metadata['is_private'] and metadata['enable_gpu'] and metadata['enable_internet']
                and metadata['docker_image'] == runtime['requested_docker_image'], 'Pinned private GPU bootstrap changed')
        write_json(directory / 'kernel-metadata.json', metadata)
        write_json(directory / 'job-spec.json', job)
        prepare_job(job)
        jobs.append(job)
        designs[name] = dict(native_plan_sha256=plan['plan_sha256'],
                             cached_baseline_endpoints=bind(ARCHIVED_ENDPOINTS),
                             selected_source_ids=plan['selected_source_ids'])

    design_path = work / 'native_measurement_design.json'
    write_json(design_path, dict(schema='goal37_sensory_composition_native_design_v1', run_id=run_id, stage=STAGE,
                                jobs=designs, protocol=bind(PROTOCOL), registration=registration,
                                original_source_table_sha256=support['table_sha256'], physical_proof=bind(local_proof_path),
                                archived_a1p5_bank=bind(ARCHIVED_BANK), archived_a1p5_inventory=bind(inventory),
                                pinned_cuda_parent_bank=bind(pinned_bank), source_derivation=source_derivation))
    jobs_path = target / 'jobs_manifest.json'
    write_json(jobs_path, dict(schema='parallel_vision_jobs_v1', run_id=run_id, round_id='20261031t201300z',
                              stage=STAGE, jobs=jobs, native_measurement_design=bind(design_path),
                              registration_sha256=registration['sha256']))
    state_path = work / 'deployment.json'
    write_json(state_path, dict(schema='parallel_vision_deployment_v1', run_id=run_id, jobs_manifest=str(jobs_path),
                                jobs={job['job']: dict(ref=job['kernel_slug'], account=job['account'], profile=job['profile'],
                                                       version_number=None, status='PREPARED_NOT_SUBMITTED') for job in jobs}))
    result = dict(schema='goal37_sensory_composition_offline_preparation_v1', status='prepared_not_submitted',
                  recorded_at=datetime.now(timezone.utc).isoformat(), jobs_manifest=bind(jobs_path), state=bind(state_path),
                  registration=registration, source_bundle=bundle_binding, builder_physical_input_proof=bind(local_proof_path),
                  independent_preflight_path=str(work / 'secondary_offline_input_review_01.json'),
                  storage_forecast=forecast, forecast_bytes_including_512MiB_save_reserve=forecast['total_bytes'],
                  remaining_forecast_bytes_including_512MiB_save_reserve=forecast['remaining_forecast_bytes_including_512MiB_save_reserve'],
                  free_before_bytes=free_before, free_after_bytes=shutil.disk_usage(ROOT.anchor).free,
                  new_native_paths_planned=200, source_uploads=0, notebook_submissions=0, held_human_outcomes_read=False)
    write_json(work / 'preparation.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', type=Path)
    parser.add_argument('--stamp')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    print(json.dumps(prepare(args.registration, args.stamp, check_only=args.check_only)))


if __name__ == '__main__':
    main()
