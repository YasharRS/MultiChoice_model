"""Prepare six private Goal32 native measurements; never upload or submit.

The first batch is the fresh physical center and two antithetic local Sobol
points for each independent task. Histories and the objective registration
must exist first. All saved reservations have objective=None: a ZIP, proposal,
or CPU fixture is not a measured neural/human-fitting result.
"""
from __future__ import annotations

import argparse
import ast
import base64
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import lzma
import os
from pathlib import Path
import re
import shutil
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from behavioral.research.goal32_gp_search import (append_record,
    propose, validate_history)
from behavioral.research.joint_intrinsic_domain import ORDER, BOUNDS
from behavioral.research.joint_intrinsic_image_plan import (BACKEND, HEADS,
    load_capsule, make_plan)
from bridge.synaptic_image_capsule import batch_input
from decision.config import WangConfig
from decision.protected_kinetic_validation import load_index
from tools.build_nmda_charge_image_jobs import BOOT
from tools.joint_intrinsic_source import verify_retained_implementation
from tools.kaggle_parallel_vision import write_json

WORK = ROOT.parent / 'work'
BASE = WORK / 'pooled_human_fit_20261105_v32'
CPU_REGISTRATION = ROOT / 'research/JOINT_INTRINSIC_CPU_DESIGN_20261105_v32.json'
CPU_PORTABLE = BASE / 'joint_intrinsic_CPU_portable_01'
CPU_REVIEW = BASE / 'joint_intrinsic_CPU_review_01.json'
REAL_PREFLIGHT = BASE / 'joint_intrinsic_real_capsule_preflight_01.json'
PARENTS = {
    '3class': ('20261031t201300z-incumbent-wang-20261103t103824z', 'wang-incumbent-3c-source0'),
    '4class': ('20261031t201300z-current-r10-20261101t213001z', 'wang-r10-4c-s0'),
}
ACCOUNTS = {
    '3class': (('yasharrs', 'yasharrs'), ('yshahir', 'yshahir'), ('aahm18766', 'aahm18766')),
    '4class': (('yasharrshahir', 'personal'), ('ibrainbytes', 'ibrainbytes'), ('barekati77', 'barekati77')),
}
SAVE_RESERVE = 512 * 1024**2


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def bound(spec):
    path = Path(spec['path']).resolve()
    if bind(path) != spec:
        raise ValueError('A registered input changed: ' + str(path))
    return path


def initial_reservations(history, task, objective_registration):
    """Return independent pending snapshots; no source file is overwritten."""
    identity = validate_history(history, task, 'source_0')
    if (history['records'] or history['transitions']
            or identity['head_sha256'] != HEADS[task]
            or identity['objective_sha256'] != sha(objective_registration)):
        raise ValueError('Empty exact-head history bound to the prospective objective required')
    if identity.get('noise_assumption') != 'unresolved_R1_prior':
        raise ValueError('This single-repeat stage needs an explicit immutable R1 variance assumption')
    proposals, snapshots = [], []
    current = deepcopy(history)
    for index in range(3):
        proposal = propose(current, task, 'source_0', initial_count=2, initial_radius=.08)
        if proposal['status'] != 'requires_actual_native_measurement' or proposal['initial_index'] != index:
            raise ValueError('Only center plus two fixed outcome-independent initial points allowed')
        row = dict(id=f'{task}-initial-{index:02d}', unit_point=proposal['unit_point'],
            parameter_key=proposal['parameter_key'], evaluation_key=proposal['evaluation_key'],
            identity_sha256=current['identity_sha256'], status='pending', objective=None,
            held_outcomes_used=False, native_measurement_verified=False)
        current = append_record(current, row)
        proposals.append(proposal); snapshots.append(deepcopy(current))
    return proposals, snapshots


def reference_anchor(parent, run):
    """Resolve the exact default visual replay, separately from fitted center."""
    if parent['tasks'] == ['3class']:
        spec = deepcopy(parent['baseline_anchor'])
        # This is inside the independently preserved original source capsule.
        path = Path(parent['evidence_origin_manifest']).parent.parent / spec['relative_path']
        if sha(path) != spec['sha256']:
            raise ValueError('Protected K3 default actual-image anchor changed')
        return spec, path
    inventory_path = WORK / 'kaggle_parallel_vision' / run / 'artifact_inventory' / (parent['job'] + '.json')
    inv = read(inventory_path)
    if inv.get('backup_complete') is not True:
        raise ValueError('The old K4 actual-image bank must be fully preserved')
    matches = [f for f in inv['files'] if f['name'] == 'human_outputs/batches/batch_0002/activity.npz']
    if len(matches) != 1:
        raise ValueError('One exact K4 raw-image default anchor required')
    item = matches[0]; path = Path(item['local_path']).resolve()
    if sha(path) != item['sha256']:
        raise ValueError('Preserved K4 actual-image anchor changed')
    return dict(relative_path='input_anchor/activity.npz', sha256=item['sha256'],
        ref=parent['kernel_slug'], version=1, batch=2, source_job=parent['job'],
        source_inventory_sha256=sha(inventory_path)), path


def task_inputs(task, preflight):
    run, name = PARENTS[task]
    manifest_path = ROOT / 'dist/kaggle_parallel_vision' / run / 'jobs_manifest.json'
    info = preflight['tasks'][task]
    if bind(manifest_path) != info['parent_manifest']:
        raise ValueError('Preflight parent manifest changed')
    parent = next(j for j in read(manifest_path)['jobs'] if j['job'] == name)
    origin = Path(parent['evidence_origin_manifest']).resolve()
    if bind(origin) != info['evidence_manifest'] or sha(parent['bundle_path']) != parent['bundle_sha256']:
        raise ValueError('Exact frozen source/evidence identity changed')
    capsule = load_capsule(origin.parent, sha(origin), task, parent['expected_checkpoint_sha256'][task])
    reference = deepcopy(parent['native_plan']['batches'][0]['setting'])
    anchors = deepcopy(parent['native_plan']['batches'][:3])
    anchors[2]['phase'] = 'baseline_anchor'
    anchor, path = reference_anchor(parent, run)
    return dict(parent=parent, capsule=capsule, reference=reference, anchors=anchors,
                anchor=anchor, anchor_path=path, manifest=bind(manifest_path), origin=bind(origin))


def check_inputs(objective_registration, histories, quota=None):
    """Read-only preparation gate; CUDA/runtime readiness stays unclaimed."""
    objective_registration = Path(objective_registration).resolve()
    objective = read(objective_registration)
    from behavioral.research.goal32_native_objective import SCHEMA, REQUIRED_SOURCES
    from behavioral.research.population_gain_fit import GUARDS
    if (objective.get('schema') != SCHEMA or objective.get('context') != 'source_0'
            or objective.get('max_fit_processes') != 2 or objective.get('threads_per_process') != 1
            or objective.get('choice_guards') != list(GUARDS) or objective.get('nonworse_tolerance') != 1e-12
            or objective.get('confidence_families') != {'3class':'M1','4class':'parametric'}
            or objective.get('held_outcomes_used', False)
            or not set(REQUIRED_SOURCES).issubset(objective.get('source_sha256', {}))):
        raise ValueError('Prospective nonempty ownTRAIN objective registration required')
    for name, digest in objective['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Registered objective/observer source changed: ' + name)
    # This gate reads source/group metadata, never the trial-outcome table.
    protocol = read(bound(objective['protocol']))
    prep = read(bound(objective['stimulus_preparation']))
    if (prep['protocol'] != objective['protocol']
            or any(prep['tasks'][task]['first_optimization_context'] != 'source_0'
                   for task in ('3class','4class'))):
        raise ValueError('Exact full-support original source0 metadata required')
    for task in ('3class','4class'):
        bound(prep['tasks'][task]['stimulus_plan'])
        if not any(f['fold'] == 0 and f['train_signature'] for f in protocol['tasks'][task]['folds']['source']):
            raise ValueError('Original ownTRAIN group identity is missing')
    reg, review, preflight = map(read, (CPU_REGISTRATION, CPU_REVIEW, REAL_PREFLIGHT))
    if (reg['parameter_order'] != list(ORDER) or reg['bounds'] != BOUNDS.tolist()
            or review['status'] != 'verified_CPU_only_CUDA_pending'
            or review['registration'] != bind(CPU_REGISTRATION)
            or preflight['status'] != 'verified_CPU_only_CUDA_pending'
            or preflight['CPU_review'] != bind(CPU_REVIEW)
            or preflight['portable_CPU'] != bind(CPU_PORTABLE / 'index.json')):
        raise ValueError('Fresh independent six-dimensional CPU/capsule proof required')
    bound(review['fixture'])
    for name, digest in reg['source_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError('Registered joint physical fixture source changed')
    verify_retained_implementation(ROOT)
    tasks = {}
    for task in ('3class', '4class'):
        load_index(CPU_PORTABLE, int(task[0]))
        history_path = Path(histories[task]).resolve()
        proposals, snapshots = initial_reservations(read(history_path), task, objective_registration)
        data = task_inputs(task, preflight)
        plans = []
        for proposal in proposals:
            spec = dict(task=task, context='source_0', unit_point=proposal['unit_point'],
                parameter_key=proposal['parameter_key'], method=proposal['kind'],
                reference_candidate=data['reference'], anchor_batches=data['anchors'])
            plan = make_plan(data['capsule'], task, spec)
            cfg = WangConfig(int(task[0]), batch_size=20, seed=2026110201, stim_on_ms=50, stim_off_ms=1050)
            for batch in plan['batches']:
                _, _, _, actual, _, audit = batch_input(data['capsule'], batch, cfg)
                if batch['index'] >= 3 and (actual.to_dict() != proposal['parameters']
                        or audit['spec']['mapping_sha256'] != HEADS[task]):
                    raise ValueError('Actual capsule input changed physical point/head')
            plans.append((spec, plan))
        data.update(history_path=history_path, proposals=proposals, snapshots=snapshots, plans=plans)
        tasks[task] = data
    quota_spec = None
    if quota is not None:
        quota = Path(quota).resolve(); quotas = read(quota)
        for account, profile in sum((list(v) for v in ACCOUNTS.values()), []):
            q = quotas[account]
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(q['checked_at'])).total_seconds()
            if (q['status'] != 'available' or q['profile'] != profile
                    or q['remaining_hours'] <= 0 or not 0 <= age < 600):
                raise ValueError('Fresh own-account real quota required; no contractual time cap is restored')
        quota_spec = bind(quota)
    return tasks, dict(objective_registration=bind(objective_registration),
        CPU_registration=bind(CPU_REGISTRATION), CPU_review=bind(CPU_REVIEW),
        real_capsule_preflight=bind(REAL_PREFLIGHT), quota=quota_spec,
        submission_ready=False, requires_fresh_quota_and_official_input_preflight=True)


def link_identical(source, destination, expected=None):
    """Preserve both logical paths and verify complete streams around a link."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists() or not destination.is_relative_to(WORK.resolve()) and not destination.is_relative_to((ROOT/'dist').resolve()):
        raise ValueError('Only fresh paths inside project work/dist may be linked')
    digest = sha(source)
    if expected is not None and digest != expected:
        raise ValueError('Immutable payload differs before linking')
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
        method = 'verified_SHA_identical_hardlink'
    except OSError:
        shutil.copyfile(source, destination)
        method = 'verified_copy'
    if sha(destination) != digest or sha(source) != digest:
        raise ValueError('Complete payload verification failed after materialization')
    return method


def make_payload(data, portable, bundle):
    """Override only reviewed code/fixtures; retain original wheels/evidence."""
    parent = data['parent']; portable.mkdir(parents=True)
    overrides = {p.relative_to(ROOT).as_posix(): p for folder in ('decision', 'bridge', 'behavioral')
                 for p in (ROOT/folder).rglob('*.py')}
    overrides.update({'validation_evidence/protected_kinetics/' + p.relative_to(CPU_PORTABLE).as_posix(): p
                      for p in CPU_PORTABLE.rglob('*') if p.is_file()})
    overrides[data['anchor']['relative_path']] = data['anchor_path']
    with zipfile.ZipFile(parent['bundle_path']) as previous:
        old = json.loads(previous.read('source_manifest.json'))
        if (set(previous.namelist()) != set(old['files']) | {'source_manifest.json'}
                or any(old.get(k, False) for k in ('contains_human_data', 'human_outcomes_included',
                    'human_response_targets_included', 'raw_human_records_included', 'contains_vision_weights'))):
            raise ValueError('Original capsule inventory/privacy is invalid')
        final = dict(old['files']); final.update({n: sha(p) for n, p in overrides.items()})
        manifest = dict(schema='goal32_private_six_intrinsic_source_v1', files=final,
            retained_parent_bundle_sha256=parent['bundle_sha256'], contains_human_data=False,
            human_outcomes_included=False, human_response_targets_included=False,
            raw_human_records_included=False, contains_vision_weights=False,
            contains_frozen_human_trained_heads=parent['tasks'] == ['3class'],
            fixed_SNN_and_connector=True, actual_training_scope_declared_per_job_and_input=True,
            wheelhouse_verified_from_source_not_republished=True,
            explicit_circuit_extension='registered six intrinsic physical runtime vectors')
        with zipfile.ZipFile(bundle, 'x', zipfile.ZIP_STORED) as output:
            for name in sorted(final):
                target = (portable/name).resolve()
                if not target.is_relative_to(portable.resolve()):
                    raise ValueError('Unsafe capsule member')
                if name in old['files']:
                    with previous.open(name) as stream:
                        if hashlib.file_digest(stream, 'sha256').hexdigest() != old['files'][name]:
                            raise ValueError('Original source/wheel changed')
                if name in overrides:
                    source = overrides[name]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if name.endswith('.py'):
                        # Never hardlink mutable repository code into an immutable source.
                        shutil.copyfile(source, target)
                    else:
                        link_identical(source, target, final[name])
                    source_stream = target.open('rb')
                else:
                    source_stream = previous.open(name)
                info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                info.create_system = 3; info.external_attr = 0o600 << 16
                with source_stream, output.open(info, 'w') as dest:
                    state = hashlib.sha256()
                    # Materialize non-wheel inputs for independent foreign-CWD checks.
                    local = None
                    if name not in overrides and not name.startswith('wheelhouse/'):
                        target.parent.mkdir(parents=True, exist_ok=True); local = target.open('xb')
                    try:
                        for block in iter(lambda: source_stream.read(1024*1024), b''):
                            state.update(block); dest.write(block)
                            if local is not None: local.write(block)
                    finally:
                        if local is not None: local.close()
                    if state.hexdigest() != final[name]:
                        raise ValueError('Assembled immutable source member differs')
            encoded = json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()
            output.writestr('source_manifest.json', encoded)
            (portable/'source_manifest.json').write_bytes(encoded)
    return bind(bundle)


def storage_forecast(tasks):
    """Count six logical ZIPs, all outputs, source copies and save reserve."""
    logical_zip = sum(3 * Path(d['parent']['bundle_path']).stat().st_size for d in tasks.values())
    # Original controls published smaller files; 4MiB per batch plus eight
    # fixed proof artifacts/job is conservative for these complete R1 banks.
    outputs = sum(sum((len(plan['batches']) + 8) * 4*1024**2 for _, plan in d['plans']) for d in tasks.values())
    source = sum(Path(d['parent']['bundle_path']).stat().st_size for d in tasks.values())
    required = logical_zip + outputs + source + SAVE_RESERVE
    return dict(required_bytes=required, six_logical_source_ZIP_bytes=logical_zip,
        immutable_source_copy_allowance_bytes=source, full_output_forecast_bytes=outputs,
        save_reserve_bytes=SAVE_RESERVE, hardlink_reduction_not_required_for_gate=True)


def build(stamp, objective_registration, histories, quota=None, *, check_only=False):
    tick, cpu = time.monotonic(), time.process_time()
    if not re.fullmatch(r'\d{8}t\d{6}z', stamp):
        raise ValueError('Use a fresh canonical UTC timestamp YYYYMMDDtHHMMSSz')
    tasks, proof = check_inputs(objective_registration, histories, quota)
    storage = storage_forecast(tasks); free = shutil.disk_usage(WORK).free
    if free < storage['required_bytes']:
        raise OSError('Six full published banks plus source copies and 512MiB save reserve do not fit')
    if check_only:
        return dict(status='preparation_preflight_only', bindings=proof, storage=storage,
            current_free_bytes=free, jobs_prepared=0, new_native_jobs=0, new_human_fits=0,
            canonical_batches={task: len(d['plans'][0][1]['batches']) for task, d in tasks.items()},
            planned_new_native_paths=3780, human_fit_accepted=False, goal_complete=False)
    run = 'goal32-six-intrinsic-initial-' + stamp
    target, work = ROOT/'dist/kaggle_parallel_vision'/run, WORK/'kaggle_parallel_vision'/run
    if target.exists() or work.exists():
        raise FileExistsError('Preserve every unique preparation; never overwrite or duplicate a run')
    target.mkdir(parents=True); work.mkdir(parents=True)
    write_json(work/'preparation_started.json', dict(status='preparing_not_submitted', bindings=proof,
        storage=storage, free_before_bytes=free, raw_human_upload=False, new_native_jobs=0))
    design_path = work/'native_measurement_design.json'
    jobs, specs, bundles = [], {}, {}
    for task, data in tasks.items():
        portable = work/'source_portable'/task
        canonical = target/('source_' + task + '.zip')
        bundles[task] = make_payload(data, portable, canonical)
        for index, ((account, profile), proposal, snapshot, (spec, plan)) in enumerate(zip(
                ACCOUNTS[task], data['proposals'], data['snapshots'], data['plans'])):
            name = f'wang-g32-{task[0]}c-p{index}'
            directory = target/name; directory.mkdir()
            # Each account owns an upload path; content is physically shared.
            bundle = target/(name + '-source.zip')
            link_identical(canonical, bundle, bundles[task]['sha256'])
            history_path = work/'histories'/task/f'pending_{index:02d}.json'
            write_json(history_path, snapshot)
            job = deepcopy(data['parent'])
            for key in list(job):
                if key.startswith('current_') or key in ('notebook_sha256', 'private_patch_input',
                    'private_patch_path', 'bundle_assembly', 'pilot_base_bundle_path', 'pilot_base_bundle_sha256'):
                    job.pop(key, None)
            job.update(job=name, account=account, profile=profile, directory=str(directory),
                kernel_slug=account+'/'+name+'-'+stamp, run_id=run, round_id='20261031t201300z',
                stage='research_goal32_six_intrinsic_actual_native_initial',
                family='Frozen protected SNN/connector; six-intrinsic full-native ownTRAIN objective',
                operation='initial_reference_and_antithetic_local_Sobol_native_measurement',
                bundle_path=str(bundle), bundle_sha256=bundles[task]['sha256'],
                bundle_input=dict(ref=account+'/g32-six-src-'+bundles[task]['sha256'][:12],
                    file_name='goal32_native_source.bin', sha256=bundles[task]['sha256'], is_private=True, version=1),
                gpu_required=True, requested_machine_shape='NvidiaTeslaT4', required_GPU_workers=2,
                current_joint_intrinsic_v30=True, current_goal32_six_intrinsic=True,
                native_execution=BACKEND, native_plan=plan, native_seed=2026110201,
                recurrent_fitting=True, circuit_variant='six_intrinsic_native_runtime_v30',
                changed_parameters=proposal['parameters'], snn_training=False, human_fitting=False,
                human_data_uploaded=False, human_supervised_connector=task == '3class',
                joint_intrinsic_design=spec, baseline_anchor=data['anchor'],
                objective_registration_sha256=proof['objective_registration']['sha256'],
                GP_history_identity_sha256=snapshot['identity_sha256'],
                GP_support_sha256=snapshot['identity']['support_sha256'],
                GP_evaluation_key=proposal['evaluation_key'], GP_pending_record_id=snapshot['records'][-1]['id'],
                evidence_origin_manifest=data['origin']['path'],
                evidence_capsule=dict(relative_directory='human_evidence' if task == '3class' else 'evidence_inputs',
                    manifest_sha256=data['origin']['sha256']),
                synaptic_CPU_reference=dict(relative_directory='validation_evidence/protected_kinetics',
                    manifest_sha256=sha(CPU_PORTABLE/'report.json')),
                CPU_portable_index_sha256=sha(CPU_PORTABLE/'index.json'),
                stimulus_envelope_ms=1050., wall_seconds=43200, software_notebook_cap_seconds=None,
                no_automatic_retry=False, no_automatic_next_stage=True, expected_version_number=1)
            job['expected_input_versions'] = {job['bundle_input']['ref'].split('/')[1]: dict(owner=account, version=1)}
            boot = BOOT.replace('behavioral.research.nmda_charge_image_gpu', 'behavioral.research.joint_intrinsic_image_gpu').replace(
                'validation_evidence/nmda_charge', 'validation_evidence/protected_kinetics')
            encoded = base64.b64encode(lzma.compress(json.dumps(job, sort_keys=True, separators=(',', ':')).encode())).decode()
            body = boot.replace('JOB_LITERAL', repr(encoded)); ast.parse(body)
            notebook = directory/'native_images.ipynb'
            write_json(notebook, dict(nbformat=4, nbformat_minor=5,
                metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')),
                cells=[dict(cell_type='markdown', metadata={}, source='# Goal32 full native six-intrinsic initial measurement\n'
                    'Frozen SNN/connector; 20 isolated full circuits/device, two T4s. R1 screening is not final R10 or accepted fit.'),
                    dict(cell_type='code', metadata={}, source=body, execution_count=None, outputs=[])]))
            job['notebook_sha256'] = sha(notebook)
            meta = read(Path(data['parent']['directory'])/'kernel-metadata.json')
            meta.update(id=job['kernel_slug'], title=job['kernel_slug'].split('/')[1], code_file=notebook.name,
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
                dataset_sources=[job['bundle_input']['ref']], kernel_sources=[], competition_sources=[], machine_shape='NvidiaTeslaT4')
            write_json(directory/'kernel-metadata.json', meta); write_json(directory/'job-spec.json', job)
            jobs.append(job); specs[name] = spec
    design = dict(schema='prospective_goal32_six_intrinsic_initial_native_measurements_v1',
        status='prepared_before_any_new_native_measurement', recorded_at=datetime.now(timezone.utc).isoformat(),
        run_id=run, jobs=specs, bindings=proof, parameter_order=list(ORDER), bounds=BOUNDS.tolist(),
        histories={task: bind(data['history_path']) for task, data in tasks.items()},
        reserved_histories={task: bind(work/'histories'/task/'pending_02.json') for task in tasks},
        source_sha256={str(p.relative_to(ROOT)).replace('\\', '/'): sha(p) for p in (
            Path(__file__), ROOT/'tools/joint_intrinsic_source.py',
            ROOT/'behavioral/research/goal32_gp_search.py', ROOT/'behavioral/research/joint_intrinsic_domain.py',
            ROOT/'behavioral/research/joint_intrinsic_image_plan.py', ROOT/'behavioral/research/joint_intrinsic_image_gpu.py',
            ROOT/'behavioral/research/joint_intrinsic_image_validation.py', ROOT/'tools/collect_joint_intrinsic_images.py')},
        selection='Actual verified center scored first. GP may consume only actual ownTRAIN objective or explicit infeasibility; no held outcomes or surrogate scores.',
        raw_human_upload=False, new_SNN_training=False, new_connector_training=False,
        planned_new_native_paths=3780, native_repeats_per_image=1, final_R10_confirmation=False,
        best_replaced=False, human_fit_accepted=False, goal_complete=False)
    write_json(design_path, design)
    manifest_path = target/'jobs_manifest.json'
    write_json(manifest_path, dict(schema='parallel_vision_jobs_v1', run_id=run, round_id='20261031t201300z',
        stage=jobs[0]['stage'], native_measurement_design=bind(design_path), jobs=jobs))
    state_path = work/'deployment.json'
    write_json(state_path, dict(schema='parallel_vision_deployment_v1', run_id=run,
        jobs_manifest=str(manifest_path), status='prepared_not_submitted', jobs={j['job']: dict(
            ref=j['kernel_slug'], status='PREPARED_NOT_SUBMITTED', version_number=None,
            account=j['account'], profile=j['profile']) for j in jobs}))
    result = dict(status='prepared_not_submitted', run_id=run, jobs_manifest=bind(manifest_path), state=str(state_path),
        native_measurement_design=bind(design_path), immutable_task_bundles=bundles, bindings=proof,
        input_weight_backup_root=str(WORK/'kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights'),
        storage=storage, free_before_bytes=free, free_after_bytes=shutil.disk_usage(work).free,
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick,
        planned_new_native_paths=3780, prepared_jobs=6, new_native_jobs=0, new_human_fits=0,
        requires_independent_input_preflight_and_fresh_quota=True, human_fit_accepted=False, goal_complete=False)
    write_json(work/'preparation.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stamp', required=True)
    parser.add_argument('--objective-registration', type=Path, required=True)
    parser.add_argument('--history-3class', type=Path, required=True)
    parser.add_argument('--history-4class', type=Path, required=True)
    parser.add_argument('--quota', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    print(json.dumps(build(args.stamp, args.objective_registration,
        {'3class': args.history_3class, '4class': args.history_4class}, args.quota, check_only=args.check_only)))
