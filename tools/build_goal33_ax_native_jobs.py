"""Prepare native jobs for explicit Ax trial requests; never propose or submit.

The initial immutable GPU ZIP/private dataset is reused byte for byte. Legacy
GP-prefixed job fields are native proof envelopes only: they contain no measured
J and never call the old acquisition code. Ax owns the separate analysis state.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import time

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from tools import build_goal32_adaptive_jobs as retained
from tools.kaggle_parallel_vision import write_json, state_lock
from behavioral.research.joint_intrinsic_domain import circuit, key
from behavioral.research.joint_intrinsic_image_plan import load_capsule, make_plan

ROOT, WORK = retained.ROOT, retained.WORK
read, sha, bind, bound = retained.read, retained.sha, retained.bind, retained.bound
SCHEMA = 'goal33_ax_native_candidates_v1'
TASKS = ('3class', '4class')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def initial_stage(jobs, bank_path):
    jobs, bank_path = Path(jobs).resolve(), Path(bank_path).resolve()
    manifest, bank = read(jobs), read(bank_path)
    work = WORK/'kaggle_parallel_vision'/manifest['run_id']
    prep = read(work/'preparation.json')
    design = bound(manifest['native_measurement_design'])
    if (len(manifest['jobs']) != 6 or prep['jobs_manifest'] != bind(jobs)
            or bank['schema'] != 'verified_six_intrinsic_full_noisy_R1_v30'
            or bank['status'] != 'verified' or bank['jobs_manifest'] != bind(jobs)
            or bank['design'] != manifest['native_measurement_design']):
        raise ValueError('Exact preserved six-job initial native bank required')
    terminal = bound(bank['terminal_state'])
    if terminal['run_id'] != manifest['run_id']:
        raise ValueError('Initial terminal run differs')
    for job in manifest['jobs']:
        saved = terminal['jobs'][job['job']]
        if (saved['status'] != 'COMPLETE' or saved['version_number'] != 1
                or saved['ref'] != job['kernel_slug']):
            raise ValueError('Every exact initial notebook must be terminal COMPLETE')
    objective = design['bindings']['objective_registration']
    if prep['bindings']['objective_registration'] != objective:
        raise ValueError('Initial native provenance objective differs')
    bound(objective)
    execution = read(work/'execution_registration.json')
    if (execution['jobs_manifest'] != bind(jobs)
            or execution['native_design'] != manifest['native_measurement_design']):
        raise ValueError('Initial immutable execution provenance differs')
    # Do not require the old, user-paused controller to perform new scoring.
    return dict(manifest=manifest, manifest_binding=bind(jobs), work=work,
        design=design, objective=objective, bank=bind(bank_path),
        terminal=bank['terminal_state'], preparation=prep, execution=execution)


def validate_requests(value, stage):
    """Bind Ax requests to real native source/support and a new analysis scope."""
    if (value.get('schema') != SCHEMA or value.get('optimizer') != 'Ax'
            or value.get('initial_jobs') != stage['manifest_binding']
            or value.get('native_objective_registration') != stage['objective']
            or set(value.get('tasks', {})) != set(TASKS)):
        raise ValueError('Explicit two-task Ax native request receipt required')
    analysis = value['analysis_registration']; bound(analysis)
    result = {}
    for task in TASKS:
        item = value['tasks'][task]
        identity = item['identity']
        original = bound(stage['design']['reserved_histories'][task])['identity']
        if (item.get('context') != 'source_0' or identity['task'] != task
                or identity['context'] != 'source_0'
                or identity['head_sha256'] != original['head_sha256']
                or identity['support_sha256'] != original['support_sha256']
                or identity['objective_sha256'] != analysis['sha256']
                or fingerprint(identity) != item['identity_sha256']):
            raise ValueError('Ax task/head/ownTRAIN support/analysis identity differs')
        # This must be an immutable snapshot after Ax generated this batch.
        bound(item['ax_state_binding'])
        history = bound(item['history_binding'])
        if history.get('identity_sha256') != item['identity_sha256']:
            raise ValueError('Ax measured history and request identity differ')
        candidates = item.get('candidates', [])
        if len(candidates) != 3:
            raise ValueError('This finite dispatch requires exactly three Ax requests per task')
        previous = {r['parameter_key'] for r in history.get('records', [])
                    if r.get('status') not in ('pending',)}
        previous.update(e['kinetic_point']['parameter_key'] if 'kinetic_point' in e else e['parameter_key']
                        for e in bound(stage['bank'])['candidates'] if e['task'] == task)
        seen, trial_ids = set(), set()
        for candidate in candidates:
            trial = candidate.get('trial_index')
            unit = candidate.get('unit_point')
            physical = circuit(unit)
            parameter = key(task, 'source_0', unit)
            evaluation = fingerprint(dict(identity_sha256=item['identity_sha256'], parameter_key=parameter))
            if (type(trial) is not int or trial < 0 or trial in trial_ids
                    or candidate.get('status') != 'pending'
                    or candidate.get('parameter_key') != parameter
                    or candidate.get('evaluation_key') != evaluation
                    or parameter in seen or parameter in previous
                    or np.array_equal(np.asarray(unit), np.full(6, .5))
                    or candidate.get('objective') is not None):
                raise ValueError('Duplicate/measured/center/foreign Ax candidate or fabricated objective')
            candidate_parameters = candidate.get('parameters')
            if candidate_parameters is not None and candidate_parameters != physical.to_dict():
                raise ValueError('Ax physical parameters differ from bounded coordinates')
            seen.add(parameter); trial_ids.add(trial)
        pending = {r['parameter_key'] for r in history.get('records', []) if r.get('status') == 'pending'}
        if pending and pending != seen:
            raise ValueError('Resolve other pending native requests before this finite dispatch')
        result[task] = dict(item=item, original_identity=original)
    return result


def native_reservations(task, requests, identity):
    """Legacy envelope is pending native provenance, never a second optimizer."""
    identity_sha = fingerprint(identity)
    history = dict(schema='goal32_native_GP_history_v1', identity=deepcopy(identity),
        identity_sha256=identity_sha, records=[], transitions=[], parent_snapshot_sha256=None,
        role='native_provenance_reservations_only_not_an_optimizer_history')
    for request in requests:
        parameter = request['parameter_key']
        history['records'].append(dict(id=f'ax-{task}-{request["trial_index"]}',
            unit_point=request['unit_point'], parameter_key=parameter,
            evaluation_key=fingerprint(dict(identity_sha256=identity_sha, parameter_key=parameter)),
            identity_sha256=identity_sha, status='pending', objective=None,
            held_outcomes_used=False, native_measurement_verified=False))
    return history


def reserve_trial_intents(prepared, run, request_binding):
    """A rewritten request receipt cannot prepare the same native trial twice."""
    intents = {candidate['evaluation_key']:WORK/'goal33_ax_trial_preparation_intents'/(candidate['evaluation_key']+'.json')
        for data in prepared.values() for candidate in data['item']['candidates']}
    with ExitStack() as stack:
        for path in sorted(intents.values()): stack.enter_context(state_lock(path))
        if any(path.exists() for path in intents.values()):
            raise FileExistsError('An Ax evaluation already has a native preparation; reconcile before another')
        for evaluation, path in intents.items():
            write_json(path, dict(status='preparing_not_submitted', run_id=run,
                Ax_evaluation_key=evaluation, requests=request_binding, new_native_jobs=0))
    return intents


def build(stamp, initial_jobs, initial_bank, requests_path, prior_costs, *, quota=None, check_only=False):
    cpu, tick = time.process_time(), time.monotonic()
    if not re.fullmatch(r'\d{8}t\d{6}z', stamp):
        raise ValueError('A fresh immutable UTC stamp is required')
    stage = initial_stage(initial_jobs, initial_bank)
    request_binding = bind(requests_path)
    request = read(requests_path)
    prepared = validate_requests(request, stage)
    costs = bind(prior_costs)
    if bound(costs).get('all_prior_charges_retained') is not True:
        raise ValueError('Append-only current cost ledger required')
    plans, sources, journals = {}, {}, {}
    for task, data in prepared.items():
        parents = [j for j in stage['manifest']['jobs'] if j['tasks'] == [task]]
        if len(parents) != 3 or len({j['account'] for j in parents}) != 3:
            raise ValueError('The original three separately certified task accounts are required')
        source = stage['work']/'source_portable'/task
        parent = parents[0]; cap = parent['evidence_capsule']
        capsule = load_capsule(source/cap['relative_directory'], cap['manifest_sha256'], task,
                               parent['expected_checkpoint_sha256'][task])
        rows = []
        for parent, candidate in zip(parents, data['item']['candidates']):
            journal = retained.check_source(parent, stage)
            spec = deepcopy(parent['joint_intrinsic_design'])
            spec.update(unit_point=candidate['unit_point'], parameter_key=candidate['parameter_key'], method='Ax_actual_native')
            rows.append((parent, candidate, spec, make_plan(capsule, task, spec), journal))
        plans[task] = rows; sources[task] = source
    quota_binding = None
    if quota is not None:
        q = read(quota)
        for rows in plans.values():
            for parent, *_ in rows:
                current = q[parent['account']]
                age = (datetime.now(timezone.utc)-datetime.fromisoformat(current['checked_at'])).total_seconds()
                if (current['status'] != 'available' or current['profile'] != parent['profile']
                        or current['remaining_hours'] <= 0 or not 0 <= age < 600):
                    raise ValueError('Fresh actual account quota is required')
        quota_binding = bind(quota)
    future = sum((len(p[3]['batches'])+8)*4*1024**2 for rows in plans.values() for p in rows)
    fallback = sum(p.stat().st_size for s in sources.values() for p in s.rglob('*')
                   if p.is_file() and '__pycache__' not in p.parts)
    storage = dict(full_output_forecast_bytes=future, portable_copy_fallback_bytes=fallback,
        save_reserve_bytes=retained.SAVE_RESERVE, required_bytes=future+fallback+retained.SAVE_RESERVE+8*1024**2)
    if shutil.disk_usage(WORK).free < storage['required_bytes']:
        raise OSError('All future artifacts and the save reserve must fit before preparation')
    if check_only:
        return dict(status='Ax_native_preparation_preflight_only', requests=request_binding,
                    storage=storage, new_jobs_prepared=0, new_native_jobs=0)
    run = 'goal33-Ax-native-'+stamp
    target, work = ROOT/'dist/kaggle_parallel_vision'/run, WORK/'kaggle_parallel_vision'/run
    if target.exists() or work.exists():
        raise FileExistsError('Never overwrite an Ax batch')
    intent = WORK/'goal33_ax_preparation_intents'/(request_binding['sha256']+'.json')
    with state_lock(intent):
        if intent.exists():
            raise FileExistsError('This exact Ax request already has a preparation; reconcile it')
        trial_intents = reserve_trial_intents(prepared, run, request_binding)
        write_json(intent, dict(status='preparing_not_submitted', run_id=run, requests=request_binding))
        target.mkdir(parents=True); work.mkdir(parents=True)
        jobs, specs, envelopes, source_views = [], {}, {}, {}
        for task, rows in plans.items():
            source_views[task] = retained.clone_portable(sources[task], work/'source_portable'/task)
            history = native_reservations(task, prepared[task]['item']['candidates'], prepared[task]['original_identity'])
            history_path = work/'native_provenance_reservations'/f'{task}.json'
            write_json(history_path, history); envelopes[task] = bind(history_path)
            for parent, candidate, spec, plan, journal in rows:
                trial = candidate['trial_index']; name = f'wang-g33ax-{task[0]}c-t{trial}'
                directory = target/name; directory.mkdir()
                native_row = next(r for r in history['records'] if r['parameter_key'] == candidate['parameter_key'])
                job = deepcopy(parent); job.pop('notebook_sha256', None)
                job.update(job=name, directory=str(directory), run_id=run,
                    kernel_slug=parent['account']+'/'+name+'-'+stamp,
                    stage='research_goal33_Ax_six_intrinsic_actual_native', operation='actual_native_measurement_for_Ax_trial',
                    native_plan=plan, changed_parameters=circuit(candidate['unit_point']).to_dict(), joint_intrinsic_design=spec,
                    GP_evaluation_key=native_row['evaluation_key'], GP_pending_record_id=native_row['id'],
                    GP_history_identity_sha256=history['identity_sha256'], GP_support_sha256=history['identity']['support_sha256'],
                    GP_fields_role='native_provenance_only_no_custom_GP_acquisition',
                    Ax_trial_index=trial, Ax_evaluation_key=candidate['evaluation_key'],
                    Ax_identity_sha256=prepared[task]['item']['identity_sha256'], Ax_requests=request_binding,
                    Ax_analysis_registration=request['analysis_registration'],
                    Ax_state_snapshot=prepared[task]['item']['ax_state_binding'],
                    adaptive_initial_stage=stage['manifest_binding'])
                nb = read(Path(parent['directory'])/'native_images.ipynb')
                nb['cells'][1]['source'] = retained.replace_notebook_job(nb['cells'][1]['source'], job)
                nb['cells'][0]['source'] = '# Ax requested actual-native Wang trial\nFrozen initial GPU source reused; no human targets uploaded.'
                notebook = directory/'native_images.ipynb'; write_json(notebook, nb); job['notebook_sha256'] = sha(notebook)
                metadata = read(Path(parent['directory'])/'kernel-metadata.json')
                metadata.update(id=job['kernel_slug'], title=job['kernel_slug'].split('/')[1], code_file=notebook.name)
                write_json(directory/'kernel-metadata.json', metadata); write_json(directory/'job-spec.json', job)
                destination = work/'source_uploads'/(name+'.json'); destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(journal, destination)
                if sha(destination) != sha(journal): raise ValueError('Private source receipt changed')
                jobs.append(job); specs[name] = spec
        bindings = dict(stage['design']['bindings'], initial_stage=stage['manifest_binding'],
            initial_verified_bank=stage['bank'], objective_registration=stage['objective'],
            Ax_analysis_registration=request['analysis_registration'], Ax_requests=request_binding,
            prior_actual_costs=costs, quota=quota_binding)
        design_path = work/'native_measurement_design.json'
        design = dict(schema='prospective_goal33_Ax_native_measurements_v1', status='prepared_not_submitted',
            run_id=run, jobs=specs, bindings=bindings, reserved_histories=envelopes,
            reserved_histories_role='native_provenance_only_not_optimizer', reference_bank=stage['bank'],
            source_manifest_views=source_views, source_sha256=stage['design']['source_sha256'],
            Ax_requests=request_binding, planned_new_native_paths=sum(180*int(j['tasks'][0][0]) for j in jobs),
            native_repeats_per_image=1, final_R10_confirmation=False, new_source_uploads=0,
            raw_human_upload=False, human_fit_accepted=False, goal_complete=False)
        write_json(design_path, design)
        manifest_path = target/'jobs_manifest.json'
        write_json(manifest_path, dict(schema='parallel_vision_jobs_v1', run_id=run,
            round_id=stage['manifest']['round_id'], stage=jobs[0]['stage'],
            native_measurement_design=bind(design_path), jobs=jobs))
        state = work/'deployment.json'
        write_json(state, dict(schema='parallel_vision_deployment_v1', run_id=run, jobs_manifest=str(manifest_path),
            status='prepared_not_submitted', jobs={j['job']:dict(ref=j['kernel_slug'], account=j['account'],
                profile=j['profile'], status='PREPARED_NOT_SUBMITTED', version_number=None) for j in jobs}))
        result = dict(status='prepared_not_submitted', run_id=run, jobs_manifest=bind(manifest_path),
            state=str(state), native_measurement_design=bind(design_path), bindings=bindings,
            storage=storage, input_weight_backup_root=stage['preparation']['input_weight_backup_root'],
            required_reference_bank=stage['bank'], Ax_requests=request_binding,
            free_after_bytes=shutil.disk_usage(work).free, new_source_uploads=0,
            new_native_jobs=0, prepared_jobs=len(jobs), actual_process_seconds=time.process_time()-cpu,
            wall_seconds=time.monotonic()-tick, human_fit_accepted=False, goal_complete=False)
        write_json(work/'preparation.json', result)
        write_json(intent, dict(status='prepared_not_submitted', run_id=run,
            requests=request_binding, jobs_manifest=bind(manifest_path)))
        for evaluation, path in trial_intents.items():
            write_json(path, dict(status='prepared_not_submitted', run_id=run,
                Ax_evaluation_key=evaluation, requests=request_binding,
                jobs_manifest=bind(manifest_path), new_native_jobs=0))
        return result


def preflight(jobs, output):
    """Retain the original native proof checks and add the Ax request boundary."""
    from tools.goal32_native_api import preflight as native_preflight
    jobs, output = Path(jobs).resolve(), Path(output).resolve()
    manifest = read(jobs)
    work = WORK/'kaggle_parallel_vision'/manifest['run_id']
    preparation = read(work/'preparation.json')
    design = bound(manifest['native_measurement_design'])
    requests = bound(design['Ax_requests'])
    initial = initial_stage(design['bindings']['initial_stage']['path'], design['reference_bank']['path'])
    validate_requests(requests, initial)
    if (preparation['Ax_requests'] != design['Ax_requests'] or preparation['jobs_manifest'] != bind(jobs)
            or design['reserved_histories_role'] != 'native_provenance_only_not_optimizer'):
        raise ValueError('Ax/native preparation bindings differ')
    if output.exists(): raise FileExistsError('Preserve each independent preflight')
    proof = native_preflight(jobs, output)
    ax_proof = dict(schema='goal33_Ax_request_and_native_input_preflight_v1',
        status='verified_not_submitted', jobs_manifest=bind(jobs), Ax_requests=design['Ax_requests'],
        analysis_registration=requests['analysis_registration'], native_preflight=bind(output),
        exact_initial_source_reused=True, new_center_simulations=0, raw_human_upload=False,
        Ax_tell_performed=False, Ax_ask_performed=False, new_native_jobs=0)
    write_json(work/'Ax_request_preflight_01.json', ax_proof)
    return ax_proof


def register(jobs, output, quota, reference_caches, *, bulk_backup=False):
    """Freeze a finite controller after offline input proof and fresh API quota."""
    jobs, output = Path(jobs).resolve(), Path(output).resolve()
    if output.exists(): raise FileExistsError('Preserve the immutable execution registration')
    manifest = read(jobs); work = WORK/'kaggle_parallel_vision'/manifest['run_id']
    prep = read(work/'preparation.json'); design = bound(manifest['native_measurement_design'])
    requests = bound(design['Ax_requests']); analysis = bound(requests['analysis_registration'])
    proof_path = work/'Ax_request_preflight_01.json'; proof = read(proof_path)
    if (proof['status'] != 'verified_not_submitted' or proof['jobs_manifest'] != bind(jobs)
            or proof['Ax_requests'] != design['Ax_requests']
            or bound(proof['native_preflight'])['jobs_manifest'] != bind(jobs)
            or prep['bindings']['Ax_analysis_registration'] != requests['analysis_registration']):
        raise ValueError('Exact independent Ax/native preflight required before dispatch')
    quotas = read(quota); journals = []
    for job in manifest['jobs']:
        item = quotas[job['account']]
        age = (datetime.now(timezone.utc)-datetime.fromisoformat(item['checked_at'])).total_seconds()
        if (item['status'] != 'available' or item['profile'] != job['profile']
                or item['remaining_hours'] <= 0 or not 0 <= age < 600):
            raise ValueError('A fresh actual available account quota snapshot is required')
        journal = work/'source_uploads'/(job['job']+'.json'); saved = read(journal)
        if (saved['status'] != 'ready_private_v1' or saved['ref'] != job['bundle_input']['ref']
                or saved['version'] != 1 or saved['bundle_sha256'] != job['bundle_sha256']):
            raise ValueError('Each exact own-account immutable private source is required')
        journals.append(bind(journal))
    caches = {}
    for task in TASKS:
        path = Path(reference_caches[task]).resolve()
        if path.is_dir(): path /= 'reference_observer_cache.json'
        value = read(path)
        if value['identity']['registration'] != requests['analysis_registration'] or value['identity']['task'] != task:
            raise ValueError('Use only the new analysis registration exact initial center observer cache')
        certificate = bound(value['certificate'])
        if certificate['status'] != 'independently_replayed_TRAIN_calibration':
            raise ValueError('The initial reference observer cache needs independent replay')
        caches[task] = bind(path)
    closure = set(analysis['source_sha256']) | {
        'tools/build_goal33_ax_native_jobs.py', 'tools/monitor_goal33_ax_native.py',
        'tools/build_goal32_adaptive_jobs.py', 'tools/goal32_native_api.py',
        'tools/score_goal33_native_point.py', 'tools/backup_vision_outputs.py',
        'tools/collect_joint_intrinsic_images.py', 'tools/kaggle_parallel_vision.py'}
    if bulk_backup:closure.update(('tools/backup_vision_outputs_zip.py','tools/backup_zip_transport.py'))
    value = dict(schema='registered_goal33_Ax_native_execution_v1', status='ready_for_single_exact_submission',
        recorded_at=datetime.now(timezone.utc).isoformat(), run_id=manifest['run_id'],
        jobs_manifest=bind(jobs), native_design=manifest['native_measurement_design'],
        state_path=str((work/'deployment.json').resolve()), input_preflight=bind(proof_path),
        analysis_registration=requests['analysis_registration'],
        native_objective_registration=requests['native_objective_registration'],
        reference_bank=design['reference_bank'], reference_observer_caches=caches,
        Ax_requests=design['Ax_requests'], private_source_journals=journals, quota=bind(quota),
        source_sha256={name:sha(ROOT/name) for name in sorted(closure)},
        input_weight_backup_root=prep['input_weight_backup_root'], prior_costs=prep['bindings']['prior_actual_costs'],
        API_interpreter='C:/Users/YRS/AppData/Local/Programs/Python/Python313/python.exe',
        numerical_interpreter=str(WORK/'vision_runtime/Scripts/python.exe'),
        artifact_backup_script='tools/backup_vision_outputs_zip.py' if bulk_backup else 'tools/backup_vision_outputs.py',
        child_idle_watchdogs_seconds=dict(status=300., backup=3600., collection=1800., scoring=1260., quota=300.),
        one_finite_controller=True, max_local_fitters=2, recurring_scheduler='paused',
        fresh_center_simulation=False, auto_new_scientific_jobs=False,
        technical_retry='cause_verified_standing_authorization_not_scientific_infeasibility',
        raw_human_upload=False, human_fit_accepted=False, goal_complete=False)
    write_json(output, value); return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', choices=('build', 'preflight', 'register'), default='build')
    parser.add_argument('--stamp')
    for field in ('initial-jobs', 'initial-bank', 'requests', 'prior-costs'):
        parser.add_argument('--'+field, type=Path)
    parser.add_argument('--jobs', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--quota', type=Path)
    for task in TASKS: parser.add_argument('--reference-cache-'+task, type=Path)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--bulk-backup', action='store_true',help='Opt in to exact-version terminal ZIP transport; scientific code unchanged')
    a = parser.parse_args()
    if a.action == 'build':
        if any(v is None for v in (a.stamp, a.initial_jobs, a.initial_bank, a.requests, a.prior_costs)):
            parser.error('Build needs stamp, initial-jobs, initial-bank, requests and prior-costs')
        result = build(a.stamp, a.initial_jobs, a.initial_bank, a.requests, a.prior_costs,
                       quota=a.quota, check_only=a.check_only)
    elif a.action == 'preflight':
        if a.jobs is None or a.output is None: parser.error('Preflight needs jobs and output')
        result = preflight(a.jobs, a.output)
    else:
        caches = {task:getattr(a, 'reference_cache_'+task) for task in TASKS}
        if a.jobs is None or a.output is None or a.quota is None or any(v is None for v in caches.values()):
            parser.error('Register needs jobs, output, quota and both reference-cache directories')
        result = register(a.jobs, a.output, a.quota, caches, bulk_backup=a.bulk_backup)
    print(json.dumps(dict(status=result['status'], prepared_jobs=result.get('prepared_jobs', 0), new_native_jobs=0)))
