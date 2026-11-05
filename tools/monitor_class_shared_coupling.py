"""Preserve/verify/score one Ax native batch, then hand actual receipts to Ax.

This finite controller never submits a notebook and never calls an acquisition
function. It reuses the initial center bank and its exact observer cache. A host
Ax loop may tell verified results and ask after this controller is terminal.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '1'
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import write_json, state_lock

CONSTRAINTS = ('choice_jsd', 'accuracy_mae', 'max_response_bias', 'tie_fraction', 'timeout_fraction')
BACKUP_SCRIPTS = ('tools/backup_vision_outputs.py', 'tools/backup_vision_outputs_zip.py')


def backup_script(reg):
    script=reg.get('artifact_backup_script',BACKUP_SCRIPTS[0])
    if script not in BACKUP_SCRIPTS:raise ValueError('Unregistered artifact transport')
    if script==BACKUP_SCRIPTS[1]:
        for name in (script,'tools/backup_zip_transport.py','tools/backup_vision_outputs.py'):
            if name not in reg['source_sha256']:raise ValueError('Bulk transport dependency must be hash-bound')
    return script


def read(path):
    for attempt in range(20):
        try:return json.loads(Path(path).read_text(encoding='utf-8-sig'))
        except PermissionError:
            if attempt==19:raise
            time.sleep(.05)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('An immutable controller input binding changed')
    return read(spec['path'])


def actual_measurement(job, result, result_binding, analysis, bank, reference):
    """No surrogate/unknown J may cross the native-to-Ax tell boundary."""
    if (result.get('schema') != 'goal33_class_shared_actual_native_ownTRAIN_objective_v33'
            or result.get('task') != job['tasks'][0] or result.get('context') != 'source_0'
            or result.get('parameter_key') != job['class_shared_coupling_design']['parameter_key']
            or result.get('registration') != analysis or result.get('native_bank') != bank
            or result.get('reference_bank') != reference
            or result.get('actual_native_objective') is not True
            or result.get('score_is_surrogate_prediction') is not False
            or result.get('held_human_outcomes_read') is not False):
        raise ValueError('Ax can consume only this exact owned actual native scorer receipt')
    item = dict(task=job['tasks'][0], context='source_0', trial_index=job['Ax_trial_index'],
        evaluation_key=job['Ax_evaluation_key'], identity_sha256=job['Ax_identity_sha256'],
        parameter_key=result['parameter_key'], parameters=job['class_shared_coupling_design']['parameters'],
        result=result_binding, scorer_status=result['status'], actual_native_measurement=True,
        surrogate_prediction=False, held_outcomes_used=False)
    if result['status'] in ('valid', 'measured_infeasible'):
        value = result.get('objective'); constraints = result.get('choice_guard_deltas')
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
                or not isinstance(constraints, dict) or set(constraints) != set(CONSTRAINTS)
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in constraints.values())
                or result.get('independent_observer_replay_passed') is not True
                or result.get('all_required_mean_groups_predicted') is not True
                or result.get('native_controls_eligible') is not True
                or result.get('parameters') != item['parameters']):
            raise ValueError('A finite J needs full independently replayed means and all five measured constraints')
        item.update(action='tell_measured', objective=float(value), constraints=constraints,
            objective_noise_variance=result.get('noise_variance'),
            constraint_noise_variances=result.get('constraint_noise_variances'),
            uncertainty_status=result.get('noise_variance_status'),
            scientific_feasibility=result.get('choice_feasible'), final_model_accepted=False)
    elif result['status'] in ('invalid', 'technical_failure', 'native_control_infeasible'):
        if result.get('objective') is not None:
            raise ValueError('Failed numerical/native evaluation cannot supply a valid objective')
        scientific = result['status'] == 'native_control_infeasible'
        item.update(action='mark_native_control_infeasible' if scientific else 'mark_evaluation_failure',
                    objective=None, constraints=None, scientific_infeasibility=scientific,
                    technical_retry_allowed=False if scientific else None,
                    failure_reason=result.get('reason', result.get('error')))
    else:
        raise ValueError('Scorer is not terminal')
    return item


def monitor(jobs, state, registration):
    jobs, state, registration = map(lambda p: Path(p).resolve(), (jobs, state, registration))
    manifest, reg = read(jobs), read(registration)
    if (reg.get('schema') != 'registered_goal33_class_shared_native_execution_v33'
            or reg.get('status') != 'ready_for_single_exact_submission'
            or reg['jobs_manifest'] != bind(jobs)
            or reg['native_design'] != manifest['native_measurement_design']):
        raise ValueError('Exact immutable Goal33 Ax dispatch registration required')
    design = bound(reg['native_design']); reference = bound(reg['reference_bank'])
    analysis = bound(reg['analysis_registration'])
    if (reference['status'] != 'verified' or design['reference_bank'] != reg['reference_bank']
            or design['bindings']['Ax_analysis_registration'] != reg['analysis_registration']
            or len(manifest['jobs']) != 6 or len({j['account'] for j in manifest['jobs']}) != 6):
        raise ValueError('Six separate accounts, existing center and registered Ax analysis required')
    work = state.parent
    if state != (ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id']/'deployment.json').resolve():
        raise ValueError('Native state escaped its declared work directory')
    initial = read(state)
    if (initial['run_id'] != manifest['run_id'] or str(state) != reg['state_path']
            or any(initial['jobs'][j['job']].get('ref') != j['kernel_slug']
                   or initial['jobs'][j['job']].get('version_number') != 1 for j in manifest['jobs'])):
        raise ValueError('Exact submitted ref/version required before monitoring')
    server = read(work/'server_submission_validation_01.json')
    if server['status'] != 'verified' or server['jobs_manifest'] != bind(jobs):
        raise ValueError('Official exact-version privacy/source/GPU verification required')
    caches = reg['reference_observer_caches']
    for task in ('3class', '4class'):
        cache = bound(caches[task])
        if cache['identity']['registration'] != analysis['prior_Ax_objective']:
            raise ValueError('Reuse only the matching Goal33 initial center observer cache')
    watchdogs = reg['child_idle_watchdogs_seconds']
    if (set(watchdogs) != {'status', 'backup', 'collection', 'scoring', 'quota'}
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                   or not 0 < v < 86400 for v in watchdogs.values())):
        raise ValueError('Every owned child requires a finite operational idle watchdog')
    def source_guard():
        for name, digest in reg['source_sha256'].items():
            if sha(ROOT/name) != digest:
                raise ValueError('Controller-bound source changed: '+name)
    source_guard()
    backup=backup_script(reg)
    api = Path(reg['API_interpreter']); numerical = ROOT.parent/'work/vision_runtime/Scripts/python.exe'
    if Path(sys.executable).resolve() != numerical.resolve() or not api.is_file():
        raise ValueError('Use the registered numerical controller and isolated API interpreter')
    record = work/'class_shared_coupling_native_controller.json'
    if record.exists(): raise FileExistsError('Reconcile the existing owned controller before another process')
    logs = work/'Ax_controller_logs'; logs.mkdir(exist_ok=False)
    lock = threading.RLock(); counter = 0; tick = time.monotonic(); cpu = time.process_time()
    value = dict(schema='finite_goal33_class_shared_native_controller_v33', status='running',
        phase='monitoring_exact_versions', pid=os.getpid(), command=sys.argv,
        jobs_manifest=bind(jobs), registration=bind(registration), children={},
        Ax_tell_performed=False, Ax_ask_performed=False, new_scientific_submissions=False,
        recurring_scheduler=False, max_local_fitters=2, held_human_outcomes_read=False,
        human_fit_accepted=False, goal_complete=False)
    def save(**fields):
        with lock:
            value.update(fields, updated_at=datetime.now(timezone.utc).isoformat(), wall_seconds=time.monotonic()-tick)
            write_json(record, value)
    def invoke(interpreter, script, arguments, label, operation):
        nonlocal counter
        source_guard()
        with lock:
            counter += 1; path = logs/f'{counter:04d}-{label}.log'
        with path.open('x', encoding='utf-8') as stream:
            child = subprocess.Popen([str(interpreter), '-u', str(ROOT/script), *map(str, arguments)],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1'))
            with lock:
                value['children'][label] = dict(pid=child.pid, script=script, log=str(path), status='running'); save()
            last_size = 0; progress = time.monotonic()
            while child.poll() is None:
                size = path.stat().st_size
                if size != last_size: last_size = size; progress = time.monotonic()
                if time.monotonic()-progress > watchdogs[operation]:
                    if os.name == 'nt':
                        subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'], capture_output=True, timeout=30)
                    else: child.terminate()
                    child.wait(timeout=30)
                    with lock:
                        value['children'][label].update(status='terminal_idle_watchdog', exit_code=child.returncode); save()
                    raise TimeoutError('Owned local child idle watchdog: '+label)
                time.sleep(2)
            with lock:
                value['children'][label].update(status='terminal', exit_code=child.returncode); save()
        return child.returncode
    def score_task(task, bank):
        directory = work/'Ax_ownTRAIN_objectives'/task; directory.mkdir(parents=True, exist_ok=False)
        measured = []
        for job in (j for j in manifest['jobs'] if j['tasks'] == [task]):
            destination = directory/job['job']
            code = invoke(numerical, 'tools/score_class_shared_coupling.py',
                ['--registration', reg['analysis_registration']['path'], '--bank', bank['path'],
                 '--reference-bank', reg['reference_bank']['path'], '--task', task,
                 '--parameter-key', job['class_shared_coupling_design']['parameter_key'], '--output', destination,
                 '--reference-cache', Path(caches[task]['path']).parent], 'score-'+job['job'], 'scoring')
            result_path = destination/'result.json'
            if not result_path.exists(): raise RuntimeError('The terminal scorer has no preserved receipt')
            result = read(result_path)
            measured.append(actual_measurement(job, result, bind(result_path), reg['analysis_registration'], bank, reg['reference_bank']))
            save(last_scored_job=job['job'], last_scorer_exit=code)
        return measured
    with state_lock(record):
        try:
            save()
            while True:
                invoke(api, 'tools/kaggle_parallel_vision.py', ['--jobs', jobs, '--state', state, '--action', 'status'], 'exact-status', 'status')
                invoke(api, backup, ['--jobs', jobs, '--state', state,
                    '--input-weights-root', reg['input_weight_backup_root']], 'all-published-backup', 'backup')
                deployment = read(state); statuses, backups = {}, {}
                for job in manifest['jobs']:
                    saved = deployment['jobs'][job['job']]
                    if saved.get('ref') != job['kernel_slug'] or saved.get('version_number') != 1:
                        raise ValueError('Exact submitted ref/version lost')
                    statuses[job['job']] = saved.get('status')
                    inventory = work/'artifact_inventory'/(job['job']+'.json')
                    backups[job['job']] = inventory.exists() and read(inventory).get('backup_complete') is True
                save(exact_statuses=statuses, full_artifact_backups=backups)
                if all(s in ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED', 'CANCELLED') for s in statuses.values()) and all(backups.values()): break
                time.sleep(30)
            terminal = work/'terminal_deployment_01.json'
            if terminal.exists(): raise FileExistsError('Preserve prior terminal audit')
            shutil.copyfile(state, terminal); save(terminal_state=bind(terminal), all_available_outputs_preserved=True)
            if any(s != 'COMPLETE' for s in statuses.values()):
                save(status='technical_failure_preserved', phase='cause_review_before_Ax_update'); return value
            verified = work/'verified_native_01'
            code = invoke(numerical, 'tools/collect_class_shared_coupling.py',
                ['--jobs', jobs, '--state', terminal, '--design', reg['native_design']['path'], '--output', verified],
                'independent-native-collection', 'collection')
            path = verified/'comparison.json'
            if code or not path.exists() or read(path)['status'] != 'verified':
                raise RuntimeError('Independent native proof failed; no Ax observation allowed')
            bank = bind(path); save(phase='scoring_actual_ownTRAIN_J', verified_bank=bank)
            with ThreadPoolExecutor(max_workers=2) as pool:
                grouped = list(pool.map(lambda task: score_task(task, bank), ('3class', '4class')))
            measurements = [row for rows in grouped for row in rows]
            handoff = dict(schema='goal33_class_shared_Ax_verified_native_tell_handoff_v33', status='ready_for_Ax_host_tell',
                analysis_registration=reg['analysis_registration'], Ax_requests=design['Ax_requests'],
                jobs_manifest=bind(jobs), native_bank=bank, reference_bank=reg['reference_bank'],
                measurements=measurements, Ax_tell_performed=False, Ax_ask_performed=False,
                new_scientific_submissions=0, held_outcomes_used=False, human_fit_accepted=False, goal_complete=False)
            handoff_path = work/'Ax_tell_ready_01.json'; write_json(handoff_path, handoff)
            costs = dict(schema='goal33_native_batch_append_only_costs_v1', prior_costs=reg['prior_costs'],
                all_prior_charges_retained=True, new_charge_is_this_block_only=True,
                native_bank=bank, scorer_receipts=[r['result'] for r in measurements],
                scorer_process_seconds=sum(read(r['result']['path'])['actual_process_seconds'] for r in measurements),
                collector_process_seconds=read(path)['actual_process_seconds'],
                controller_process_seconds=time.process_time()-cpu,
                native_runtime_recorded_in_terminal_deployment=bind(terminal))
            cost_path = work/'account_and_local_costs_after_Ax_batch_01.json'; write_json(cost_path, costs)
            save(status='Ax_native_results_ready_for_tell', phase='awaiting_host_Ax_update',
                Ax_handoff=bind(handoff_path), costs=bind(cost_path), actual_measurements=len(measurements))
            return value
        except Exception as exc:
            import traceback
            (work/'Ax_controller_failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
            save(status='needs_cause_review', error=type(exc).__name__+': '+str(exc)); raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('jobs', 'state', 'registration'): parser.add_argument('--'+field, type=Path, required=True)
    a = parser.parse_args(); result = monitor(a.jobs, a.state, a.registration)
    print(json.dumps(dict(status=result['status'])))
