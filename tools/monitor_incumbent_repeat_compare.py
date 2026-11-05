"""Preserve and independently collect one finite Goal34 missing-repeat confirmation.

No notebook submission, cancellation, Ax call or behavioral fitting occurs.
The controller stops after the exact native bank is verified, or records a
preserved technical failure for a separate cause review.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import write_json, state_lock
from behavioral.research.incumbent_repeat_compare_contract import SOURCE_CONTRACT, BANK_SCHEMA

TERMINAL = {'COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED', 'CANCELLED'}
SCHEMA = 'registered_goal34_incumbent_repeat_compare_native_execution_v34'
BOUND_SOURCES = tuple(dict.fromkeys((*SOURCE_CONTRACT,
    'tools/monitor_incumbent_repeat_compare.py', 'tools/kaggle_parallel_vision.py',
    'tools/backup_vision_outputs_zip_128m.py', 'tools/backup_zip_transport.py',
    'tools/backup_vision_outputs.py', 'tools/vision_artifacts.py',
    'tools/windows_artifact_inventory.py', 'tools/collect_kaggle_wang_results.py',
    'tools/run_goal33_ax_loop.py', 'tools/protected_kinetic_api.py',
    'tools/review_synaptic_precision_readback.py',
)))


def read(path):
    for attempt in range(20):
        try:
            return json.loads(Path(path).read_text(encoding='utf-8-sig'))
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.05)


def bind(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path), sha256=digest)


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('An immutable execution binding changed')
    return read(spec['path'])


def readiness(jobs, deployment, root):
    """A live empty listing is never evidence of complete preservation."""
    statuses, backups = {}, {}
    for job in jobs:
        saved = deployment['jobs'][job['job']]
        if (saved.get('ref') != job['kernel_slug']
                or type(saved.get('version_number')) is not int
                or saved['version_number'] != 1):
            raise ValueError('Exact submitted notebook/version changed')
        statuses[job['job']] = saved.get('status')
        path = Path(root)/'artifact_inventory'/(job['job']+'.json')
        try:
            inv = read(path)
        except (OSError, ValueError):
            inv = {}
        backups[job['job']] = bool(
            inv.get('schema') == 'vision_artifact_inventory_v1'
            and inv.get('ref') == job['kernel_slug']
            and inv.get('version_number') == 1
            and inv.get('session_status') == saved.get('status')
            and saved.get('status') in TERMINAL
            and inv.get('backup_complete') is True
            and inv.get('listing_stale') is not True
            and inv.get('files')
            and inv.get('input_weights', {}).get('backup_complete') is True)
    return statuses, backups


def policy(jobs, state, registration):
    manifest, reg = read(jobs), read(registration)
    if (reg.get('schema') != SCHEMA or reg.get('status') != 'ready_for_single_exact_submission'
            or reg.get('jobs_manifest') != bind(jobs)
            or reg.get('native_design') != manifest.get('native_measurement_design')
            or Path(reg['state_path']).resolve() != state):
        raise ValueError('Exact prospectively registered Goal34 execution required')
    bound(reg['native_design'])
    if (len(manifest['jobs']) != 2 or len({j['account'] for j in manifest['jobs']}) != 2
            or any(j.get('incumbent_repeat_compare_v34') is not True
                   or j.get('snn_training') is not False
                   or j.get('human_data_uploaded') is not False
                   or j.get('required_GPU_workers') != 2
                   or j.get('expected_version_number') != 1 for j in manifest['jobs'])):
        raise ValueError('Two unique private exact-v1 frozen K4 repeat jobs required')
    actual={(j.get('incumbent_repeat_compare_design',{}).get('static_design',{}).get('repeat'),j['account'],j.get('profile')) for j in manifest['jobs']}
    if (actual!={(1,'yasharrshahir','personal'),(2,'yshahir','yshahir')}
            or any(type(j.get('incumbent_repeat_compare_design',{}).get('static_design',{}).get('repeat')) is not int
                   or j['tasks']!=['4class'] or j.get('connector_weights_changed') is not False
                   or j.get('coupling_fitting') is not False or j.get('recurrent_fitting') is not False
                   or j.get('incumbent_repeat_v34') is not False
                   or j['native_plan'].get('frozen_precision_conditions')!=[1.,1.5]
                   or len(j['native_plan']['candidates'])!=2 or len(j['native_plan']['batches'])!=80
                   or j['native_plan']['coverage']['native_data_paths']!=1440 for j in manifest['jobs'])):
        raise ValueError('Only the original missing K4 repetitions1/2, total2880 native paths, are permitted')
    expected = ROOT.parent/'work/kaggle_parallel_vision'/manifest['run_id']/'deployment.json'
    if state != expected.resolve() or read(state)['run_id'] != manifest['run_id']:
        raise ValueError('Deployment escaped its immutable run')
    if not set(BOUND_SOURCES).issubset(reg.get('source_sha256', {})):
        raise ValueError('Every collector/scientific/transport dependency must be source-bound')
    watch = reg['child_idle_watchdogs_seconds']
    if (set(watch) != {'status', 'backup', 'collection'}
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) or not 0 < v < 86400 for v in watch.values())):
        raise ValueError('Each owned local child needs a finite operational idle watchdog')
    maximum = reg.get('controller_watchdog_seconds')
    if (isinstance(maximum, bool) or not isinstance(maximum, (int, float))
            or not math.isfinite(maximum) or not 600 <= maximum <= 172800):
        raise ValueError('Register a finite local controller watchdog; it never stops a remote notebook')
    api = Path(reg['API_interpreter']).resolve()
    science = (ROOT.parent/'work/vision_runtime/Scripts/python.exe').resolve()
    if Path(sys.executable).resolve() != science or not api.is_file():
        raise ValueError('Use the isolated API and registered numerical interpreters')
    server = read(state.parent/'server_submission_validation_01.json')
    actual = {r['ref']: r for r in server.get('jobs', [])}
    if (server.get('status') != 'verified' or server.get('jobs_manifest') != bind(jobs)
            or set(actual) != {j['kernel_slug'] for j in manifest['jobs']}):
        raise ValueError('Official complete exact-version submission proof required')
    saved = read(state)['jobs']
    for job in manifest['jobs']:
        proof = actual[job['kernel_slug']]
        if (proof.get('version') != 1 or proof.get('is_private') is not True
                or proof.get('enable_gpu') is not True
                or proof.get('machine_shape') != 'NvidiaTeslaT4'
                or proof.get('source_fingerprint') != saved[job['job']].get('source_fingerprint')):
            raise ValueError('Official privacy/GPU/source fingerprint differs')
    for spec in reg['prior_costs']:
        bound(spec)
    return manifest, reg, api, science


def monitor(jobs, state, registration):
    jobs, state, registration = (Path(p).resolve() for p in (jobs, state, registration))
    manifest, reg, api, science = policy(jobs, state, registration)
    work = state.parent
    record = work/'incumbent_repeat_compare_native_controller.json'
    if record.exists():
        raise FileExistsError('Inspect the existing owned controller; never duplicate or restart it')
    logs = work/'repeat_controller_logs'
    logs.mkdir(exist_ok=False)
    tick, cpu = time.monotonic(), time.process_time()
    value = dict(schema='finite_goal34_incumbent_repeat_compare_native_controller_v34',
        status='running', phase='monitoring_exact_versions', pid=os.getpid(), command=sys.argv,
        jobs_manifest=bind(jobs), registration=bind(registration), children=[],
        new_scientific_submissions=False, notebook_cancellation=False,
        Ax_tell_performed=False, Ax_ask_performed=False, human_fitting_performed=False,
        recurring_scheduler=False, held_human_outcomes_read=False,
        human_fit_accepted=False, Wang_added_value_established=False, goal_complete=False)

    def guard():
        if bind(jobs) != reg['jobs_manifest']:
            raise ValueError('Immutable jobs manifest changed')
        bound(reg['native_design'])
        for name, digest in reg['source_sha256'].items():
            if bind(ROOT/name)['sha256'] != digest:
                raise ValueError('Controller-bound source changed: '+name)

    def save(**fields):
        value.update(fields, updated_at=datetime.now(timezone.utc).isoformat(),
            wall_seconds=time.monotonic()-tick)
        write_json(record, value)

    def invoke(interpreter, script, args, label, operation):
        guard()
        path = logs/f'{len(value["children"])+1:04d}-{label}.log'
        with path.open('x', encoding='utf-8') as stream:
            child = subprocess.Popen([str(interpreter), '-X', 'utf8', '-u', str(ROOT/script), *map(str, args)],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                         MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1'))
            entry = dict(pid=child.pid, script=script, log=str(path), status='running')
            value['children'].append(entry)
            save()
            size, last = 0, time.monotonic()
            while child.poll() is None:
                current = path.stat().st_size
                if current != size:
                    size, last = current, time.monotonic()
                if time.monotonic()-last > reg['child_idle_watchdogs_seconds'][operation]:
                    if os.name == 'nt':
                        subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'],
                            capture_output=True, timeout=30)
                    else:
                        child.terminate()
                    child.wait(timeout=30)
                    entry.update(status='terminal_idle_watchdog', exit_code=child.returncode,
                        log_binding=bind(path))
                    save()
                    raise TimeoutError('Owned local child idle watchdog: '+label)
                time.sleep(2)
            entry.update(status='terminal', exit_code=child.returncode, log_binding=bind(path))
            save()
        return child.returncode

    with state_lock(record):
        guard()
        try:
            save()
            while time.monotonic()-tick < reg['controller_watchdog_seconds']:
                code = invoke(api, 'tools/kaggle_parallel_vision.py',
                    ['--jobs', jobs, '--state', state, '--action', 'status'], 'exact-status', 'status')
                if code:
                    save(phase='status_observation_retry_pending')
                    time.sleep(30)
                    continue
                invoke(api, 'tools/backup_vision_outputs_zip_128m.py',
                    ['--jobs', jobs, '--state', state, '--input-weights-root', reg['input_weight_backup_root']],
                    'preserve-all-published', 'backup')
                deployment = read(state)
                if deployment['run_id'] != manifest['run_id']:
                    raise ValueError('Mutable deployment identity changed')
                statuses, backups = readiness(manifest['jobs'], deployment, work)
                save(phase='preserving' if all(s in TERMINAL for s in statuses.values()) else 'native_running',
                    exact_statuses=statuses, full_artifact_backups=backups)
                if all(s in TERMINAL for s in statuses.values()) and all(backups.values()):
                    break
                time.sleep(30)
            else:
                raise TimeoutError('Local controller watchdog; remote notebooks remain untouched')
            terminal = work/'terminal_deployment_01.json'
            if terminal.exists():
                raise FileExistsError('Preserve the previous terminal freeze')
            shutil.copyfile(state, terminal)
            save(terminal_state=bind(terminal), all_available_outputs_preserved=True)
            if any(s != 'COMPLETE' for s in statuses.values()):
                save(status='technical_failure_preserved', phase='cause_review_before_new_attempt')
                return value
            output = work/'verified_native_01'
            code = invoke(science, 'tools/collect_incumbent_repeat_compare.py',
                ['--jobs', jobs, '--state', terminal, '--design', reg['native_design']['path'], '--output', output],
                'independent-native-collection', 'collection')
            path = output/'comparison.json'
            bank = read(path) if path.exists() else {}
            expected = sum(j['native_plan']['coverage']['native_data_paths'] for j in manifest['jobs'])
            if (code or bank.get('status') != 'verified' or bank.get('schema') != BANK_SCHEMA
                    or bank.get('native_data_paths') != expected or len(bank.get('jobs', [])) != 2):
                raise RuntimeError('Independent complete native proof failed; no human score is valid')
            from tools.windows_artifact_inventory import WindowsArtifactInventory
            worker_reports = []
            for job in manifest['jobs']:
                inventory = WindowsArtifactInventory(work/'artifact_inventory'/(job['job']+'.json'),
                    job, deployment['jobs'][job['job']], work)
                worker_report = inventory.get('human_outputs/report.json')
                worker_reports.append(dict(job=job['job'], account=job['account'], ref=job['kernel_slug'],
                    version_number=1, raw_worker_report=bind(worker_report),
                    wall_seconds=read(worker_report)['wall_seconds']))
            costs = dict(schema='goal34_native_incumbent_repeat_compare_append_only_costs_v1', status='native_bank_verified',
                jobs_manifest=bind(jobs), terminal_state=bind(terminal), verified_bank=bind(path),
                prior_costs=reg['prior_costs'], all_prior_charges_retained=True,
                new_charge_is_this_block_only=True,
                collector_process_seconds=bank['actual_process_seconds'],
                collector_wall_seconds=bank['wall_seconds'],
                controller_process_seconds=time.process_time()-cpu,
                controller_wall_seconds=time.monotonic()-tick, worker_reports=worker_reports,
                GPU_quota_charge_not_inferred_from_worker_walltime=True,
                artifact_inventories=[bind(work/'artifact_inventory'/(j['job']+'.json')) for j in manifest['jobs']],
                no_behavioral_fitting=True)
            cost_path = work/'account_and_local_costs_after_native_01.json'
            if cost_path.exists():
                raise FileExistsError('Do not overwrite an existing charge receipt')
            write_json(cost_path, costs)
            save(status='native_bank_verified', phase='awaiting_registered_repeat_confirmation_review',
                verified_bank=bind(path), costs=bind(cost_path), native_data_paths=expected)
            return value
        except Exception as exc:
            failure = work/'incumbent_repeat_compare_controller_failure.txt'
            with failure.open('x', encoding='utf-8') as stream:
                stream.write(traceback.format_exc())
            save(status='needs_cause_review', phase='controller_stopped',
                error=type(exc).__name__+': '+str(exc), failure=bind(failure),
                controller_process_seconds=time.process_time()-cpu)
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('jobs', 'state', 'registration'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    result = monitor(args.jobs, args.state, args.registration)
    print(json.dumps(dict(status=result['status'])), flush=True)
    raise SystemExit(0 if result['status'] == 'native_bank_verified' else 2)
