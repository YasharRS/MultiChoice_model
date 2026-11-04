"""Finite real-score -> Ax tell/ask -> registered native dispatch host loop.

The separate native controller owns exact-version monitoring, complete backup,
independent collection and numerical scoring. This host never invents a score,
fits human outcomes itself, or retries an ambiguous remote submission. Its
operational point limit closes one registered search block, not the Goal.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import state_lock, write_json

TASKS = ('3class', '4class')
CONSTRAINTS = ('choice_jsd', 'accuracy_mae', 'max_response_bias', 'tie_fraction', 'timeout_fraction')
SCRIPTS = dict(engine='tools/goal33_ax_optimizer.py', builder='tools/build_goal33_ax_native_jobs.py',
    native='tools/monitor_goal33_ax_native.py', official='tools/kaggle_parallel_vision.py',
    api='tools/goal32_native_api.py', host='tools/run_goal33_ax_loop.py')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('An immutable host-loop input changed')
    return read(spec['path'])


def python_processes():
    """Read actual Windows commands/creation times, without a psutil dependency."""
    if os.name != 'nt':
        raise OSError('This registered host uses Windows process identity checks')
    code = ("@(Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%'\" | "
            "Select-Object ProcessId,ParentProcessId,CommandLine,CreationDate) | ConvertTo-Json -Compress")
    result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', code],
        capture_output=True, text=True, timeout=30, check=True)
    value = json.loads(result.stdout) if result.stdout.strip() else []
    return value if isinstance(value, list) else [value]


def command_arguments(command):
    """Use Windows' argument rules for quoted paths, rather than substring tests."""
    if not command:
        return []
    if os.name != 'nt':
        raise OSError('Registered process arguments require the Windows parser')
    import ctypes
    count = ctypes.c_int()
    parse = ctypes.windll.shell32.CommandLineToArgvW
    parse.argtypes = (ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int))
    parse.restype = ctypes.POINTER(ctypes.c_wchar_p)
    arguments = parse(command, ctypes.byref(count))
    if not arguments:
        raise ctypes.WinError()
    try:
        return [arguments[index] for index in range(count.value)]
    finally:
        release = ctypes.windll.kernel32.LocalFree
        release.argtypes = (ctypes.c_void_p,)
        release.restype = ctypes.c_void_p
        release(ctypes.cast(arguments, ctypes.c_void_p))


def manifest_argument(arguments):
    found = []
    for index, argument in enumerate(arguments):
        if argument == '--jobs' and index+1 < len(arguments):
            found.append(arguments[index+1])
        elif argument.startswith('--jobs='):
            found.append(argument.split('=', 1)[1])
    if len(found) != 1:
        return None
    path = Path(found[0])
    return (path if path.is_absolute() else ROOT/path).resolve()


def matching_processes(rows, script, jobs):
    script_name = Path(script).name.lower()
    requested = Path(jobs)
    requested = (requested if requested.is_absolute() else ROOT/requested).resolve()
    matches = []
    for row in rows:
        arguments = command_arguments(row.get('CommandLine'))
        invoked_script = next((Path(argument).name.lower() for argument in arguments[1:]
                               if argument.lower().endswith('.py')), None)
        if (invoked_script == script_name
                and manifest_argument(arguments) == requested):
            matches.append(row)
    return matches


def native_process_guard(rows, jobs, record):
    """The recorded PID must be the sole actual controller for this manifest."""
    matches = matching_processes(rows, SCRIPTS['native'], jobs)
    # Windows venv python.exe can remain as an ancestor launcher with the same
    # command. It is one owned process tree, not two independent controllers.
    parents = {int(row['ProcessId']):int(row.get('ParentProcessId') or 0) for row in rows}
    ancestors = set()
    for row in matches:
        seen, parent = set(), parents.get(int(row['ProcessId']), 0)
        while parent and parent not in seen:
            seen.add(parent); ancestors.add(parent); parent = parents.get(parent, 0)
    effective = [row for row in matches if int(row['ProcessId']) not in ancestors]
    if len(effective) > 1:
        raise RuntimeError('Multiple native controllers for one exact dispatch; do not duplicate work')
    if effective and int(effective[0]['ProcessId']) != record.get('pid'):
        if (record.get('status') == 'Ax_native_results_ready_for_tell'
                and {int(row['ProcessId']) for row in effective} <= set(record.get('known_launcher_pids', []))):
            return True  # Actual child exited; wait for its already-known wrapper to exit.
        raise RuntimeError('Native controller PID/command mismatch; reconcile actual processes')
    if record.get('process_creation_time') and effective:
        if record['process_creation_time'] != effective[0].get('CreationDate'):
            raise RuntimeError('The native controller PID was reused')
    return bool(effective)


def identity(state):
    item = state['identity']
    if item['task'] not in TASKS or item.get('context') != 'source_0':
        raise ValueError('Only the prospectively registered task/source_0 history may continue')
    encoded = json.dumps(item, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if hashlib.sha256(encoded).hexdigest() != state['identity_sha256']:
        raise ValueError('Ax identity fingerprint differs')
    return state['identity_sha256']


def feasible_best(state):
    """Only actual feasible native scores count as an incumbent."""
    values = []
    for row in state['records']:
        if row['status'] != 'valid':
            continue
        value = row.get('objective')
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('A valid Ax record has no finite actual objective')
        result = bound(row['measurement'])
        if (result.get('actual_native_objective') is not True
                or result.get('score_is_surrogate_prediction') is not False
                or result.get('held_human_outcomes_read') is not False
                or result.get('objective') != value or result.get('status') != 'valid'):
            raise ValueError('Surrogate or foreign result cannot define the native incumbent')
        values.append(float(value))
    if not values:
        raise ValueError('A genuine feasible measured center/incumbent is required')
    return min(values)


def validate_handoff(handoff, reg, requests):
    if (handoff.get('schema') != 'goal33_Ax_verified_native_tell_handoff_v1'
            or handoff.get('status') != 'ready_for_Ax_host_tell'
            or handoff.get('analysis_registration') != reg['analysis_registration']
            or handoff.get('Ax_requests') != reg['Ax_requests']
            or handoff.get('jobs_manifest') != reg['jobs_manifest']
            or handoff.get('reference_bank') != reg['reference_bank']
            or handoff.get('held_outcomes_used') is not False
            or handoff.get('Ax_tell_performed') is not False
            or handoff.get('Ax_ask_performed') is not False):
        raise ValueError('Only the exact terminal verified actual-native handoff may update Ax')
    if bound(handoff['native_bank'])['status'] != 'verified':
        raise ValueError('Independent full native proof must precede Ax tell')
    expected = {(task, c['trial_index']): c for task, item in requests['tasks'].items()
                for c in item['candidates']}
    found = {}
    for row in handoff['measurements']:
        key = (row['task'], row['trial_index'])
        if key in found or key not in expected:
            raise ValueError('Duplicate or foreign native trial result')
        candidate = expected[key]
        if (row['evaluation_key'] != candidate['evaluation_key']
                or row['parameter_key'] != candidate['parameter_key']
                or row['unit_point'] != candidate['unit_point']
                or row['identity_sha256'] != requests['tasks'][row['task']]['identity_sha256']
                or row['actual_native_measurement'] is not True
                or row['surrogate_prediction'] is not False
                or row['held_outcomes_used'] is not False):
            raise ValueError('Native result does not match its prospectively pending Ax trial')
        result = bound(row['result'])
        if result['native_bank'] != handoff['native_bank'] or result['registration'] != reg['analysis_registration']:
            raise ValueError('Native scorer provenance differs from this handoff')
        found[key] = row
    if set(found) != set(expected) or len(found) != 6:
        raise ValueError('Every requested native trial must have a preserved terminal result')
    return [found[k] for k in sorted(found)]


def update_round(policy, task, rows, best, identity_sha, required_points=24):
    """Unscored failures are never counted as valid low-improvement rounds."""
    prior = policy[task]
    if prior['identity_sha256'] != identity_sha:
        raise ValueError('Do not combine objectives/supports/head identities or fidelities')
    comparable = len(rows) == required_points and all(r['action'] == 'tell_measured'
        and isinstance(r.get('objective'), (int, float)) and not isinstance(r['objective'], bool)
        and math.isfinite(r['objective']) and isinstance(r.get('constraints'), dict)
        and set(r['constraints']) == set(CONSTRAINTS)
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                for v in r['constraints'].values()) for r in rows)
    improvement = max(0., (prior['best_objective'] - best)/max(abs(prior['best_objective']), 1e-15))
    low = prior['consecutive_low_improvement_valid_rounds'] + 1 if comparable and improvement < .05 else 0
    return dict(identity_sha256=identity_sha, best_objective=best,
        consecutive_low_improvement_valid_rounds=low, comparable_valid_round=comparable,
        relative_improvement=improvement, scientific_review_required=low >= 2)


def register(first_registration, states, output, record, max_points=24, poll_seconds=30., prior_round_policy=None):
    output, record = Path(output).resolve(), Path(record).resolve()
    if output.exists() or record.exists():
        raise FileExistsError('Preserve existing host registration/controller attempts')
    native = read(first_registration)
    if (native['schema'] != 'registered_goal33_Ax_native_execution_v1'
            or native['status'] != 'ready_for_single_exact_submission'):
        raise ValueError('A real first immutable native dispatch registration is required')
    design = bound(native['native_design']); requests = bound(native['Ax_requests'])
    if max_points != 24 or not 1 <= poll_seconds <= 60:
        raise ValueError('Use the registered finite 24-point/task block and bounded observation interval')
    state_paths, identities, baseline = {}, {}, {}
    for task in TASKS:
        path = Path(states[task]).resolve(); current = read(path)
        ident = identity(current)
        if current['identity']['task'] != task or ident != requests['tasks'][task]['identity_sha256']:
            raise ValueError('Initial pending Ax states differ from native dispatch')
        pending = {r['trial_index'] for r in current['records'] if r['status'] == 'pending'}
        if pending != {r['trial_index'] for r in requests['tasks'][task]['candidates']}:
            raise ValueError('Resolve unknown pending Ax trials before starting the finite host loop')
        state_paths[task] = str(path); identities[task] = ident; baseline[task] = feasible_best(current)
    closure = {name: sha(ROOT/name) for name in SCRIPTS.values()}
    closure['behavioral/research/goal33_ax_search.py'] = sha(ROOT/'behavioral/research/goal33_ax_search.py')
    previous = None
    if prior_round_policy is not None:
        previous = bind(prior_round_policy); prior = bound(previous)
        if (prior.get('schema') != 'goal33_completed_registered_search_round_policy_v1'
                or any(prior['policy'][task]['identity_sha256'] != identities[task]
                       or prior['policy'][task]['best_objective'] != baseline[task] for task in TASKS)):
            raise ValueError('A previous round must use exactly the same identity and current actual incumbent')
    value = dict(schema='registered_goal33_finite_Ax_host_loop_v1', status='ready_for_single_host_process',
        first_native_registration=bind(first_registration), analysis_registration=native['analysis_registration'],
        Ax_states=state_paths, identity_sha256=identities, initial_best_actual_objectives=baseline,
        initial_jobs=design['bindings']['initial_stage'], initial_bank=native['reference_bank'],
        reference_observer_caches=native['reference_observer_caches'], controller_record=str(record),
        initial_actual_trial_count={task:len(read(state_paths[task])['records'])-3 for task in TASKS},
        max_registered_new_points_per_task=max_points, candidates_per_task_per_dispatch=3,
        wave_is_not_a_scientific_round=True, prior_completed_round_policy=previous,
        two_comparable_valid_rounds_below_relative_improvement=.05,
        minimum_progress_observation_seconds=poll_seconds, startup_watchdog_seconds=300.,
        native_progress_watchdog_seconds=7200.,
        command_watchdogs_seconds=dict(engine=1800., builder=1800., api=600., official=1800.),
        interpreters=dict(numerical=str((ROOT.parent/'work/vision_runtime/Scripts/python.exe').resolve()),
            Ax=str((ROOT.parent/'work/goal33_ax_runtime/Scripts/python.exe').resolve()), API=native['API_interpreter']),
        dependency_commands=SCRIPTS, source_sha256=closure, remote_submission_policy='exact_once_then_official_verification_or_reconciliation',
        technical_retry='cause_review_required_no_unchanged_or_ambiguous_retry',
        recurring_scheduler=False, old_recurring_monitor='paused', max_local_fitters=2,
        held_outcomes_used=False, human_fit_accepted=False, goal_complete=False)
    write_json(output, value)
    return value


class HostLoop:
    def __init__(self, registration):
        self.registration = Path(registration).resolve(); self.reg = read(registration)
        if self.reg['schema'] != 'registered_goal33_finite_Ax_host_loop_v1':
            raise ValueError('A prospective finite host-loop registration is required')
        self.record = Path(self.reg['controller_record']); self.folder = self.record.parent
        self.tick = time.monotonic(); self.cpu = time.process_time(); self.children = []
        self.value = dict(schema='finite_goal33_Ax_host_controller_v1', status='running', phase='attaching_first_dispatch',
            registration=bind(registration), pid=os.getpid(), command=sys.argv, waves=[], operations={},
            actual_native_tells=0, pending_Ax_asks=0, new_scientific_jobs=0, native_process_identities={},
            charged_operations=[], last_costed_host_process_seconds=0.,
            held_outcomes_used=False, human_fit_accepted=False, goal_complete=False)

    def guard(self):
        for name, digest in self.reg['source_sha256'].items():
            if sha(ROOT/name) != digest:
                raise ValueError('Bound host dependency changed: '+name)
        bound(self.reg['analysis_registration'])

    def save(self, **fields):
        self.value.update(fields, updated_at=datetime.now(timezone.utc).isoformat(),
            wall_seconds=time.monotonic()-self.tick, actual_process_seconds=time.process_time()-self.cpu)
        write_json(self.record, self.value)

    def invoke(self, name, arguments, operation):
        """Durable intent first: interruption never causes a blind duplicate call."""
        self.guard()
        if operation in self.value['operations']:
            raise RuntimeError('An operation already has an intent; reconcile it rather than retrying')
        interpreter = self.reg['interpreters']['Ax' if name == 'engine' else 'API' if name in ('api', 'official') else 'numerical']
        command = [interpreter, '-u', str(ROOT/self.reg['dependency_commands'][name]), *map(str, arguments)]
        log = self.folder/'logs'/(operation+'.log'); log.parent.mkdir(parents=True, exist_ok=True)
        item = dict(status='intent_written_not_retriable', command=command, log=str(log))
        self.value['operations'][operation] = item; self.save(phase=operation)
        started = time.monotonic()
        with log.open('x', encoding='utf-8') as stream:
            child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1'))
            item.update(status='running', pid=child.pid); self.save()
            while child.poll() is None:
                if time.monotonic()-started > self.reg['command_watchdogs_seconds'][name]:
                    # Only this explicitly owned local command tree is terminated.
                    subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'], capture_output=True, timeout=30)
                    child.wait(timeout=30); item.update(status='watchdog_needs_review', exit_code=child.returncode); self.save()
                    raise TimeoutError('Owned host command watchdog; preserve intent and reconcile: '+operation)
                self.save(); time.sleep(min(5., self.reg['minimum_progress_observation_seconds']))
            item.update(status='terminal', exit_code=child.returncode, wall_seconds=time.monotonic()-started)
            # CLI warnings can precede its final structured actual CPU receipt.
            for line in reversed(log.read_text(encoding='utf-8', errors='replace').splitlines()):
                try: receipt = json.loads(line)
                except (ValueError, TypeError): continue
                if isinstance(receipt, dict):
                    item['terminal_command_receipt'] = receipt
                    break
            self.save()
        if child.returncode:
            raise RuntimeError('Host command failed; no automatic repeat/ambiguous submission: '+operation)

    def append_costs(self, prior, destination):
        """Charge each host operation once and retain unknown CPU as unknown."""
        if bound(prior).get('all_prior_charges_retained') is not True:
            raise ValueError('The host cannot detach the accumulated actual cost ledger')
        destination = Path(destination)
        if destination.exists():
            raise FileExistsError('Never replace a prior host cost receipt')
        charged = set(self.value['charged_operations'])
        operations = {}
        for name, item in self.value['operations'].items():
            if name in charged: continue
            receipt = item.get('terminal_command_receipt', {})
            cpu = receipt.get('actual_process_seconds')
            known = isinstance(cpu, (int, float)) and not isinstance(cpu, bool) and math.isfinite(cpu) and cpu >= 0
            operations[name] = dict(command=item['command'], status=item['status'],
                log=bind(item['log']) if Path(item['log']).is_file() else dict(path=item['log'], status='not_created'),
                actual_process_seconds=float(cpu) if known else None,
                CPU_charge_status='reported_actual_process_seconds' if known else 'not_reported_not_assumed_zero',
                wall_seconds=item.get('wall_seconds'), exit_code=item.get('exit_code'))
        current = time.process_time()-self.cpu
        value = dict(schema='goal33_finite_Ax_host_append_only_costs_v1', prior_costs=prior,
            all_prior_charges_retained=True, new_charge_is_this_receipt_only=True,
            actual_host_process_seconds=max(0., current-self.value['last_costed_host_process_seconds']),
            operations=operations, registered_host=bind(self.registration),
            scientific_fit_success_implied=False, goal_complete=False)
        write_json(destination, value)
        self.value['charged_operations'].extend(operations)
        self.value['last_costed_host_process_seconds'] = current
        self.save(latest_costs=bind(destination))
        return bind(destination)

    def wait_native(self, registration):
        reg = bound(registration); jobs = reg['jobs_manifest']['path']; work = Path(reg['state_path']).parent
        record = work/'goal33_ax_native_controller.json'; startup = time.monotonic()
        while True:
            self.guard()
            if not record.exists():
                if time.monotonic()-startup > self.reg['startup_watchdog_seconds']:
                    raise RuntimeError('First/next native controller did not start; do not create a duplicate')
                self.save(phase='waiting_registered_native_start', native_registration=registration)
            else:
                native = read(record)
                if native.get('registration') != registration or native.get('jobs_manifest') != reg['jobs_manifest']:
                    raise ValueError('Native controller registration/manifest mismatch')
                processes = python_processes()
                known = self.value['native_process_identities'].get(registration['sha256'])
                observed = dict(native)
                if known:
                    observed['process_creation_time'] = known['creation_time']
                    observed['known_launcher_pids'] = known['launcher_pids']
                live = native_process_guard(processes, jobs, observed)
                if live and not known:
                    actual = next(row for row in processes if int(row['ProcessId']) == native['pid'])
                    self.value['native_process_identities'][registration['sha256']] = dict(
                        pid=native['pid'], creation_time=actual.get('CreationDate'), command=actual.get('CommandLine'),
                        launcher_pids=[int(row['ProcessId']) for row in matching_processes(processes, SCRIPTS['native'], jobs)
                                       if int(row['ProcessId']) != native['pid']])
                self.save(phase='waiting_actual_native_measurements', native_registration=registration,
                    native_controller_status=native['status'], native_controller_live=live)
                if native['status'] == 'Ax_native_results_ready_for_tell':
                    if not live:
                        return reg, native
                elif native['status'] != 'running':
                    raise RuntimeError('Native controller requires cause/scientific review: '+native['status'])
                elif not live:
                    raise RuntimeError('Native controller disappeared without a terminal handoff; reconcile before restart')
                if live:
                    touched = record.stat().st_mtime
                    for child in native.get('children', {}).values():
                        log = Path(child.get('log', ''))
                        if log.is_file(): touched = max(touched, log.stat().st_mtime)
                    if time.time()-touched > self.reg['native_progress_watchdog_seconds']:
                        raise RuntimeError('No measurable local native progress; existing jobs/controller left intact for review')
            time.sleep(self.reg['minimum_progress_observation_seconds'])

    def launch_native(self, registration, operation):
        reg = bound(registration); jobs = reg['jobs_manifest']['path']; work = Path(reg['state_path']).parent
        if matching_processes(python_processes(), SCRIPTS['native'], jobs) or (work/'goal33_ax_native_controller.json').exists():
            raise RuntimeError('An active or recorded native controller already owns this exact batch')
        log = self.folder/'logs'/(operation+'.log')
        if operation in self.value['operations']:
            raise RuntimeError('A native launch intent already exists; reconcile before relaunch')
        command = [self.reg['interpreters']['numerical'], '-u', str(ROOT/SCRIPTS['native']),
            '--jobs', jobs, '--state', reg['state_path'], '--registration', registration['path']]
        item = dict(status='launch_intent_written', command=command, log=str(log))
        self.value['operations'][operation] = item; self.save(phase=operation)
        with log.open('x', encoding='utf-8') as stream:
            child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        self.children.append(child); item.update(status='launched', pid=child.pid); self.save()

    def run(self):
        if self.record.exists():
            raise FileExistsError('Preserve/reconcile an existing host controller; no duplicate fitting loop')
        self.folder.mkdir(parents=True, exist_ok=True)
        policy = (bound(self.reg['prior_completed_round_policy'])['policy'] if self.reg['prior_completed_round_policy'] else
            {task:dict(identity_sha256=self.reg['identity_sha256'][task],
            best_objective=self.reg['initial_best_actual_objectives'][task], consecutive_low_improvement_valid_rounds=0) for task in TASKS})
        round_rows = {task:[] for task in TASKS}
        registration = self.reg['first_native_registration']
        with state_lock(self.record):
            try:
                self.guard(); self.save(policy=policy, latest_costs=bound(registration)['prior_costs'])
                # Eight waves are one registered 24-new-point/task scientific round.
                for index in range(1, self.reg['max_registered_new_points_per_task']//3+1):
                    native_reg, terminal = self.wait_native(registration)
                    handoff = bound(terminal['Ax_handoff']); requests = bound(native_reg['Ax_requests'])
                    rows = validate_handoff(handoff, native_reg, requests)
                    before = {task:read(self.reg['Ax_states'][task]) for task in TASKS}
                    for task in TASKS:
                        if identity(before[task]) != self.reg['identity_sha256'][task]:
                            raise ValueError('Ax history identity changed before tell')
                        expected = {c['trial_index'] for c in requests['tasks'][task]['candidates']}
                        if {r['trial_index'] for r in before[task]['records'] if r['status'] == 'pending'} != expected:
                            raise ValueError('Unknown/already-told pending Ax trials; preserve and reconcile')
                        paths = [r['result']['path'] for r in rows if r['task'] == task]
                        self.invoke('engine', ['tell', '--state', self.reg['Ax_states'][task], '--scores', *paths], f'b{index:02d}-tell-{task}')
                    self.value['actual_native_tells'] += len(rows)
                    after = {task:read(self.reg['Ax_states'][task]) for task in TASKS}
                    for task in TASKS:
                        if any(r['status'] == 'pending' for r in after[task]['records']):
                            raise ValueError('Ax tell left an unresolved native trial')
                        round_rows[task].extend(r for r in rows if r['task'] == task)
                        feasible_best(after[task])
                    costs = terminal['costs']
                    if bound(costs).get('all_prior_charges_retained') is not True:
                        raise ValueError('The actual native/CPU cost chain must remain append-only')
                    costs = self.append_costs(costs, self.folder/f'feedback_{index:02d}'/'host_costs_after_actual_tell.json')
                    import numpy as np
                    ranks = {task:int(np.linalg.matrix_rank(np.asarray([r['unit_point'] for r in after[task]['records']
                        if r['status'] in ('valid', 'measured_infeasible')])-.5)) for task in TASKS}
                    self.value['waves'].append(dict(index=index, native_registration=registration,
                        handoff=terminal['Ax_handoff'], costs=costs, completed_design_rank=ranks,
                        best_actual_objectives={task:feasible_best(after[task]) for task in TASKS},
                        Ax_states={task:bind(self.reg['Ax_states'][task]) for task in TASKS}))
                    self.save(policy=policy)
                    new_counts = {task:len(after[task]['records'])-self.reg['initial_actual_trial_count'][task] for task in TASKS}
                    if any(count > self.reg['max_registered_new_points_per_task'] for count in new_counts.values()):
                        raise ValueError('Registered new-point budget was exceeded')
                    if all(count == self.reg['max_registered_new_points_per_task'] for count in new_counts.values()):
                        policy = {task:update_round(policy, task, round_rows[task], feasible_best(after[task]), identity(after[task]),
                            self.reg['max_registered_new_points_per_task']) for task in TASKS}
                        summary = self.folder/'completed_round_policy.json'
                        write_json(summary, dict(schema='goal33_completed_registered_search_round_policy_v1', policy=policy,
                            registration=bind(self.registration), all_native_results_preserved=True,
                            final_Ax_states={task:bind(self.reg['Ax_states'][task]) for task in TASKS}, goal_complete=False))
                        status = ('scientific_review_two_low_gain_valid_rounds' if any(p['scientific_review_required'] for p in policy.values())
                            else 'registered_point_block_complete_review_required')
                        self.save(status=status, phase='preserved_not_Goal_complete', policy=policy, completed_round_policy=bind(summary)); return self.value
                    if any(not any(r['action'] == 'tell_measured' for r in rows if r['task'] == task) for task in TASKS):
                        self.save(status='unscored_native_round_requires_cause_or_model_review', phase='no_unchanged_retry'); return self.value
                    batch = self.folder/f'batch_{index+1:02d}'; batch.mkdir(exist_ok=False)
                    ask_path = batch/'Ax_requests.json'
                    self.invoke('engine', ['ask', '--states', *[self.reg['Ax_states'][t] for t in TASKS],
                        '--output', ask_path, '--count', '3'], f'b{index+1:02d}-ask')
                    self.value['pending_Ax_asks'] += 6; self.save()
                    costs = self.append_costs(costs, batch/'host_costs_after_Ax_ask.json')
                    stamp = datetime.now(timezone.utc).strftime('%Y%m%dt%H%M%Sz')
                    quota = batch/'quota_before_preparation.json'
                    self.invoke('api', ['quota', '--jobs', self.reg['initial_jobs']['path'], '--output', quota], f'b{index+1:02d}-quota')
                    build_args = ['--action', 'build', '--stamp', stamp, '--initial-jobs', self.reg['initial_jobs']['path'],
                        '--initial-bank', self.reg['initial_bank']['path'], '--requests', ask_path, '--prior-costs', costs['path'], '--quota', quota]
                    self.invoke('builder', [*build_args, '--check-only'], f'b{index+1:02d}-storage-and-input-check')
                    self.invoke('builder', build_args, f'b{index+1:02d}-prepare')
                    run = 'goal33-Ax-native-'+stamp
                    jobs = ROOT/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json'
                    work = ROOT.parent/'work/kaggle_parallel_vision'/run; state = work/'deployment.json'
                    self.invoke('builder', ['--action', 'preflight', '--jobs', jobs, '--output', work/'independent_input_preflight_01.json'], f'b{index+1:02d}-native-preflight')
                    self.invoke('official', ['--jobs', jobs, '--state', state, '--action', 'preflight'], f'b{index+1:02d}-official-preflight')
                    fresh = batch/'quota_before_submission.json'
                    self.invoke('api', ['quota', '--jobs', jobs, '--output', fresh], f'b{index+1:02d}-fresh-quota')
                    next_reg = work/'execution_registration.json'
                    self.invoke('builder', ['--action', 'register', '--jobs', jobs, '--output', next_reg, '--quota', fresh,
                        '--reference-cache-3class', self.reg['reference_observer_caches']['3class']['path'],
                        '--reference-cache-4class', self.reg['reference_observer_caches']['4class']['path']], f'b{index+1:02d}-register')
                    # An interrupted/failed exact submit remains an intent for reconciliation.
                    self.invoke('official', ['--jobs', jobs, '--state', state, '--action', 'submit'], f'b{index+1:02d}-exact-submit')
                    self.value['new_scientific_jobs'] += 6; self.save()
                    self.invoke('api', ['verify-server', '--jobs', jobs, '--state', state, '--output', work/'server_submission_validation_01.json'], f'b{index+1:02d}-official-verification')
                    registration = bind(next_reg)
                    self.launch_native(registration, f'b{index+1:02d}-launch-native')
                self.save(status='registered_point_block_complete_review_required', phase='preserved_not_Goal_complete')
                return self.value
            except Exception as exc:
                import traceback
                (self.folder/'host_failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
                self.save(status='needs_cause_or_scientific_review', error=type(exc).__name__+': '+str(exc),
                    active_remote_jobs_left_intact=True, blind_retry_allowed=False)
                raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    create = sub.add_parser('register')
    for name in ('first-registration', 'Ax-state-3class', 'Ax-state-4class', 'output', 'record'):
        create.add_argument('--'+name, type=Path, required=True)
    create.add_argument('--max-points', type=int, default=24)
    create.add_argument('--poll-seconds', type=float, default=30.)
    create.add_argument('--prior-round-policy', type=Path)
    run = sub.add_parser('run'); run.add_argument('--registration', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'register':
        result = register(args.first_registration,
            {'3class':args.Ax_state_3class, '4class':args.Ax_state_4class}, args.output, args.record, args.max_points,
            args.poll_seconds, args.prior_round_policy)
    else:
        result = HostLoop(args.registration).run()
    print(json.dumps(dict(status=result['status'], goal_complete=False)))
