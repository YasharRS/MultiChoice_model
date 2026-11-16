"""Resume full-corpus Wang optimization from audited local evidence."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import time

from tools.build_final_wang_candidates import prepare
from tools.control_final_wang_feedback import receive, reserve_returned_point
from tools.final_wang_notebook_R1 import ALLOCATION_LOCK, CHILDREN, _attempt, _result, _start, available_accounts
from tools.kaggle_parallel_vision import safe_message, state_lock, write_json
from tools.monitor_final_wang_feedback import NEEDS_REVIEW, PRESERVED
from tools.propose_final_wang_fit import ACCOUNTS, SCHEMA, TASKS, bind, checked, circuit, read, require, save
from tools.run_final_wang_candidates import RUNS
from tools.update_experiment_register import captured_worker_signals


STATE = 'continuous_wang_controller_v1'
DEFAULT_ACCOUNTS = ('yasharrs', 'yshahir', 'aahm18766', 'yasharrshahir', 'ibrainbytes', 'barekati77')
RESOLVED = {'R1_cost_received', 'native_controls_infeasible', 'native_objective_unavailable', 'cancelled_verified'}
OPTIMIZER = (
    'import sys; from pathlib import Path; from tools.continuous_wang_acquisition import propose; '
    'history, task, account, output, iteration = sys.argv[1:]; '
    'propose(Path(history), task, [account], Path(output), iteration=int(iteration))'
)


def _save_snapshot(path, document):
    if path.is_file():
        require(read(path) == document, f'Conflicting immutable checkpoint at {path}')
        return bind(path)
    return save(path, document)


def initialize(bootstrap, output):
    initial = bind(bootstrap)
    starting = checked(initial)
    require(starting['schema'] == SCHEMA and set(starting['tasks']) == set(TASKS),
            'Bootstrap must bind the common objective and both tasks')
    checked(starting['objective_registration'])
    guide = checked(starting['repeat_variability'])
    require(guide['registration'] == starting['objective_registration'], 'Bootstrap repeat guide differs')
    path = output / 'state.json'
    if path.is_file():
        state = read(path)
        require(state['schema'] == STATE and state['bootstrap'] == initial, 'Use a new output to change bootstrap')
        checked(state['history'])
        return state
    require(all(not starting['tasks'][task].get('pending') for task in TASKS),
            'Bootstrap cannot contain pending settings without exact local preparations')
    state = dict(schema=STATE, bootstrap=initial, history=initial, jobs=[], confirmation={},
                 status='active')
    write_json(path, state)
    return state


def allocate(ledger, output, task, account, optimizer):
    history = checked(ledger['history'])
    iteration = sum(j['task'] == task for j in ledger['jobs'])
    history_id = ledger['history']['sha256'][:8]
    event = output / f'{task}_R1_{iteration:05d}_{account}_{history_id}'
    event.mkdir(exist_ok=True)
    submission = event / 'request.json'
    if submission.is_file():
        request_ref = bind(submission)
    else:
        with (event / 'proposer.log').open('ab') as log:
            process = subprocess.run([str(optimizer), '-c', OPTIMIZER, ledger['history']['path'], task, account,
                                      str(submission), str(iteration)], stdout=log, stderr=subprocess.STDOUT,
                                     check=False, timeout=180)
        require(process.returncode == 0, f'Acquisition failed for {task}. See {event / "proposer.log"}')
        request_ref = bind(submission)
    proposal = checked(request_ref)
    request, = proposal['requests']
    parameters = circuit(request['parameters']).to_dict()
    settings = history['tasks'][task]
    used = [*settings.get('pending', []), *settings.get('reservations', []),
            *(row['parameters'] for row in settings['measurements']),
            *(row['parameters'] for row in settings.get('nominal_observations', []))]
    require(proposal['provenance']['inputs'] == ledger['history'] and request['task'] == task
            and request['account'] == account and request['profile'] == ACCOUNTS[account]
            and request['repeat_ids'] == [0] and parameters not in used,
            'Rejected duplicated or stale acquisition')
    stamp = datetime.now(timezone.utc)
    while (root := RUNS / f'final-wang-{stamp:%Y%m%dt%H%M%Sz}').exists() or any(
            row['run'] == str(root) for row in ledger['jobs']):
        stamp += timedelta(seconds=1)
    settings.setdefault('pending', []).append(parameters)
    job = dict(task=task, account=account, request=request_ref, parameters=parameters, event=str(event),
               run=str(root), status='local_preparation_reserved', request_id=request['request_id'],
               owned_by_notebook=True)
    ledger['jobs'].append(job)
    ledger['history'] = _save_snapshot(event / 'reserved_history.json', history)
    write_json(output / 'state.json', ledger)
    return job


def prepare_job(job):
    run = Path(job['run'])
    prep_file = run / 'preparation.json'
    if prep_file.is_file():
        prep = bind(prep_file)
    else:
        require(not run.exists(), f'Exact cold preparation is incomplete. Review {run}')
        prep = prepare(Path(job['request']['path']), run, run.name.removeprefix('final-wang-'))
    deed = checked(prep)
    require(deed['requests'] == job['request'], 'Cold preparation binds another proposal')
    _save_snapshot(run / 'notebook_R1_reservation.json', dict(preparation=prep, account=job['account']))
    job.update(preparation=prep, status='prepared_not_submitted')


def child_alive(event, shard):
    """Reattach only to a PID whose live arguments bind this exact preparation."""
    for mode in ('run', 'monitor-existing'):
        code = event / f'{shard.work.name}-{mode}'
        live = CHILDREN.get(code)
        if live is not None and live.poll() is None:
            return True
        receipt = code.with_suffix('.pid.json')
        if not receipt.is_file():
            continue
        info = read(receipt)
        intent = checked(info['intent'])
        require(intent['preparation'] == shard.preparation and intent['mode'] == mode,
                'Dispatch receipt belongs to another preparation')
        pid = info['pid']
        require(type(pid) is int and pid > 0, 'Invalid saved runner PID')
        if os.name == 'nt':
            command = subprocess.run(
                ['powershell.exe', '-NoProfile', '-Command',
                 f'(Get-CimInstance Win32_Process -Filter "ProcessId = {pid}").CommandLine'],
                capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=10, check=True
            ).stdout
        else:
            try:
                command = Path(f'/proc/{pid}/cmdline').read_bytes().decode().replace(chr(0), ' ')
            except FileNotFoundError:
                continue
        if ('tools.run_final_wang_candidates' in command and
                shard.preparation['path'] in command and '--' + mode in command):
            return True
    return False


def receive_bank(state, job, bank_ref):
    event = Path(job['event'])
    report_path = event / 'feedback' / 'feedback.json'
    bank = checked(bank_ref)
    before = state['history']
    if report_path.is_file():
        feedback = bind(report_path)
    else:
        require(not report_path.parent.exists(), f'Exact feedback needs review at {report_path.parent}')
        history = checked(before)
        feedback = receive(Path(before['path']), job['task'], (), (Path(bank_ref['path']),),
                           Path(history['repeat_variability']['path']), report_path.parent, 1, ())
    report = checked(feedback)
    require(report['history_before'] == before and report['task'] == job['task'],
            'Feedback snapshot does not match the outstanding exact job')
    scores = report['newly_received_real_costs']
    require(len(scores) <= 1 and (
        scores and checked(scores[0])['bank'] == bank_ref or
        not scores and any(row.get('bank') == bank_ref
                           or ('score' in row and checked(row['score'])['bank'] == bank_ref)
                           for row in report['unusable_results'])),
        'Feedback does not account for the exact native bank')
    updated = checked(report['history_after'])
    task = updated['tasks'][job['task']]
    require(job['parameters'] not in task['pending'], 'Terminal evaluation did not release its reservation')
    scientific = bank['scientific_status']
    job_status = 'R1_cost_received' if scores else 'native_objective_unavailable'
    if bank['status'] == 'verified' and scientific in ('native_paths_complete', 'native_control_infeasible'):
        passed = bank['native_controls_eligible']
        require(type(passed) is bool and passed == (scientific == 'native_paths_complete'),
                'Native result disagrees with verified nominal gate')
        task.setdefault('nominal_observations', []).append(
            dict(parameters=job['parameters'], passed=passed, summary=bank['nominal_controls'], receipt=bank_ref))
        if not passed:
            job_status = 'native_controls_infeasible'
    state['history'] = _save_snapshot(event / 'received_history.json', updated)
    job.update(status=job_status, bank=bank_ref, feedback=feedback, score=scores[0] if scores else None)


def observe(state, job, *, api_python, numerical, launch):
    if 'preparation' not in job:
        return
    request, shard = _attempt(job, job['task'])
    require(request['parameters'] == job['parameters'] and request['account'] == job['account'],
            'Native job binding differs from reserved parameters')
    saved = shard.saved()
    job.update(ref=saved['ref'], version=saved['version_number'], kaggle=saved['status'])
    signals, _ = captured_worker_signals(shard.job, shard.state, saved)
    job['native_progress'] = signals['progress']
    job['fresh_GPU'] = signals['gpu'] if signals['gpu_is_fresh'] else None
    controller = read(shard.receipt) if shard.receipt.is_file() else {}
    phase = controller.get('status')
    if not launch and phase not in PRESERVED | NEEDS_REVIEW:
        return
    event = Path(job['event'])
    if launch and phase not in PRESERVED | NEEDS_REVIEW:
        if child_alive(event, shard):
            job['status'] = 'awaiting_exact_terminal_preservation' if saved['version_number'] else 'awaiting_exact_submission'
            return
        if saved['version_number'] == 1 and controller.get('official_server_audit'):
            # Recover a lost local observer only. The exact run is never submitted again.
            account_lock = RUNS / f'final_wang_account_{job["account"]}'
            try:
                with state_lock(account_lock):
                    pass
            except RuntimeError:
                job['status'] = 'awaiting_exact_terminal_preservation'
                return
            if _start(shard, event, api_python, 'monitor-existing'):
                job['status'] = 'awaiting_exact_terminal_preservation'
                return
            job.update(status='needs_local_review', review_reason='The resumed exact observer has no live handle')
            return
        run_intent = event / f'{shard.work.name}-run.json'
        if run_intent.exists():
            job.update(status='needs_local_review', review_reason='Exact submission has no known version or live handle')
            return
    status, value = _result(job, shard, event, numerical, api_python)
    if status == 'bank_ready':
        receive_bank(state, job, value)
    elif status == 'withdrawn':
        history = checked(state['history'])
        reserve_returned_point(history['tasks'][job['task']], job['parameters'])
        state['history'] = _save_snapshot(event / 'withdrawn_history.json', history)
        job.update(status='cancelled_verified', withdrawal=_save_snapshot(event / 'withdrawal.json', value))
    else:
        job['status'] = status
        if value:
            job['review_reason'] = value


def _try(action, job):
    try:
        action()
    except (OSError, ArithmeticError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
        job.update(status='needs_local_review', review_reason=safe_message(str(error)))


def check_confirmations(ledger, output, accounts, blocked, *, api_python, numerical, launch, t11_reference):
    from tools.continuous_wang_confirmation import advance

    for task in TASKS:
        history = checked(ledger['history'])
        state = history['tasks'][task]
        t11 = (t11_reference or state.get('reference_certificate')) if task == '3class' else None
        try:
            result = advance(task=task, objective=history['objective_registration'],
                             score_receipts=state.get('screened_R1_scores', []),
                             archived_r3=state.get('paired_R3_reviews', []), variability=history['repeat_variability'],
                             state_root=output / f'{task}_confirmation', accounts=[a for a in accounts if a not in blocked],
                             api_python=api_python, numerical=numerical, t11_reference=t11, history=ledger['history'],
                             launch=launch and (task != '3class' or t11 is not None))
        except (OSError, ArithmeticError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
            existing = ledger['confirmation'].get(task, {})
            ledger['confirmation'][task] = dict(existing, status='requires_confirmation_review',
                                                review_reason=safe_message(str(error)))
            blocked.update(existing.get('busy_accounts', []))
            continue
        blocked.update(result['busy_accounts'])
        # Bind every sealed outcome once without letting R3/R10 costs enter the R1 history.
        evidence = state.setdefault('confirmation_evidence', [])
        known = {row['receipt']['sha256'] for row in evidence}
        additions = [row for row in result['new_evidence'] if row['receipt']['sha256'] not in known]
        for row in additions:
            require(row['task'] == task and row['tier'] in (3, 10), 'Confirmation belongs to another task or tier')
            proof = checked(row['receipt'])
            if row['tier'] == 3 and proof['status'] == 'R3_reviewed_paired_full_corpus':
                state.setdefault('paired_R3_reviews', []).append(row['receipt'])
                if not proof['eligible_to_lock']:
                    state.setdefault('paired_R3_rejections', []).append(row['receipt'])
            evidence.append(row)
        if additions:
            ledger['history'] = _save_snapshot(output / f'{task}_confirmation_{len(evidence):06d}.json', history)
        ledger['confirmation'][task] = {k: v for k, v in result.items() if k != 'updated_at'}
    if all(ledger['confirmation'].get(task, {}).get('scientific_acceptance') is True for task in TASKS):
        ledger['status'] = ('accepted' if all(j['status'] in RESOLVED for j in ledger['jobs'])
                            else 'fit_accepted_draining')


def step(bootstrap, output, *, accounts, api_python, numerical, optimizer, slots_per_task=3,
         prepare_local=False, launch=False, t11_reference=None):
    require(bool(accounts) and len(accounts) == len(set(accounts)) and set(accounts) <= set(ACCOUNTS),
            'Choose distinct registered Kaggle accounts')
    require(1 <= slots_per_task <= 3, 'Choose one to three concurrent R1 accounts per task')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    with state_lock(RUNS / 'continuous_wang_controller'), state_lock(output / 'state.json'):
        ledger = initialize(bootstrap, output)
        if prepare_local or launch:
            registry = RUNS / 'continuous_wang_registry'
            registry.mkdir(exist_ok=True)
            _save_snapshot(registry / f"{ledger['bootstrap']['sha256']}.json",
                           dict(bootstrap=ledger['bootstrap'], output=str(output)))
        active = [job for job in ledger['jobs'] if job['status'] not in RESOLVED]
        for job in active:
            if job['status'] != 'prepared_not_submitted':
                _try(lambda: observe(ledger, job, api_python=api_python, numerical=numerical, launch=launch), job)
                write_json(output / 'state.json', ledger)

        blocked = {
            job['account'] for job in ledger['jobs'] if job['status'] not in RESOLVED
        }
        if launch or ledger['confirmation']:
            check_confirmations(ledger, output, accounts, blocked, api_python=api_python, numerical=numerical,
                                launch=launch, t11_reference=t11_reference)
            write_json(output / 'state.json', ledger)
        if ledger['status'] == 'active' and (prepare_local or launch):
            for job in active:
                if job['status'] == 'local_preparation_reserved':
                    _try(lambda: prepare_job(job), job)
                    write_json(output / 'state.json', ledger)
            with state_lock(ALLOCATION_LOCK):
                # Keep newly free slots available while a matched promotion waits for its pair.
                needs_R3_capacity = any(r.get('status') == 'waiting_for_R3_capacity'
                                        for r in ledger['confirmation'].values())
                for account in ([] if needs_R3_capacity else accounts):
                    if account in blocked or not available_accounts([account], cap=1):
                        continue
                    tasks = [task for task in TASKS if ledger['confirmation'].get(task, {}).get('status')
                             not in ('waiting_for_R10', 'waiting_for_R10_capacity', 'waiting_for_R10_verification',
                                     'R3_ready_for_R10', 'R10_pooled_fit_accepted')]
                    if not tasks:
                        break
                    counts = {task: sum(j['task'] == task and j['status'] not in RESOLVED for j in ledger['jobs'])
                              for task in tasks}
                    task = min(tasks, key=counts.get)
                    if counts[task] >= slots_per_task:
                        break
                    job = allocate(ledger, output, task, account, optimizer)
                    _try(lambda: prepare_job(job), job)
                    write_json(output / 'state.json', ledger)
            if launch:
                for job in ledger['jobs']:
                    if job['status'] == 'prepared_not_submitted':
                        _try(lambda: observe(ledger, job, api_python=api_python, numerical=numerical, launch=True), job)
                        write_json(output / 'state.json', ledger)

        report = progress(ledger)
        write_json(output / 'status.json', report)
        return report


def progress(ledger):
    history = checked(ledger['history'])
    tasks = {}
    for task in TASKS:
        state = history['tasks'][task]
        measured = [checked(e['score']) for e in state['measurements']]
        best = min(measured, key=lambda m: m['J'], default=None)
        jobs = [j for j in ledger['jobs'] if j['task'] == task]
        tasks[task] = dict(
            measured_R1_count=len(measured),
            native_control_passes=sum(row['passed'] for row in state.get('nominal_observations', [])),
            native_control_failures=sum(not row['passed'] for row in state.get('nominal_observations', [])),
            pending_R1_count=len(state.get('pending', [])),
            latest_R1_J=measured[-1]['J'] if measured else None,
            reference_R10_J=checked(state['reference_R10'])['J'] if state.get('reference_R10') else None,
            human_human_margins=best['margins'] if best else None,
            best_measured_R1_J=best['J'] if best else None,
            best_measured_R1_normalized=(
                best['arms'].get('candidate', best['arms']['reference'])['objective']['normalized'] if best else None),
            best_measured_R1_endpoints=best['endpoints_within_pooled_human_margins'] if best else None,
            confirmation=ledger['confirmation'].get(task),
            jobs=[{field: job[field] for field in ('account', 'request_id', 'status', 'ref', 'version', 'kaggle',
                                                   'review_reason', 'bank', 'score', 'native_progress', 'fresh_GPU')
                   if field in job} for job in jobs])
    return dict(schema=STATE, status=ledger['status'], pid=os.getpid(), objective=history['objective_registration'],
                history=ledger['history'], tasks=tasks)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('state', 'output', 'api-python', 'numerical', 'optimizer'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--account', action='append')
    parser.add_argument('--slots-per-task', type=int, default=3)
    parser.add_argument('--t11-reference', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare', action='store_true', help='Reserve and prepare locally')
    mode.add_argument('--launch', action='store_true', help='Launch authorized private jobs and observe exact versions')
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args(argv)
    previous = None
    while True:
        result = step(args.state, args.output, accounts=args.account or DEFAULT_ACCOUNTS, api_python=args.api_python,
                      numerical=args.numerical, optimizer=args.optimizer, slots_per_task=args.slots_per_task,
                      prepare_local=args.prepare, launch=args.launch, t11_reference=args.t11_reference)
        if result != previous:
            print(json.dumps(result), flush=True)
        if not args.watch or result['status'] == 'accepted':
            return
        previous = result
        time.sleep(20)


if __name__ == '__main__':
    main()
