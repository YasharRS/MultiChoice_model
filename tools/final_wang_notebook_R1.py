"""Advance the R1 stage of an operator-started local Wang notebook."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import subprocess
from pathlib import Path

from tools.build_final_wang_candidates import prepare
from tools.control_final_wang_feedback import receive, reserve_returned_point
from tools.harvest_final_wang_parallel_ready import verify_bank
from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.monitor_final_wang_feedback import NEEDS_REVIEW, PRESERVED, run_stage
from tools.propose_final_wang_fit import ACCOUNTS, SCHEMA, TASKS, bind, checked, circuit, find_requests, read, require, save
from tools.run_final_wang_candidates import ACTIVE, RUNS, load_shard


STATE_SCHEMA = 'final_wang_notebook_R1_state_v1'
ALLOCATION_LOCK = RUNS / 'notebook_final_wang_account_allocation'
CHILDREN = {}


def _read_binding(ref):
    require(isinstance(ref, dict) and set(ref) == {'path', 'sha256'}, 'Expected a bound artifact')
    return checked(ref)


def _attempt(entry, task):
    binding = entry['preparation']
    prep = _read_binding(binding)
    requests = _read_binding(prep['requests'])
    request, = requests['requests']
    shard = load_shard(Path(binding['path']))
    require(shard.preparation == binding and request['task'] == shard.job['task'] == task
            and request['request_id'] == shard.job['request_id']
            and request['repeat_ids'] == [0], 'Exact full-corpus R1 preparation required')
    return request, shard


def inspect_config(config):
    """Audit bound inputs and visible exact versions without writes or remote calls."""
    task = config['task']
    accounts = config['accounts']
    require(task in TASKS and isinstance(accounts, list) and accounts and len(accounts) == len(set(accounts))
            and set(accounts) <= set(ACCOUNTS), 'Set distinct configured accounts for this task')
    history = _read_binding(config['history'])
    guide = _read_binding(config['variability'])
    objective = history['objective_registration']
    _read_binding(objective)
    require(history['schema'] == SCHEMA and task in history['tasks'] and guide['registration'] == objective,
            'History and variability must use the final frozen local objective')
    if config.get('feedback'):
        feedback = _read_binding(config['feedback'])
        require(feedback['status'] == 'R1_feedback_reviewed' and feedback['task'] == task
                and feedback['objective'] == objective and feedback['archive_replay'] is False,
                'Initial feedback belongs to a different search')
    points = []
    state = history['tasks'][task]
    for entry in config.get('active_r1', []):
        request, shard = _attempt(entry, task)
        saved = shard.saved()
        point = request['parameters']
        require(saved['version_number'] == 1 and saved['source_fingerprint'] == shard.fingerprint,
                'External R1 input must already have an exact audited version')
        controller = read(shard.receipt)
        official = _read_binding(controller['official_server_audit'])
        official_job, = official['jobs']
        require(controller['preparation'] == shard.preparation and official['status'] == 'verified'
                and official['jobs_manifest_sha256'] == shard.jobs_binding['sha256']
                and official_job['ref'] == saved['ref'] == shard.job['kernel_slug']
                and official_job['version'] == 1 and official_job['source_fingerprint'] == shard.fingerprint
                and official_job['is_private'] is True and official_job['enable_gpu'] is True,
                'The exact external run must have private GPU metadata verified')
        require(point not in points and (point in state.get('pending', []) or point in state.get('reservations', [])),
                'Duplicate external R1 or a point missing from the canonical history')
        points.append(point)
    require(all(point in points for point in state.get('pending', [])),
            'Each pending physical circuit needs an exact recorded preparation')
    return dict(status='preflight_passed', task=task, objective=objective, active_R1_count=len(points),
                measured_R1_count=len(state['measurements']))


def available_accounts(accounts, *, cap=3, exclude_run=None):
    """Conservative offline availability. The existing runner rechecks official identity."""
    require(1 <= cap <= 3, 'A wave must use one to three isolated accounts')
    busy = set()
    for path in RUNS.glob('final-wang-*/deployment.json'):
        if exclude_run is not None and path.parent.name == Path(exclude_run).name:
            continue
        payload = read(path)
        for job in payload['jobs'].values():
            claimed = any((path.parent/name).is_file() for name in (
                'notebook_R1_reservation.json', 'notebook_repeat_reservation.json'))
            if (job['version_number'] == 1 and job['status'] in ACTIVE
                    or job['version_number'] is None and claimed):
                busy.add(job['account'])
    result = []
    for account in accounts:
        if account in busy:
            continue
        try:
            with state_lock(RUNS/f'final_wang_account_{account}'):
                result.append(account)
        except RuntimeError:
            continue
        if len(result) >= cap:
            break
    return result


def _start(shard, output, api_python, mode):
    path = output/f'{shard.work.name}-{mode}'
    log = path.with_suffix('.log')
    intent = path.with_suffix('.json')
    if intent.exists():
        return False
    save(intent, dict(preparation=shard.preparation, checked_at=now(), mode=mode, log=str(log)))
    with log.open('xb') as stream:
        process = subprocess.Popen(
            [str(api_python), '-m', 'tools.run_final_wang_candidates', '--preparation',
             shard.preparation['path'], '--'+mode], stdout=stream, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    CHILDREN[path] = process
    save(path.with_suffix('.pid.json'), dict(pid=process.pid, intent=bind(intent)))
    return True


def _withdrawn(shard, controller):
    if (controller.get('status') != 'terminal_backup_incomplete'
            or controller.get('exact_status') != 'CANCEL_ACKNOWLEDGED'):
        return None
    saved = shard.saved()
    inventory = bind(shard.inventory)
    listed = checked(inventory)
    official = controller['official_server_audit']
    official_report = checked(official)
    proof, = official_report['jobs']
    require(official_report['status'] == 'verified'
            and controller['ref'] == proof['ref'] == saved['ref'] == listed['ref'] == shard.job['kernel_slug']
            and saved['version_number'] == proof['version'] == 1 and saved['source_fingerprint'] == shard.fingerprint
            and listed['session_status'] == saved['status'] == 'CANCEL_ACKNOWLEDGED'
            and listed['available_files'] == listed['downloaded_files'] == 0 and listed['listing_stale'] is False
            and all(row['status'] == 'terminal' for row in controller['attempts']),
            'Cancellation with possible outputs needs exact archival review')
    return dict(status='verified_cancelled_no_native_cost', measurements_added=0, controller=bind(shard.receipt),
                inventory=inventory, official_submission=official, deployment=bind(shard.state),
                preparation=shard.preparation, ref=shard.job['kernel_slug'])


def _external_collection_state(entry):
    path = Path(entry['external_status']) if entry.get('external_status') else None
    if path is not None:
        require(path.is_absolute() and path.name == 'status.json', 'Bind the exact external watcher status file')
    status = read(path) if path is not None and path.is_file() else {}
    phase = status.get('status')
    if phase in ('needs_local_review', 'feedback_preserved', 'parallel_R1_feedback_preserved',
                 'partial_parallel_feedback', 'already_reconciled'):
        return 'needs_local_review', status.get('error') or f'External collector ended in {phase} without the exact bank'
    pid = status.get('pid')
    if type(pid) is int and pid > 0:
        import psutil

        try:
            process = psutil.Process(pid)
            command = process.cmdline()
            if ('tools.monitor_final_wang_feedback' in command and process.is_running()
                    and process.status() != psutil.STATUS_ZOMBIE):
                output_index = command.index('--output') + 1 if '--output' in command else len(command)
                if output_index < len(command) and (Path(process.cwd())/command[output_index]).resolve() == path.parent:
                    return 'awaiting_existing_collector', None
        except (OSError, psutil.Error):
            pass
    lock = entry.get('external_collection_lock') or (path.parent if path is not None else None)
    if lock is not None:
        try:
            with state_lock(Path(lock)):
                pass
        except RuntimeError as error:
            if str(error) != 'Another process is using this deployment state':
                raise
            return 'awaiting_existing_collector', None
    return 'needs_local_review', 'The exact external collector has no live handle or completed bank'


def _result(entry, shard, output, numerical, api_python):
    saved = shard.saved()
    controller = read(shard.receipt) if shard.receipt.is_file() else {}
    if controller:
        require(controller['preparation'] == shard.preparation, 'Controller has a different immutable preparation')
    withdrawal = _withdrawn(shard, controller)
    if withdrawal:
        return 'withdrawn', withdrawal
    phase = controller.get('status')
    if phase in PRESERVED:
        refs = dict(preparation=shard.preparation, controller=bind(shard.receipt), terminal=controller['terminal'],
                    official_submission=controller['official_server_audit'], inventory=controller['inventory'])
        bank_dir = shard.work/'verified_01'
        path = bank_dir/'bank.json'
        if not path.is_file():
            if entry.get('external_collection', False):
                return _external_collection_state(entry)
            return _collect_bank(output, numerical, shard, refs, bank_dir, path)
        return 'bank_ready', verify_bank(path, shard.work, shard.job, refs)
    if phase in NEEDS_REVIEW:
        return 'needs_local_review', phase
    if saved['version_number'] == 1:
        # Existing exact observers own the same per-account OS lock.
        if controller.get('official_server_audit') and all(
                row['status'] == 'terminal' for row in controller['attempts']):
            try:
                with state_lock(RUNS/f"final_wang_account_{shard.job['account']}"):
                    pass
            except RuntimeError:
                return 'awaiting_exact_terminal_preservation', None
            if not _start(shard, output, api_python, 'monitor-existing'):
                child = CHILDREN.get(output/f'{shard.work.name}-monitor-existing')
                if child is not None and child.poll() is not None:
                    return 'needs_local_review', 'Exact monitor child exited before preservation'
        return 'awaiting_exact_terminal_preservation', None
    if entry.get('owned_by_notebook') is not True:
        return 'needs_local_review', 'Unknown submission identity'
    path = output/f'{shard.work.name}-run'
    if controller.get('submission_intent') and path not in CHILDREN:
        return 'needs_local_review', 'Attempted submission lacks an exact known version'
    if not _start(shard, output, api_python, 'run') and path in CHILDREN:
        if CHILDREN[path].poll() is not None:
            return 'needs_local_review', 'The dispatch child exited before an exact version was established'
    return 'awaiting_exact_submission', None


def _collect_bank(output, numerical, shard, refs, bank_dir, path):
    if path.is_file():
        return 'bank_ready', verify_bank(path, shard.work, shard.job, refs)
    if bank_dir.exists() or (output/(shard.work.name+'-collect.log')).exists():
        return 'needs_local_review', 'Incomplete local bank needs reconciliation'
    run_stage(output, shard.work.name+'-collect', numerical, 'tools.collect_final_wang_candidates',
              '--preparation', shard.preparation['path'], '--terminal', refs['terminal']['path'],
              '--server', refs['official_submission']['path'], '--output', bank_dir)
    return 'bank_ready', verify_bank(path, shard.work, shard.job, refs)


def _prepare_wave(history_ref, task, wave, accounts, destination, expansion=None):
    destination.mkdir(exist_ok=False)
    history = checked(history_ref)
    if expansion is not None:
        point = expansion['pooled_score']['candidate_setting']['circuit']
        measurements = history['tasks'][task]['measurements']
        require(any(row['parameters'] == point for row in measurements),
                'The expanded center must have its own measured full-corpus R1 outcome')
        history['tasks'][task]['expanded_parameters'] = circuit(point).to_dict()
        history_ref = save(destination/'expanded_center.json', history)
    requests_ref = find_requests(Path(history_ref['path']), task, wave, accounts, destination/'requests.json',
                                 trust_half_width=.15 if wave == 1 else None)
    request_set = checked(requests_ref)
    rows = []
    clock = datetime.now(timezone.utc)
    for slot, request in enumerate(request_set['requests']):
        split = save(destination/f'request_{slot:02d}.json', dict(request_set, requests=[request]))
        while True:
            stamp = clock.strftime('%Y%m%dt%H%M%Sz')
            root = RUNS/f'final-wang-{stamp}'
            clock += timedelta(seconds=1)
            if not root.exists():
                break
        preparation = prepare(Path(split['path']), root, stamp)
        save(root/'notebook_R1_reservation.json', dict(preparation=preparation, account=request['account']))
        rows.append(dict(preparation=preparation, owned_by_notebook=True, external_collection=False))
        history['tasks'][task].setdefault('pending', []).append(request['parameters'])
    return save(destination/'pending_history.json', history), rows


def _expansion_allowed(ref, objective, task):
    review = _read_binding(ref)
    pooled = review['pooled_score']
    bank = _read_binding(review['bank'])
    limits = pooled['endpoints_within_pooled_human_margins']
    require(review['status'] == 'R3_reviewed_paired_full_corpus' and review['eligible_to_lock'] is True
            and review['improved_pairs'] >= 2 and pooled['registration'] == objective
            and pooled['task'] == task and pooled['repeats'] == 3
            and pooled['complete_coverage'] is True and pooled['eligible_for_promotion'] is True
            and bank['task'] == task and bank['status'] == 'verified'
            and bank['repeat_ids'] == [0, 1, 2] and bank['native_controls_eligible'] is True
            and bank['physical_parameters'] == pooled['candidate_setting']['circuit']
            and limits and not all(limits.values()), 'Expansion needs repeatable gain with residual behavioral error')
    return review


def step(config, output, *, api_python, numerical, launch=False, expanded_review=None):
    """One tick. Only an operator-authorized tick may write or start a remote child."""
    validated = inspect_config(config)
    if not launch:
        return validated
    task, objective = validated['task'], validated['objective']
    output = Path(output).resolve()
    status_path = output/'status.json'
    with state_lock(output):
        output.mkdir(exist_ok=True)
        if status_path.is_file():
            record = read(status_path)
            require(record['schema'] == STATE_SCHEMA and record['config'] == config,
                    'Reuse the same bound notebook configuration on resume')
        else:
            record = dict(schema=STATE_SCHEMA, config=deepcopy(config), task=task, objective=objective,
                          history=config['history'], feedback=config.get('feedback'),
                          jobs=list(config.get('active_r1', [])), local_events=[],
                          initial_followup_already_started=bool(config.get('initial_followup_already_started')),
                          bootstrap_started=False, expanded_review=None)

        def stamp(phase, **fields):
            record.update(status=phase, updated_at=now(), **fields)
            write_json(status_path, record)
            return record

        history = checked(record['history'])
        state = history['tasks'][task]
        banks, withdrawn, waiting, blocked = [], [], [], []
        for entry in record['jobs']:
            request, shard = _attempt(entry, task)
            point = request['parameters']
            if point not in state.get('pending', []):
                require(point in state.get('reservations', []), 'An exact request disappeared from the history')
                continue
            try:
                phase, detail = _result(entry, shard, output, Path(numerical), Path(api_python))
            except (OSError, ValueError, KeyError) as error:
                blocked.append(dict(ref=shard.job['kernel_slug'], phase='failed_local_preservation_or_collection',
                                    error=str(error)))
                continue
            if phase == 'bank_ready':
                banks.append(Path(detail['path']))
            elif phase == 'withdrawn':
                detail['parameters'] = circuit(point).to_dict()
                withdrawn.append(detail)
                reserve_returned_point(state, point)
            elif phase == 'needs_local_review':
                blocked.append(dict(ref=shard.job['kernel_slug'], phase=detail))
            else:
                waiting.append(dict(ref=shard.job['kernel_slug'], phase=phase))
        if banks or withdrawn:
            event = output/f'event_{len(record["local_events"])+1:03d}'
            if event.exists():
                return stamp('needs_local_review', reason='An interrupted exact feedback event needs reconciliation',
                             waiting=waiting, blocked=blocked)
            event.mkdir(exist_ok=False)
            if withdrawn:
                history.setdefault('administrative_withdrawals', []).extend(withdrawn)
                record['history'] = save(event/'withdrawals_applied.json', history)
            if banks:
                wave = 3 if record['expanded_review'] else 2
                feedback_ref = receive(Path(record['history']['path']), task, (), banks, Path(config['variability']['path']),
                                       event/'feedback', wave, ())
                record.update(feedback=feedback_ref, history=checked(feedback_ref)['history_after'])
            record['local_events'].append(dict(history=record['history'], feedback=record['feedback']))
        stamp('checking_R1', waiting=waiting, blocked=blocked)

        live = checked(record['history'])['tasks'][task].get('screened_R1_scores', [])
        expansion = None
        if expanded_review is not None:
            expansion = _expansion_allowed(expanded_review, objective, task)
            require(record['expanded_review'] in (None, expanded_review), 'Expanded search evidence differs on resume')
        if expanded_review is not None and record['expanded_review'] is not None:
            wave = None
        elif expanded_review is not None:
            require(record['initial_followup_already_started'] and not waiting and not blocked,
                    'Resolve the bounded four-parameter study before expanding')
            wave = 3
        elif live and not record['initial_followup_already_started']:
            wave = 2
        elif not live and not waiting and not blocked and not record['bootstrap_started']:
            wave = 1
        else:
            wave = None

        if wave:
            try:
                with state_lock(ALLOCATION_LOCK):
                    accounts = available_accounts(config['accounts'], cap=1 if wave == 1 else 3)
                    if not accounts:
                        return stamp('awaiting_available_R1_account', pending_wave=wave)
                    destination = output/f'wave_{wave}'
                    if destination.exists():
                        return stamp('needs_local_review', reason='Incomplete local wave preparation needs reconciliation')
                    history_ref, jobs = _prepare_wave(record['history'], task, wave, accounts, destination,
                                                      expansion if wave == 3 else None)
                    record.update(history=history_ref, jobs=record['jobs']+jobs)
                    if wave == 1:
                        record['bootstrap_started'] = True
                    elif wave == 2:
                        record['initial_followup_already_started'] = True
                    else:
                        record['expanded_review'] = expanded_review
                    stamp('awaiting_R1_results', dispatched_wave=wave, planned_accounts=accounts)
                    for entry in jobs:
                        _, shard = _attempt(entry, task)
                        _start(shard, output, Path(api_python), 'run')
                    return record
            except RuntimeError as error:
                if str(error) != 'Another process is using this deployment state':
                    raise
                return stamp('awaiting_available_R1_account', pending_wave=wave)
        if waiting:
            return stamp('awaiting_R1_results')
        if blocked:
            return stamp('needs_local_review')
        if not live:
            return stamp('needs_local_review', reason='No verified live full-corpus R1 cost')
        return stamp('ready_for_confirmation', measured_R1_count=len(live))
