"""Resume paired confirmation from sealed native receipts without reissuing a run."""

from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import subprocess

from tools import prepare_final_wang_R3_confirmation as r3
from tools import prepare_final_wang_R10_confirmation as r10
from tools import run_final_wang_candidates as launcher
from tools import run_final_wang_repeat_confirmation as repeat
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read


SCHEMA = 'final_wang_notebook_confirmation_v1'
ALLOCATION_LOCK = launcher.RUNS/'notebook_final_wang_account_allocation'
REVIEW_PHASES = {'preflight_requires_review', 'requires_exact_reconciliation',
                 'observation_watchdog', 'terminal_backup_incomplete'}
CHILDREN = {}
require, checked = launcher.require, launcher.checked


def feedback_sequence(receipts, task, objective):
    if isinstance(receipts, dict):
        receipts = [receipts]
    records = []
    for receipt in receipts or ():
        feedback = read(checked(receipt))
        require(feedback['task'] == task and feedback['objective'] == objective
                and feedback['status'] == 'R1_feedback_reviewed' and feedback['archive_replay'] is False,
                'Use the verified live feedback for this task and objective')
        records.append((receipt, feedback))
    return records


def available_accounts(accounts, cap, *, exclude_run=None):
    from tools.final_wang_notebook_R1 import available_accounts as select

    options = {} if exclude_run is None else {'exclude_run': exclude_run}
    return select(accounts, cap=cap, **options)


def reserve_repeat_accounts(index):
    for row in read(index)['preparations']:
        preparation = row['preparation']
        directory = checked(preparation).parent
        write_json(directory/'notebook_repeat_reservation.json',
                   dict(preparation=preparation, account=row['account'], index=bind(index)))


def next_repeat_stamp_free(count):
    start = datetime.now(timezone.utc).replace(microsecond=0)
    return all(not (launcher.RUNS / f"final-wang-repeat-{(start + timedelta(seconds=index)):%Y%m%dt%H%M%Sz}").exists()
               for index in range(count))


def start_worker(shard, api_python, work, *, monitor=False):
    name = 'monitor_only' if monitor else 'dispatch_once'
    work.mkdir(parents=True, exist_ok=True)
    intent = work/f'{name}_intent.json'
    if intent.exists():
        return False
    with state_lock(intent):
        if intent.exists():
            return False
        log = work/f'{name}.log'
        command = [str(Path(api_python).resolve(strict=True)), '-m', 'tools.run_final_wang_candidates',
                   '--monitor-existing' if monitor else '--run', '--preparation', str(checked(shard.preparation))]
        write_json(intent, dict(preparation=shard.preparation, monitor_only=monitor,
                               log=str(log), created=datetime.now(timezone.utc).isoformat()))
        with log.open('xb') as stream:
            child = subprocess.Popen(command, cwd=launcher.ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        CHILDREN[intent] = child
        write_json(work/f'{name}_process.json', dict(intent=bind(intent), pid=child.pid))
    return True


def shard_progress(indices, output, api_python, launch, inherited):
    _, _, _, _, shards, _ = repeat.prepared_shards(indices)
    inherited_refs = set()
    for path in inherited:
        record = read(path)
        inherited_refs.update(row['preparation']['sha256'] for row in record['preparations'])
    progress = []
    for shard in shards:
        receipt = read(shard.receipt) if shard.receipt.exists() else {}
        saved = shard.saved()
        if receipt:
            require(receipt['preparation'] == shard.preparation and receipt['ref'] == shard.job['kernel_slug'],
                    'The running controller belongs to a different repeat shard')
        phase = receipt.get('status', 'awaiting_exact_controller')
        row = dict(ref=shard.job['kernel_slug'], account=shard.job['account'], repeat_ids=list(shard.repeats),
                   controller_phase=phase, exact_status=saved.get('status'), ready=phase in repeat.PRESERVED)
        progress.append(row)
        if row['ready'] or phase in REVIEW_PHASES or not launch:
            continue
        owner = shard.job['account']
        directory = output/shard.preparation['sha256'][:16]
        if not receipt and shard.preparation['sha256'] not in inherited_refs and saved.get('version_number') is None:
            previous = CHILDREN.get(directory/'dispatch_once_intent.json')
            if previous is not None and previous.poll() is not None:
                row.update(controller_phase='requires_exact_reconciliation',
                           dispatch_log=str(directory/'dispatch_once.log'))
                continue
            with state_lock(ALLOCATION_LOCK):
                if owner in available_accounts([owner], 1, exclude_run=shard.work):
                    if start_worker(shard, api_python, directory):
                        row['action'] = 'exact_dispatch_started'
            continue
        retry_at = launcher.status_retry_deadline(saved)
        if (receipt.get('official_server_audit') and saved.get('version_number') == 1
                and (retry_at is None or datetime.now(timezone.utc) >= retry_at)):
            # The old controller holds this lock during monitoring. A successful check allows only
            # monitor-only attachment, so even a late-running exact version cannot be resubmitted.
            account_lock = launcher.RUNS/f'final_wang_account_{owner}'
            try:
                with state_lock(account_lock):
                    pass
            except RuntimeError:
                continue
            if start_worker(shard, api_python, directory, monitor=True):
                row['action'] = 'monitor_only_started'
    return progress


def inspect_previous_report(path, tier, indices, objective, task):
    if not path.is_file():
        return None
    reference = bind(path)
    report = read(checked(reference))
    require(report['schema'] == repeat.SCHEMA and report['task'] == task and report['tier'] == tier
            and report['preparations'] == [bind(item) for item in indices] and report['objective'] == objective,
            'Existing confirmation report belongs to a different immutable wave')
    return reference, report


def collect_ready(indices, output, numerical, objective, task, tier, previous=None):
    existing = (inspect_previous_report(previous, tier, indices, objective, task) if previous else None)
    if existing and existing[1]['status'] == f'R{tier}_paired_scored':
        return existing
    if previous and previous.parent.exists():
        # A previously launched separate collector owns its output lock until it finishes.
        try:
            with state_lock(previous.parent):
                pass
        except RuntimeError:
            return None
        refreshed = inspect_previous_report(previous, tier, indices, objective, task)
        if refreshed and refreshed[1]['status'] == f'R{tier}_paired_scored':
            return refreshed

    older = [output, *sorted(output.parent.glob(f'{output.name}_[0-9][0-9]'))]
    for folder in reversed(older):
        prior = inspect_previous_report(folder/'confirmation.json', tier, indices, objective, task)
        if prior and (prior[1]['status'] == f'R{tier}_paired_scored'
                      or any(row.get('eligible') is False for row in prior[1]['shards'])):
            return prior
    new_path = output
    index = 1
    while new_path.exists() or new_path.with_suffix('.log').exists():
        index += 1
        new_path = output.with_name(f'{output.name}_{index:02d}')
    log = new_path.with_suffix('.log')
    arguments = [arg for path in indices for arg in ('--index', str(path))]
    with log.open('xb') as stream:
        process = subprocess.run([str(Path(numerical).resolve(strict=True)), '-m',
                                  'tools.run_final_wang_repeat_confirmation', *arguments, '--output', str(new_path)],
                                 cwd=launcher.ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
    require(process.returncode == 0, f'Paired local collection needs review. See {log}')
    return inspect_previous_report(new_path/'confirmation.json', tier, indices, objective, task)


def r3_priority(reports):
    winners = []
    for report in reports:
        if report['status'] != 'R3_paired_scored':
            continue
        reference = report['score']
        review = read(checked(reference))
        require(review['status'] == 'R3_reviewed_paired_full_corpus' and review['bank'] == report['bank']
                and review['eligible_to_lock'] == report['eligible_to_lock'],
                'Paired review does not match its report')
        if review['eligible_to_lock']:
            score = review['pooled_score']['J']
            require(math.isfinite(score), 'A qualifying paired score must be finite')
            winners.append((score, reference['sha256'], reference, review))
    return min(winners, default=None, key=lambda row: row[:2])


def step(config, output, *, r1_feedback, api_python, numerical, launch=False, expanded_finished=False,
         r1_complete=True):
    """Advance one confirmation step. Creating a notebook never calls this with launch enabled."""
    task = config['task']
    objective = config['objective']
    checked(objective)
    accounts = config['accounts']
    t11 = checked(config['t11_reference']) if config.get('t11_reference') else None
    output = Path(output).resolve()
    require(task in ('3class', '4class') and output.is_relative_to(r3.repeats.WORK.resolve()),
            'Use a single task and a confirmation directory under the research work tree')
    records = feedback_sequence(r1_feedback, task, objective)
    inherited = [checked(reference) for reference in config.get('existing_r3_indices', [])]
    external = config.get('existing_r3_results', [])
    require(not external or len(external) == len(inherited), 'Existing R3 indices and outputs must line up')
    configured = dict(zip(inherited, (checked(path) if isinstance(path, dict) else Path(path).resolve()
                                       if path else None for path in external), strict=False))
    output.mkdir(parents=True, exist_ok=True)
    status_path = output/'status.json'

    def status(phase, **extra):
        value = dict(schema=SCHEMA, task=task, objective=objective, status=phase,
                     updated_at=datetime.now(timezone.utc).isoformat(), **extra)
        write_json(status_path, value)
        return value

    with state_lock(output):
        if status_path.is_file():
            prior = read(status_path)
            require(prior['schema'] == SCHEMA and prior['task'] == task and prior['objective'] == objective,
                    'Confirmation directory belongs to a different task')
            if prior['status'] == 'confirmation_complete':
                for key in ('identity', 'score', 'bank'):
                    if prior[key] is not None:
                        checked(prior[key])
                return prior

        lock_path = output/'identity'/r10.LOCK_NAME
        if not lock_path.is_file():
            local = sorted((output/'R3_plans').glob('*/preparation_index.json'))
            plans = inherited+local
            by_digest = {}
            for path in plans:
                plan = read(path)
                require(plan['task'] == task and plan['candidate']['objective'] == objective,
                        'An R3 preparation belongs to another task or objective')
                digest = plan['candidate']['score']['sha256']
                require(digest not in by_digest, 'Multiple R3 preparations for the same candidate')
                by_digest[digest] = path
            candidates = {row['score']['sha256']: receipt for receipt, feedback in records[-1:]
                          for row in feedback['R3_shortlist'] if row['promote_to_R3'] is True}
            if r1_complete:
                require(bool(records), 'Confirmation selection requires completed live R1 feedback')
                unprepared = [(digest, proof) for digest, proof in candidates.items() if digest not in by_digest]
                if unprepared and launch:
                    limit = 2 if task == '3class' else 1
                    with state_lock(ALLOCATION_LOCK):
                        owners = available_accounts(accounts, limit)
                        if len(owners) == limit and next_repeat_stamp_free(limit):
                            digest, proof = unprepared.pop(0)
                            folder = output/'R3_plans'/digest[:16]
                            index = checked(r3.prepare(checked(proof), folder, owners, score_digest=digest,
                                                       t11_reference=t11))
                            reserve_repeat_accounts(index)
                            plans.append(index)
                            by_digest[digest] = index
                pending_scores = [digest for digest in candidates if digest not in by_digest]
            else:
                pending_scores = []

            finished, waiting = [], []
            for digest, path in by_digest.items():
                work = output/'R3_tracking'/digest[:16]
                progress = shard_progress([path], work, api_python, launch, inherited)
                if any(row['controller_phase'] in REVIEW_PHASES for row in progress):
                    return status('needs_local_review', tier=3, shards=progress)
                if not all(row['ready'] for row in progress):
                    waiting.extend(progress)
                    continue
                result = collect_ready([path], work/'result', numerical, objective, task, 3, configured.get(path))
                if result is None:
                    waiting.extend(progress)
                    continue
                result_ref, report = result
                if report['status'] == 'R3_paired_scored':
                    finished.append(report)
                elif any(row.get('eligible') is False and row.get('status') == 'verified' for row in report['shards']):
                    # An exact scientific gate failure eliminates the candidate without inventing an R3 cost.
                    finished.append(report)
                else:
                    return status('needs_local_review', tier=3, report=result_ref, shards=report['shards'])
            if not r1_complete:
                return status('waiting_for_R1_evidence', inherited_R3=waiting, completed_R3=len(finished))
            if waiting or pending_scores:
                return status('waiting_for_R3', shards=waiting, unprepared_scores=pending_scores, completed_R3=len(finished))

            best = r3_priority(finished)
            if best is not None:
                _, _, review_ref, review = best
                if not expanded_finished and not all(review['pooled_score']['endpoints_within_pooled_human_margins'].values()):
                    return status('expanded_R1_requested', expanded_review=review_ref,
                                  reason='Repeatable paired R3 gain with residual human-margin error')
                r10.lock_identity(checked(objective), task, lock_path.parent, r3_review=checked(review_ref),
                                  t11_reference=t11)
            else:
                reason = ('The reconciled live R1 search and completed paired gates found no candidate with '
                          'a repeatable gain that satisfied the reference and image-blind safeguards.')
                r10.lock_identity(checked(objective), task, lock_path.parent,
                                  reference_score=checked(config['reference_score']), reference_reason=reason,
                                  t11_reference=t11)

        identity = bind(lock_path)
        lock = read(checked(identity))
        require(lock['objective'] == objective and lock['task'] == task and lock['status'] == 'locked',
                'The R10 lock belongs to another task or objective')
        selection = lock['identity_kind']
        if selection == 'frozen_reference':
            checked(lock['selection'])
            return status('confirmation_complete', identity=identity, score=lock['selection'], bank=None,
                          selection_kind=selection, selection_reason=lock['selection_reason'],
                          scientific_acceptance=lock['R10_reference_acceptance_thresholds_met'],
                          input_vs_circuit_diagnostic_needed=True)

        waves = sorted(lock_path.parent.glob('*/preparation_index.json'))
        reservations = sorted(lock_path.parent.glob('*/reservation.json'))
        require({path.parent for path in waves} == {path.parent for path in reservations},
                'An interrupted R10 preparation needs local review before another reservation')
        reserved = {rep for path in waves for rep in read(path)['repeat_ids']}
        remaining = set(r10.REMAINING)-reserved
        if remaining and launch:
            with state_lock(ALLOCATION_LOCK):
                owners = available_accounts(accounts, 3)
                if owners and next_repeat_stamp_free(len(owners)):
                    wave = lock_path.parent/f'wave_{len(waves)+1:02d}'
                    waves.append(checked(r10.prepare_wave(lock_path, wave, owners)))
                    reserve_repeat_accounts(waves[-1])
                    reserved = {rep for path in waves for rep in read(path)['repeat_ids']}
                    remaining = set(r10.REMAINING)-reserved
        if not waves:
            return status('waiting_for_R10_capacity', identity=identity, unprepared_repeat_ids=sorted(remaining))
        progress = shard_progress(waves, output/'R10_tracking', api_python, launch, [])
        if any(row['controller_phase'] in REVIEW_PHASES for row in progress):
            return status('needs_local_review', tier=10, identity=identity, shards=progress)
        if remaining or not all(row['ready'] for row in progress):
            return status('waiting_for_R10', identity=identity, shards=progress, unprepared_repeat_ids=sorted(remaining))
        result = collect_ready(waves, output/'R10_result', numerical, objective, task, 10)
        if result is None:
            return status('waiting_for_R10', identity=identity, shards=progress, unprepared_repeat_ids=[])
        result_ref, report = result
        if report['status'] != 'R10_paired_scored':
            return status('needs_local_review', tier=10, identity=identity, report=result_ref, shards=report['shards'])
        return status('confirmation_complete', identity=identity, score=report['score'], bank=report['bank'],
                      selection_kind=selection, selection_reason='Best eligible pooled paired R3 cost',
                      scientific_acceptance=report['pooled_fit_accepted'])
