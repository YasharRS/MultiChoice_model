"""Advance continuous Wang search through independently paired native repeat tiers."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from tools import collect_final_wang_candidates as native_r1
from tools import control_final_wang_feedback as feedback
from tools import final_wang_notebook_confirm as paired
from tools import score_final_wang_additive_dt as scorer
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read


SCHEMA = 'final_wang_continuous_confirmation_v1'
FINAL_ENDPOINTS = frozenset(scorer.fixed.ERROR_KEYS)
checked, require = paired.checked, paired.require


def key(parameters):
    body = json.dumps(parameters, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(body.encode('ascii')).hexdigest()


def case_name(parameters):
    return f'circuit-{key(parameters)[:24]}'


def all_endpoints_within_margins(score):
    margins = score['endpoints_within_pooled_human_margins']
    require(set(margins) == FINAL_ENDPOINTS, 'A confirmation must retain all four registered endpoint margins')
    return all(value is True for value in margins.values())


def known_R3(receipts, task, objective):
    resolved = set()
    for receipt in receipts:
        review = read(checked(receipt))
        require(review['status'] == 'R3_reviewed_paired_full_corpus'
                and review['contributed_to_R1_BO'] is False,
                'Expected a sealed paired full-corpus R3 review')
        score = review['pooled_score']
        require(score['task'] == task and score['registration'] == objective and score['repeats'] == 3,
                'Archived R3 belongs to another objective or task')
        resolved.add(key(feedback.measurement_circuit(score)))
    return resolved


def nominate(receipts, resolved, guide, task, objective):
    observed = []
    for receipt in receipts:
        score = read(checked(receipt))
        if score['status'] != 'scored' or score.get('actual_native_objective') is not True:
            continue
        physical = feedback.measurement_circuit(score)
        if key(physical) in resolved:
            continue
        bank = read(checked(score['bank']))
        if bank.get('schema') != native_r1.BANK_SCHEMA or bank.get('terminal_status') != 'COMPLETE':
            continue
        feedback.validate_return(score, objective, task)
        observed.append((receipt, score))
    shortlist = feedback.rank_for_R3(observed, guide)
    candidates = [row for row in shortlist if row['promote_to_R3']]
    return candidates[0] if candidates else None


def review_evidence(reference, report, tier, parameters):
    if report['status'] == f'R{tier}_paired_scored':
        receipt = report['score']
        score = read(checked(receipt))
        if tier == 3:
            require(score['eligible_to_lock'] == report['eligible_to_lock'] and score['bank'] == report['bank'],
                    'The paired R3 review and collector disagree')
            pooled = score['pooled_score']
            passes = score['eligible_to_lock'] is True and all_endpoints_within_margins(pooled)
            status = ('R3_ready_for_R10' if passes else 'R3_outside_human_margins'
                      if score['eligible_to_lock'] else 'R3_rejected_by_paired_gates')
        else:
            pooled = score
            require(score['pooled_fit_accepted'] == report['pooled_fit_accepted'],
                    'The paired R10 score and collector disagree')
            guards = pooled['matched_reference_choice_guards']
            gains = pooled['joint_better_than']
            require(set(guards) == set(feedback.CHOICE_GUARDS) and set(gains) == {'reference', 'no_image'},
                    'A final R10 score must retain all native choice safeguards and both controls')
            passes = (pooled['actual_native_objective'] is True and all_endpoints_within_margins(pooled)
                      and all(value is True for value in (*guards.values(), *gains.values())))
            require(passes == report['pooled_fit_accepted'],
                    'R10 acceptance must match the registered margins, choice safeguards and controls')
            status = 'R10_pooled_fit_accepted' if passes else 'R10_rejected_by_final_gates'
        require(pooled['registration'] == report['objective'] and pooled['task'] == report['task']
                and pooled['repeats'] == tier and feedback.measurement_circuit(pooled) == parameters,
                'The paired score changed task, objective, repeat tier or physical identity')
    elif any(row.get('eligible') is False and row['status'] == 'verified' for row in report['shards']):
        receipt = reference
        status = f'R{tier}_native_controls_failed'
    else:
        return None
    return dict(task=report['task'], tier=tier, parameters=parameters, status=status, receipt=receipt,
                confirmation=reference)


def saved_evidence(path, parameters, tier, task, objective):
    evidence = read(path)
    reference = evidence['confirmation']
    report = read(checked(reference))
    require(report['task'] == task and report['objective'] == objective and report['tier'] == tier,
            'Recorded confirmation changed task, objective or repeat tier')
    require(review_evidence(reference, report, tier, parameters) == evidence,
            'Recorded confirmation verdict does not reproduce from verified evidence')
    return evidence


def _advance(*, root, objective, task, scores, archived_r3, guide, accounts, api_python, numerical,
             t11, launch, history):
    cases = sorted(path for path in root.glob('circuit-*') if path.is_dir())
    resolved = known_R3(archived_r3, task, objective)
    evidence = []
    busy = set()

    def status(phase, **extra):
        return dict(status=phase, busy_accounts=sorted(busy), new_evidence=evidence, **extra)

    def finish_tier(case, parameters, tier, indices, remaining=()):
        work = case/f'R{tier}_tracking'
        work.mkdir(exist_ok=True)
        progress = paired.shard_progress(indices, work, api_python, launch, [])
        busy.update(row['account'] for row in progress if not row['ready'])
        if any(row['controller_phase'] in paired.REVIEW_PHASES for row in progress):
            return status('requires_exact_confirmation_reconciliation', tier=tier, shards=progress)
        if remaining or not all(row['ready'] for row in progress):
            return status(f'waiting_for_R{tier}', shards=progress, unprepared_repeat_ids=sorted(remaining))
        result = paired.collect_ready(indices, work/'result', numerical, objective, task, tier)
        if result is None:
            return status(f'waiting_for_R{tier}_verification', shards=progress)
        verdict = review_evidence(*result, tier, parameters)
        if verdict is None:
            return status('requires_exact_confirmation_reconciliation', tier=tier,
                          report=result[0], shards=result[1]['shards'])
        write_json(case/f'R{tier}_outcome.json', verdict)
        evidence.append(verdict)
        return None

    for case in cases:
        nomination = read(case/'nomination.json')
        promotion, = nomination['R3_shortlist']
        parameters = promotion['parameters']
        require(nomination['task'] == task and nomination['objective'] == objective
                and case.name == case_name(parameters), 'Confirmation case changed identity')
        index = case/'R3'/'preparation_index.json'
        if not index.is_file():
            return status('requires_exact_confirmation_reconciliation', tier=3, nomination=bind(case/'nomination.json'))
        r3_path = case/'R3_outcome.json'
        if not r3_path.is_file():
            waiting = finish_tier(case, parameters, 3, [index])
            if waiting:
                return waiting
        else:
            evidence.append(saved_evidence(r3_path, parameters, 3, task, objective))
        r3_result = evidence[-1]
        require(r3_result['task'] == task and r3_result['tier'] == 3 and r3_result['parameters'] == parameters,
                'Recorded R3 outcome changed identity')
        checked(r3_result['receipt'])
        checked(r3_result['confirmation'])
        resolved.add(key(parameters))
        if r3_result['status'] != 'R3_ready_for_R10':
            continue
        r10_path = case/'R10_outcome.json'
        if r10_path.is_file():
            r10_result = saved_evidence(r10_path, parameters, 10, task, objective)
            evidence.append(r10_result)
        else:
            lock_path = case/'R10'/paired.r10.LOCK_NAME
            if not lock_path.is_file():
                if not launch:
                    return status('R3_ready_for_R10', review=r3_result['receipt'])
                paired.r10.lock_identity(checked(objective), task, lock_path.parent,
                                         r3_review=checked(r3_result['receipt']), t11_reference=t11)
            waves = sorted(lock_path.parent.glob('*/preparation_index.json'))
            reservations = sorted(lock_path.parent.glob('*/reservation.json'))
            require({p.parent for p in waves} == {p.parent for p in reservations},
                    'A partly prepared R10 wave requires exact reconciliation')
            remaining = set(paired.r10.REMAINING) - {rep for path in waves for rep in read(path)['repeat_ids']}
            if remaining and launch:
                with state_lock(paired.ALLOCATION_LOCK):
                    owners = paired.available_accounts(accounts, min(3, len(remaining)))
                    if owners and paired.next_repeat_stamp_free(len(owners)):
                        wave = lock_path.parent/f'wave_{len(waves)+1:02d}'
                        index_path = checked(paired.r10.prepare_wave(lock_path, wave, owners))
                        paired.reserve_repeat_accounts(index_path)
                        waves.append(index_path)
                        remaining.difference_update(read(index_path)['repeat_ids'])
            if not waves:
                return status('waiting_for_R10_capacity', identity=bind(lock_path),
                              unprepared_repeat_ids=sorted(remaining))
            waiting = finish_tier(case, parameters, 10, waves, remaining)
            if waiting:
                return waiting
            r10_result = evidence[-1]
        if r10_result['status'] == 'R10_pooled_fit_accepted':
            return status('R10_pooled_fit_accepted', scientific_acceptance=True, score=r10_result['receipt'])

    promotion = nominate(scores, resolved, guide, task, objective)
    if promotion is None:
        return status('awaiting_new_R1_evidence')
    if not launch:
        return status('R1_nomination_available', nomination=promotion)
    limit = 2 if task == '3class' else 1
    with state_lock(paired.ALLOCATION_LOCK):
        owners = paired.available_accounts(accounts, limit)
        if len(owners) != limit or not paired.next_repeat_stamp_free(limit):
            return status('waiting_for_R3_capacity', nomination=promotion)
        case = root/case_name(promotion['parameters'])
        case.mkdir()
        if history is None:
            history_path = case/'nomination_history.json'
            write_json(history_path, dict(objective_registration=objective, tasks={task: dict(
                screened_R1_scores=[promotion['score']], measurements=[dict(
                    score=promotion['score'], parameters=promotion['parameters'], repeat_ids=[0])])}))
            history = bind(history_path)
        nomination_path = case/'nomination.json'
        write_json(nomination_path, dict(status='R1_feedback_reviewed', archive_replay=False, task=task,
                   objective=objective, R3_shortlist=[promotion], history_after=history, source=bind(__file__)))
        index = checked(paired.r3.prepare(nomination_path, case/'R3', owners, t11_reference=t11))
        paired.reserve_repeat_accounts(index)
    waiting = finish_tier(case, promotion['parameters'], 3, [index])
    return waiting or status('R3_verified', nomination=promotion)


def advance(*, task, objective, state_root, score_receipts, archived_r3, variability, accounts,
            api_python, numerical, t11_reference=None, launch=False, history=None):
    """Track one unresolved confirmation per task, then rank fresh measured R1 circuits."""
    root = Path(state_root).resolve()
    require(task in ('3class', '4class') and root.is_relative_to(paired.r3.repeats.WORK.resolve()),
            'Use one task and a confirmation directory under research work')
    checked(objective)
    if history is not None:
        checked(history)
    if isinstance(t11_reference, dict):
        t11_reference = checked(t11_reference)
    require(task == '3class' or t11_reference is None, 'W0 uses its own locked matched reference')
    if launch and task == '3class':
        require(t11_reference is not None, 't11 confirmation requires the exact reference certificate')
    guide = None
    if variability is not None:
        record = read(checked(variability))
        require(record['schema'] == feedback.VARIABILITY_SCHEMA and record['registration'] == objective,
                'Reference repeat guide belongs to another objective')
        guide = record['tasks'][task].get('absolute_difference_guide')
    with state_lock(root):
        root.mkdir(exist_ok=True)
        status_path = root/'status.json'
        if status_path.is_file():
            previous = read(status_path)
            require(previous['schema'] == SCHEMA and previous['task'] == task and previous['objective'] == objective,
                    'Confirmation directory belongs to a different task or objective')
        result = _advance(root=root, objective=objective, task=task, scores=score_receipts, archived_r3=archived_r3,
                          guide=guide, accounts=accounts, api_python=api_python, numerical=numerical,
                          t11=t11_reference, launch=launch, history=history)
        result.update(schema=SCHEMA, task=task, objective=objective,
                      updated_at=datetime.now(timezone.utc).isoformat())
        write_json(status_path, result)
    return result
