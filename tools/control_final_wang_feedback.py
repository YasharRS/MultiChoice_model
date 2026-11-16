"""Feed measured, full-corpus R1 costs back to BoTorch and plan paired R3 checks locally."""

from argparse import ArgumentParser
from copy import deepcopy
from itertools import combinations
from pathlib import Path
import json
import math

import numpy as np

from tools.propose_final_wang_fit import (
    CHOICE_GUARDS, GUARD_TOLERANCE, SCHEMA, bind, checked, circuit, find_requests,
    measurement_circuit, read, require, save,
)


VARIABILITY_SCHEMA = 'final_wang_R1_reference_repeat_variability_v1'
OUTCOMES = ('J', *CHOICE_GUARDS)


def native_repeat_scale(metrics):
    """A screening guide from reference-only native variation, not a candidate CI."""
    require(len(metrics) >= 3, 'Need at least three verified native reference repeats')
    return {name: float(np.quantile([abs(a[name]-b[name]) for a,b in combinations(metrics,2)], .90))
            for name in OUTCOMES}


def read_t11_certificate(path):
    receipt = bind(path)
    certificate = checked(receipt)
    tier = certificate['repeats_per_image']
    schemas = {3: 'verified_exact_t11_paired_reference_slice_v1',
               10: 'verified_exact_t11_full_confidence_R10_v1'}
    require(tier in schemas and certificate['schema'] == schemas[tier]
            and certificate['status'] == 'verified' and certificate['images'] == 540
            and certificate['native_paths'] == 540*tier
            and certificate['identical_frozen_input_schedules'] is True,
            'An independently verified paired t11 reference certificate is required')
    return receipt, certificate


def calibration_for_screening(registration, output, t11_reference=None):
    from tools import score_final_wang_additive_dt as scorer
    from tools.score_final_wang_fit import reference_rows

    ref, lock, previous, pooled = scorer.open_lock(registration)
    def describe(task, repeats, supplement=None):
        spec, ids, human, margins = scorer.fixed.pooled_spec(pooled, task)
        reference = reference_rows(spec, ids, task, repeats, supplement)
        measurements = []
        for rep in range(repeats):
            paths = {k:r for k,r in reference.items() if k[1] == rep}
            arm = scorer.native_arm(human, paths, previous['tasks'][task]['calibration'],
                                    lock['tasks'][task]['DT']['offset_s'], margins)
            require(arm['objective'] is not None, 'Reference repetition lacks a valid complete objective')
            measurements.append(dict(J=arm['objective']['J'], **{k:arm['metrics'][k] for k in CHOICE_GUARDS}))
        return dict(status='verified_reference_only_guide', repeat_ids=list(range(repeats)),
                    reference_endpoints=supplement or spec['archived_baseline'],
                    absolute_difference_guide=native_repeat_scale(measurements), repeats=measurements)

    tasks = {'3class': {'status': 'unavailable_no_complete_matched_reference_bank'}, '4class': describe('4class', 10)}
    if t11_reference:
        certificate_ref, certificate = read_t11_certificate(t11_reference)
        tasks['3class'] = describe('3class', certificate['repeats_per_image'], certificate['endpoints'])
        tasks['3class']['reference_certificate'] = certificate_ref
    return save(output,dict(schema=VARIABILITY_SCHEMA,registration=ref,
        reference_endpoints=tasks['4class']['reference_endpoints'],probability=.90,
        description='90th percentile of absolute pairwise differences across archived native R1 reference repeats. '
                    'A provisional R1 screening guide only. A zero guide cannot establish a noise threshold. '
                    'Final safeguards are unchanged.',
        tasks=tasks))


def score_t11_reference(registration, t11_reference, output):
    """Apply the frozen objective to the independently preserved t11 reference."""
    from tools import score_final_wang_additive_dt as scorer
    from tools.score_final_wang_fit import reference_rows

    objective, lock, previous, pooled = scorer.open_lock(registration)
    source, certificate = read_t11_certificate(t11_reference)
    task = '3class'
    tier = certificate['repeats_per_image']
    spec, ids, human, margins = scorer.fixed.pooled_spec(pooled, task)
    rows = reference_rows(spec, ids, task, tier, certificate['endpoints'])
    offset = lock['tasks'][task]['DT']['offset_s']
    reference = scorer.native_arm(human, rows, previous['tasks'][task]['calibration'], offset, margins)
    control = scorer.fixed.no_image(human, margins)
    limits = {name: reference['metrics'][name] is not None and
              reference['metrics'][name] <= margins[key] + GUARD_TOLERANCE
              for name, key in scorer.fixed.ERROR_KEYS.items()}
    actual = reference['objective'] is not None
    better = bool(actual and control['objective'] is not None
                  and reference['objective']['J'] < control['objective']['J'] - GUARD_TOLERANCE)
    return save(output, dict(status='scored_reference' if actual else 'invalid_reference_cost',
        task=task, repeats=tier, registration=objective, reference_certificate=source, scope=scorer.fixed.old.SCOPE,
        J=reference['objective']['J'] if actual else None, arms=dict(reference=reference, no_image=control),
        margins=margins, DT_offset_s=offset, original_observations=len(human.rows),
        endpoints_within_pooled_human_margins=limits, joint_better_than_no_image=better,
        complete_coverage=True, observer_refits=0, RT_scored=False, reference_acceptance_thresholds_met=bool(
            tier == 10 and actual and better and all(limits.values())), goal_complete=False))


def summarize(score):
    a = score['arms']['candidate']['objective']['J']
    b = score['arms']['reference']['objective']['J']
    deltas = score['guard_deltas']
    require(score['J'] == a and set(deltas) == set(CHOICE_GUARDS)
            and all(math.isfinite(v) for v in (a,b,*deltas.values())), 'Invalid measured R1 score or guard')
    return {'J':a-b, **deltas}


def rank_for_R3(observed, guide, *, verified_rejections=()):
    """Decide whether a complete R1 result deserves a matched repeat extension."""
    if guide is not None:
        require(set(guide) == set(OUTCOMES) and all(math.isfinite(x) and x >= 0 for x in guide.values()),
                'Invalid reference-only variability guide')
    measured = []
    for receipt, score in observed:
        delta = summarize(score)
        feasible = delta['J'] < -GUARD_TOLERANCE and all(delta[k] <= GUARD_TOLERANCE for k in CHOICE_GUARDS)
        exceeds_guide = (guide is not None and any(guide[k] > GUARD_TOLERANCE and delta[k] > guide[k]+GUARD_TOLERANCE
                                                  for k in OUTCOMES))
        promising = delta['J'] < -GUARD_TOLERANCE or any(
            delta[key] < -GUARD_TOLERANCE for key in ('choice_jsd', 'accuracy_mae')
        )
        excluded = exceeds_guide or (guide is None and not promising)
        status = ('measured_R1_improvement' if feasible else 'R1_deterioration_exceeds_reference_guide'
                  if exceeds_guide else 'unresolved_near_R1_boundary' if guide is not None
                  else 'unresolved_no_task_specific_repeat_guide' if promising else 'no_R1_improvement_to_confirm')
        physical = measurement_circuit(score)
        rejection = next((ref for parameters, ref in verified_rejections if parameters == physical), None)
        ranking = (not feasible, delta['J'], sum(delta[k] > GUARD_TOLERANCE for k in CHOICE_GUARDS),receipt['sha256'])
        record = dict(score=receipt,parameters=physical,deltas=delta,status=status,excluded_from_R3_shortlist=excluded)
        if rejection is not None:
            record.update(status='paired_R3_ineligible', excluded_from_R3_shortlist=True, archived_R3_review=rejection)
        measured.append((ranking,record))
    review = [r for _,r in sorted(measured,key=lambda p:p[0])]
    selected = [r for r in review if not r['excluded_from_R3_shortlist']][:2]
    for record in review:
        record['promote_to_R3'] = record in selected
        if record in selected:
            record['additional_repeat_ids'] = [1,2]
    return review


def validate_return(result, reference, task):
    require(result['task'] == task and result['repeats'] == 1 and result['registration'] == reference,
            'Feedback from another task/objective/repeat tier cannot enter this study')
    require('candidate' in result['arms'], 'Reference is registered at initialization, not as a candidate result')
    bank = checked(result['bank'])
    require(bank['status'] == 'verified' and bank['native_controls_eligible'] is True
            and bank['task'] == task and bank['repeats_per_image'] == 1,
            'Feedback requires a complete independently verified R1 bank that passed native controls')
    require(result['complete_coverage'] is True and result['observer_refits'] == 0 and result['RT_scored'] is False,
            'Full-corpus scoring with frozen DT/C calibration required')


def reserve_returned_point(state, physical):
    state['pending'] = [point for point in state.get('pending', []) if point != physical]
    if physical not in state.setdefault('reservations', []):
        state['reservations'].append(physical)


def unavailable_point(bank, task):
    require(bank['status'] in ('verified', 'verified_terminal_technical_failure')
            and bank['native_controls_eligible'] is False and bank['endpoints'] is None,
            'An unavailable result needs an independently verified terminal bank')
    preparation = checked(bank['preparation'])
    manifest = checked(preparation['jobs_manifest'])
    job, = manifest['jobs']
    requests = checked(preparation['requests'])['requests']
    matching = [row for row in requests if row['request_id'] == bank['request_id']]
    require(job['request_id'] == bank['request_id'] and job['job'] == bank['job']
            and job['kernel_slug'] == bank['ref'] and job['task'] == task
            and len(matching) == 1 and matching[0]['task'] == task,
            'Unavailable result does not bind the submitted circuit')
    return circuit(matching[0]['parameters']).to_dict()


def verified_paired_rejections(receipts, objective, task):
    records = []
    for ref in receipts:
        proof = checked(ref)
        score = proof['pooled_score']
        bank = checked(proof['bank'])
        physical = measurement_circuit(score)
        require(proof['status'] == 'R3_reviewed_paired_full_corpus' and proof['eligible_to_lock'] is False
                and score['task'] == task and score['registration'] == objective and score['repeats'] == 3
                and score['complete_coverage'] is True and score['actual_native_objective'] is True
                and bank['status'] == 'verified' and bank['native_controls_eligible'] is True
                and bank['repeats_per_image'] == 3 and bank['task'] == task
                and bank['physical_parameters'] == physical,
                'A completed paired rejection must bind the same objective and physical circuit')
        require(not any(parameters == physical for parameters, _ in records), 'Duplicate paired R3 review')
        records.append((physical, ref))
    return records


def receive(history_path, task, inputs, terminal_banks, variability, output, wave, accounts, *,
            archive_replay=False, paired_rejections=()):
    from tools import score_final_wang_additive_dt as scorer

    history_ref = bind(history_path)
    history = deepcopy(checked(history_ref))
    require(history['schema'] == SCHEMA and task in history['tasks'], 'Expected a full-corpus R1 study history')
    objective = history['objective_registration']
    checked(objective)
    score_args = scorer.open_lock(Path(objective['path']))
    guide_artifact = bind(variability)
    guides = checked(guide_artifact)
    require(guides['schema'] == VARIABILITY_SCHEMA and guides['registration'] == objective,
            'R1 variability belongs to a different fixed objective')
    guide = guides['tasks'][task].get('absolute_difference_guide')
    require(inputs or terminal_banks,'A new native candidate result is required')
    output.mkdir(parents=False,exist_ok=False)
    state = history['tasks'][task]
    rejected = state.get('paired_R3_rejections', []).copy()
    for path in paired_rejections:
        ref = bind(path)
        if ref not in rejected:
            rejected.append(ref)
    verified_rejections = verified_paired_rejections(rejected, objective, task)
    if rejected:
        state['paired_R3_rejections'] = rejected
    returned = list(inputs)
    unusable = []
    released = False
    for bank_path in terminal_banks:
        bank_ref = bind(bank_path)
        bank = checked(bank_ref)
        require(bank['task'] == task, 'Verify the intended task bank')
        if bank['status'] != 'verified' or bank['native_controls_eligible'] is not True:
            physical = unavailable_point(bank, task)
            require(physical in state.get('pending', []), 'Unavailable result was not pending')
            reserve_returned_point(state, physical)
            unusable.append(dict(bank=bank_ref, parameters=physical,
                                 reason='native_outputs_unavailable_or_failed_controls'))
            released = True
            continue
        require(bank['repeats_per_image'] == 1,'R1 feedback requires a single complete repeat')
        name = output / f'candidate_{len(returned):02d}_score.json'
        report = scorer.score(*score_args, task, 1, bank=bank)
        save(name,dict(report,bank=bank_ref))
        returned.append(name)

    observed = {ref['sha256']:ref for ref in state.get('screened_R1_scores', [])}
    new = []
    for path in returned:
        receipt = bind(path)
        result = checked(receipt)
        validate_return(result,objective,task)
        physical = measurement_circuit(result)
        previous = [r for r in state['measurements'] if r['parameters'] == physical]
        if previous:
            require(len(previous) == 1 and previous[0]['score'] == receipt,
                    'A different score already occupies this circuit and tier')
            continue
        require(archive_replay or physical in state.get('pending',[]), 'The measured circuit was not pending')
        # Resolve the physical proposal even if its simulated reports cannot be scored.
        reserve_returned_point(state, physical)
        if result['actual_native_objective'] is not True:
            unusable.append(dict(score=receipt, reason='fixed_observer_has_no_valid_cost'))
            released = True
            continue
        summarize(result)
        state['measurements'].append(dict(parameters=circuit(physical).to_dict(),repeat_ids=[0],score=receipt))
        observed[receipt['sha256']] = receipt
        new.append(receipt)
    state['screened_R1_scores'] = list(observed.values())
    promotion = rank_for_R3([(r,checked(r)) for r in observed.values()],guide,
                            verified_rejections=verified_rejections)
    updated = save(output/'updated_history.json',history)
    next_request = None
    reserved = updated
    if accounts and (new or released):
        next_request = find_requests(Path(updated['path']),task,wave,accounts,output/'next_R1_requests.json')
        state.setdefault('pending',[]).extend(row['parameters'] for row in checked(next_request)['requests'])
        reserved = save(output/'next_reserved_history.json',history)
    return save(output/'feedback.json',dict(status='R1_feedback_reviewed',task=task,history_before=history_ref,
        history_after=updated,objective=objective,repeat_variability=guide_artifact,archive_replay=archive_replay,
        newly_received_real_costs=new,unusable_results=unusable,R3_shortlist=promotion,
        R3_plan_state=('needs_paired_reference_repeats_1_2' if guide is None else 'paired_reference_repeats_1_2_available'),
        next_R1_requests=next_request,next_history_with_reserved_requests=reserved,remote_submissions=0))


def review_R3(registration, bank_path, output):
    """Evaluate the R3 confirmation separately from the search's R1 measurements."""
    from tools import score_final_wang_additive_dt as scorer

    score_args = scorer.open_lock(registration)
    _, lock, previous, pooled = score_args
    bank_ref = bind(bank_path)
    bank = checked(bank_ref)
    task = bank['task']
    report = scorer.score(*score_args,task,3,bank=bank)
    spec, ids, human, margins = scorer.fixed.pooled_spec(pooled,task)
    native = scorer.fixed.old
    reference = native.reference_rows(spec,ids,task,3,bank.get('reference_endpoints'))
    candidate = native.validate_native(native.rows(bank['endpoints']),task,ids,spec['matched_conditions'],3)
    confidence = previous['tasks'][task]['calibration']
    offset = lock['tasks'][task]['DT']['offset_s']
    comparisons = []
    for repeat in range(3):
        arms = [scorer.native_arm(human,{k:v for k,v in rows.items() if k[1] == repeat},confidence,offset,margins)
                for rows in (candidate,reference)]
        a,b = (arm['objective'] for arm in arms)
        delta = None if a is None or b is None else float(a['J']-b['J'])
        guards = {k:arms[0]['metrics'][k]-arms[1]['metrics'][k] for k in CHOICE_GUARDS}
        comparisons.append(dict(repeat=repeat,paired_J_delta=delta,paired_guard_deltas=guards))
    improved = sum(row['paired_J_delta'] is not None and row['paired_J_delta'] < -GUARD_TOLERANCE
                   for row in comparisons)
    return save(output,dict(status='R3_reviewed_paired_full_corpus',bank=bank_ref,pooled_score=report,
                            per_repeat_comparisons=comparisons,improved_pairs=improved,
                            eligible_to_lock=report['eligible_for_promotion'] and improved >= 2,
                            contributed_to_R1_BO=False,remote_submissions=0))


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode',required=True)
    calibrate = modes.add_parser('calibrate')
    calibrate.add_argument('--registration',type=Path,required=True)
    calibrate.add_argument('--output',type=Path,required=True)
    calibrate.add_argument('--t11-reference',type=Path)
    reference = modes.add_parser('score-t11-reference')
    reference.add_argument('--registration',type=Path,required=True)
    reference.add_argument('--t11-reference',type=Path,required=True)
    reference.add_argument('--output',type=Path,required=True)
    step = modes.add_parser('step')
    step.add_argument('--history',type=Path,required=True)
    step.add_argument('--task',choices=('3class','4class'),required=True)
    step.add_argument('--score',type=Path,action='append',default=[])
    step.add_argument('--bank',type=Path,action='append',default=[])
    step.add_argument('--archive-replay',action='store_true')
    step.add_argument('--paired-rejection',type=Path,action='append',default=[])
    step.add_argument('--variability',type=Path,required=True)
    step.add_argument('--output',type=Path,required=True)
    step.add_argument('--wave',type=int,choices=(1,2,3),default=1)
    step.add_argument('--account',action='append',default=[])
    r3 = modes.add_parser('review-r3')
    r3.add_argument('--registration',type=Path,required=True)
    r3.add_argument('--bank',type=Path,required=True)
    r3.add_argument('--output',type=Path,required=True)
    args = parser.parse_args(argv)
    if args.mode == 'calibrate':
        out = calibration_for_screening(args.registration,args.output,args.t11_reference)
    elif args.mode == 'score-t11-reference':
        out = score_t11_reference(args.registration,args.t11_reference,args.output)
    elif args.mode == 'review-r3':
        out = review_R3(args.registration,args.bank,args.output)
    else:
        out = receive(args.history,args.task,args.score,args.bank,args.variability,args.output,args.wave,args.account,
                      archive_replay=args.archive_replay,paired_rejections=args.paired_rejection)
    print(json.dumps(out))


if __name__ == '__main__':
    main()
