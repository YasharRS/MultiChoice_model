"""Checkpointed, measured Wang optimization for a private hosted notebook.

The adapter evaluates one exact physical circuit and a complete repeat tier.
It owns native execution, control checks, exact per-repeat caching, reference
matching and scoring. This module chooses experiments from measured results.
"""

from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from tools.propose_final_wang_fit import (
    CHOICE_GUARDS, EXPANDED, GUARD_TOLERANCE, INITIAL, TASKS,
    candidates, circuit, coordinates, require,
)


SCHEMA = 'final_wang_hosted_optimization_v1'
ENDPOINTS = ('choice_jsd', 'accuracy_mae', 'DT_mean_mae_s', 'C_mean_mae')
OUTCOMES = ('J', *CHOICE_GUARDS)
R1, R3, R10 = (0,), (0, 1, 2), tuple(range(10))


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return sha256(encoded).hexdigest()


def write(path, payload):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _score_vector(score):
    deltas = score['guard_deltas']
    require(set(deltas) == set(CHOICE_GUARDS)
            and all(math.isfinite(value) for value in (score['J'], *deltas.values())),
            'A proposed training score must contain one measured objective and all registered guards')
    return [-score['J'], *(deltas[key] for key in CHOICE_GUARDS)]


def _valid(score):
    return (score['complete_coverage'] is True and score['actual_native_objective'] is True
            and score['native_controls_eligible'] is True)


def _normalize(result, parameters, tier, task, *, reference=False):
    require(isinstance(result, dict) and result.get('parameters') == parameters
            and tuple(result['repeat_ids']) == tier and result['task'] == task,
            'Native result belongs to a different circuit, task or repeat tier')
    require(all(type(result[name]) is bool for name in (
        'complete_coverage', 'actual_native_objective', 'native_controls_eligible')),
        'An exact native result needs explicit coverage, objective and control outcomes')
    if result['actual_native_objective']:
        require(result['complete_coverage'] and result['native_controls_eligible'],
                'An incomplete or native-control-failed result cannot score')
    if not _valid(result):
        require(not reference and result.get('J') is None,
                'A frozen reference must be complete and an invalid candidate cannot carry a cost')
        return result
    _score_vector(result)
    require(result['repeats'] == len(tier) and result['native_paths'] == 180*int(task[0])*len(tier),
            'Verified repeat tier must cover every original image')
    guards = result['matched_reference_choice_guards']
    gains = result['joint_better_than']
    boundaries = result['endpoints_within_pooled_human_margins']
    require(guards == {name: result['guard_deltas'][name] <= GUARD_TOLERANCE for name in CHOICE_GUARDS}
            and set(gains) == {'reference', 'no_image'} and all(type(x) is bool for x in gains.values())
            and set(boundaries) == set(ENDPOINTS) and all(type(x) is bool for x in boundaries.values()),
            'A measured report must retain every choice guard and behavioral endpoint')
    ref_J, blind_J = (result[key] for key in ('reference_J', 'no_image_J'))
    require(math.isfinite(ref_J) and math.isfinite(blind_J)
            and gains == {'reference': result['J'] < ref_J-GUARD_TOLERANCE,
                          'no_image': result['J'] < blind_J-GUARD_TOLERANCE},
            'Score comparisons must match the reported exact reference and image-blind losses')
    if reference:
        require(result['J'] == ref_J and all(delta == 0 for delta in result['guard_deltas'].values()),
                'Required exact reference identity does not match reference score')
    if tier == R3 and not reference:
        deltas = result['per_repeat_J_delta']
        require(len(deltas) == 3 and all(value is None or math.isfinite(value) for value in deltas),
                'R3 selection needs all three paired differences')
    return result


def _eligible(score):
    return (_valid(score) and all(score['matched_reference_choice_guards'].values())
            and all(score['joint_better_than'].values()))


def _has_margin_gain(score):
    return all(score['endpoints_within_pooled_human_margins'].values())


def _rank(records, guide):
    def rank(record):
        score = record['score']
        delta = score['J']-score['reference_J']
        guards = score['guard_deltas']
        worse = sum(value > GUARD_TOLERANCE for value in guards.values())
        return (not _eligible(score), delta, worse, digest(record['parameters']))

    result = []
    for record in records:
        score = record['score']
        if not _valid(score):
            continue
        delta = dict(score['guard_deltas'], J=score['J']-score['reference_J'])
        if guide is None:
            near = any(delta[name] < -GUARD_TOLERANCE for name in ('J','choice_jsd','accuracy_mae'))
        else:
            near = not any(guide[name] > GUARD_TOLERANCE and delta[name] > guide[name]+GUARD_TOLERANCE
                           for name in OUTCOMES)
        if near:
            result.append(record)
    return sorted(result, key=rank)


def _propose(initial, state, center, *, expanded, count, seed):
    bounds = EXPANDED if expanded else INITIAL
    current = coordinates(center, center, bounds)
    model_center = coordinates(center, center, EXPANDED)
    require(current is not None and model_center is not None, 'Center lies outside registered physical bounds')
    points, scores, measured, banned = [], [], set(), [current]
    for reservation in state.get('reservations', []):
        physical = coordinates(reservation, center, bounds)
        if physical is not None:
            banned.append(physical)
    live = [row for wave in state['waves'] for row in wave['records']]
    for row in (*initial, *live):
        settings = circuit(row['parameters']).to_dict()
        physical = coordinates(settings, center, bounds)
        if physical is not None:
            banned.append(physical)
        model = coordinates(settings, center, EXPANDED)
        if model is not None and (row in initial or _valid(row['score'])):
            key = digest(settings)
            require(key not in measured, 'Duplicate measurement in hosted optimization history')
            measured.add(key)
            points.append(model)
            scores.append(_score_vector(row['score']))
    require(bool(points) and any(np.array_equal(row, model_center) for row in points),
            'Center needs an exact previously measured R1 objective')
    selected, method, warnings = candidates(np.asarray(points), np.asarray(scores), np.asarray(banned),
                                             current, model_center, count, seed, expanded)
    rows = []
    for point in selected:
        update = {name: float(low+x*(high-low)) for x, (name, (low, high)) in zip(point, bounds.items(), strict=True)}
        rows.append(replace(circuit(center), **update).to_dict())
    previous = {digest(setting['parameters']) for setting in (*initial, *live)}
    previous.update(digest(setting) for setting in state.get('reservations', []))
    require(len({digest(row) for row in rows}) == count and all(digest(row) not in previous for row in rows),
            'Bayesian proposal emitted a previously attempted physical circuit')
    return rows, method, warnings


def _evaluation_path(state, work, parameters, tier, reference):
    key = digest(dict(incarnation=state['incarnation'], parameters=parameters, repeats=tier, reference=reference))
    return work/'evaluations'/f'{key}.json'


def _evaluate(state, work, evaluate, parameters, tier, task, before_evaluate, *, reference=False):
    endpoint = _evaluation_path(state, work, parameters, tier, reference)
    if endpoint.is_file():
        return _normalize(read(endpoint), parameters, tier, task, reference=reference)
    if before_evaluate is not None:
        before_evaluate(parameters, tier)
    # The selected identity is already in the append-only checkpoint. A killed
    # GPU worker resumes this exact attempt and its adapter's per-repeat cache.
    report = _normalize(evaluate(parameters, tier), parameters, tier, task, reference=reference)
    write(endpoint, report)
    return report


def _wave(state, checkpoint, initial, center, number, expanded, count, evaluate, before_evaluate):
    task = state['task']
    if len(state['waves']) == number:
        seed = 20261116+10*int(task[0])+number+1
        points, method, warnings = _propose(initial, state, center, expanded=expanded, count=count, seed=seed)
        state['waves'].append(dict(number=number+1, expanded=expanded, proposals=points,
                                   proposer=method, warnings=warnings, records=[]))
        write(checkpoint, state)
    wave = state['waves'][number]
    require(wave['number'] == number+1 and wave['expanded'] == expanded and len(wave['proposals']) == count,
            'Saved parameter wave differs from this protocol')
    for point, row in zip(wave['proposals'], wave['records']):
        proof = _evaluation_path(state, checkpoint.parent, point, R1, False)
        require(row['parameters'] == point and read(proof) == row['score'],
                'Saved measured R1 differs from its exact evaluation cache')
        _normalize(row['score'], point, R1, task)
    for point in wave['proposals'][len(wave['records']):]:
        score = _evaluate(state, checkpoint.parent, evaluate, point, R1, task, before_evaluate)
        wave['records'].append(dict(parameters=point, score=score))
        write(checkpoint, state)
    return wave['records']


def _confirm(state, checkpoint, ranked, evaluate, before_evaluate, limit):
    task = state['task']
    for row in state['R3']:
        point = row['parameters']
        proof = _evaluation_path(state, checkpoint.parent, point, R3, False)
        require(read(proof) == row['score'], 'Saved R3 differs from its exact evaluation cache')
        _normalize(row['score'], point, R3, task)
    completed = {digest(item['parameters']) for item in state['R3']}
    budget = max(0,limit-len(state['R3']))
    for record in [item for item in ranked if digest(item['parameters']) not in completed][:budget]:
        point = record['parameters']
        report = _evaluate(state, checkpoint.parent, evaluate, point, R3, task, before_evaluate)
        wins = (sum(value is not None and value < -GUARD_TOLERANCE for value in report['per_repeat_J_delta'])
                if _valid(report) else 0)
        state['R3'].append(dict(parameters=point, score=report, improved_pairs=wins,
                                eligible_to_lock=bool(wins>=2 and _eligible(report))))
        write(checkpoint, state)


def _best_paired(state):
    accepted = [row for row in state['R3'] if row['eligible_to_lock']]
    if accepted:
        return min(accepted, key=lambda row: (not _has_margin_gain(row['score']),
                                               row['score']['J'], digest(row['parameters'])))
    return None


def run(*, task, incarnation, initial_center, initial_measurements, evaluate, work, max_R1=6,
        shortlist_limit=2, guide=None, baseline_R10=None, initial_waves=2, wave_size=3,
        allow_expansion=True, before_evaluate=None, reservations=()):
    """Run or resume one exact task and return a verified final selection receipt.

    The three admissible adapter requests are (0,), (0, 1, 2) and range(10).
    If a Kaggle session stops, seed a fresh writable directory with the saved
    checkpoint and exact adapter caches. The same incarnation resumes them.
    """
    require(task in TASKS and isinstance(incarnation, str) and bool(incarnation)
            and type(initial_waves) is int and 1 <= initial_waves <= 2
            and type(wave_size) is int and 1 <= wave_size <= 3
            and type(max_R1) is int and initial_waves <= max_R1 <= initial_waves*wave_size
            and type(shortlist_limit) is int and 1 <= shortlist_limit <= 2
            and type(allow_expansion) is bool, 'Use the registered bounded initial and confirmation protocol')
    initial_center = circuit(initial_center).to_dict()
    reservations = [circuit(row).to_dict() for row in reservations]
    seeds = list(initial_measurements)
    require(any(record['parameters'] == initial_center for record in seeds),
            'Verified R1 reference is required before a Bayesian search')
    for record in seeds:
        circuit(record['parameters'])
        _score_vector(record['score'])
    if guide is not None:
        require(set(guide) == set(OUTCOMES) and all(math.isfinite(x) and x >= 0 for x in guide.values()),
                'Use only a registered exact task repeat-variability guide')
    if baseline_R10 is not None:
        _normalize(baseline_R10, initial_center, R10, task, reference=True)
    study = dict(task=task, incarnation=incarnation, initial_center=initial_center, initial_measurements=seeds,
                 max_R1=max_R1, shortlist_limit=shortlist_limit, guide=guide,
                 initial_waves=initial_waves, wave_size=wave_size, allow_expansion=allow_expansion,
                 baseline_R10=baseline_R10, reservations=reservations)
    specification = digest(study)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    (work/'evaluations').mkdir(exist_ok=True)
    checkpoint = work/'checkpoint.json'
    if checkpoint.exists():
        state = read(checkpoint)
        require(state['schema'] == SCHEMA and state['specification'] == specification,
                'Existing checkpoint belongs to a different hosted Wang study')
        if state.get('final') is not None:
            if not (work/'final_result.json').is_file():
                write(work/'final_result.json', state['final'])
            require(read(work/'final_result.json') == state['final'], 'Frozen final report differs from checkpoint')
            return state['final']
    else:
        state = dict(schema=SCHEMA, task=task, incarnation=incarnation, specification=specification,
                     waves=[], R3=[], selection=None, reservations=reservations)
        write(checkpoint, state)

    four_parameter_records = []
    remaining = max_R1
    for index in range(initial_waves):
        count = min(wave_size, remaining - (initial_waves-index-1))
        four_parameter_records.extend(_wave(state, checkpoint, seeds, initial_center, index, False,
                                            count, evaluate, before_evaluate))
        remaining -= count
    _confirm(state, checkpoint, _rank(four_parameter_records, guide), evaluate, before_evaluate,
             shortlist_limit)
    best = _best_paired(state)
    if allow_expansion and best is not None and (len(state['waves']) > initial_waves or not _has_margin_gain(best['score'])):
        if len(state['waves']) > initial_waves:
            center = state['expansion_center']
        else:
            center = best['parameters']
            state['expansion_center'] = center
            write(checkpoint, state)
        expanded_records = _wave(state, checkpoint, seeds, center, initial_waves, True, wave_size,
                                 evaluate, before_evaluate)
        _confirm(state, checkpoint, _rank(expanded_records, guide), evaluate, before_evaluate,
                 2*shortlist_limit)
        best = _best_paired(state)

    selection = dict(kind='paired_R3_candidate' if best else 'frozen_reference',
                     parameters=best['parameters'] if best else initial_center)
    if state['selection'] is None:
        state['selection'] = selection
        write(checkpoint, state)
    require(selection == state['selection'], 'The locked final identity may not change across resumes')
    if baseline_R10 is None:
        baseline_R10 = _evaluate(state, work, evaluate, initial_center, R10, task, before_evaluate, reference=True)
    score = (baseline_R10 if selection['kind'] == 'frozen_reference' else
             _evaluate(state, work, evaluate, selection['parameters'], R10, task, before_evaluate))
    if selection['kind'] == 'frozen_reference':
        accepted = bool(score['joint_better_than']['no_image'] and _has_margin_gain(score))
        recommended = 'frozen_reference'
        reason = 'No paired R3 candidate met the repeated improvement and choice safeguards'
    else:
        accepted = bool(_eligible(score) and _has_margin_gain(score))
        recommended = 'locked_candidate' if _eligible(score) else 'frozen_reference'
        reason = ('Paired R10 reproduced the candidate gain under choice safeguards' if _eligible(score)
                  else 'The locked candidate did not reproduce its paired R3 gain under R10 safeguards')
    result = dict(schema=SCHEMA, task=task, incarnation=incarnation, selection=selection,
                  recommended=recommended, status='accepted' if accepted else 'best_measured_thresholds_not_met',
                  accepted=accepted, locked_R10_report=score, reference_R10_report=baseline_R10,
                  recommendation_reason=reason, archived_R1_count=len(seeds),
                  archived_R1_sha256=digest(seeds),
                  next_diagnostic=('measure_rival_evidence_at_inputs_and_inside_circuit'
                                   if best is None and initial_waves == 2 else None),
                  R1_waves=state['waves'], R3=state['R3'], fit_scope='descriptive_same_human_cohort',
                  RT_scored=False, used_raw_human_data=False)
    state['final'] = result
    write(checkpoint, state)
    write(work/'final_result.json', result)
    return result
