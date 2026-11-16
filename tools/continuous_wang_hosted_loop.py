"""Sequential full-corpus Wang fitting in one private GPU notebook per task."""

from dataclasses import replace
import math
from pathlib import Path

import numpy as np

from tools import final_wang_kaggle_loop as prior
from tools.continuous_wang_acquisition import acquisition, measured_outputs, nominal_probabilities
from tools.propose_final_wang_fit import (
    EXPANDED, GUARD_TOLERANCE, INITIAL, TASKS, circuit, coordinates, proposal_pool, require,
)


SCHEMA = 'final_wang_hosted_continuous_v1'
R1, R3, R10 = prior.R1, prior.R3, prior.R10


def propose(initial, state, center, nominal_observations, reservations, seed):
    model_center = coordinates(center, center, EXPANDED)
    origin = coordinates(center, center, INITIAL)
    require(model_center is not None and origin is not None, 'The fixed circuit lies outside its registered bounds')
    active_columns = [list(EXPANDED).index(axis) for axis in INITIAL]
    live = [wave['records'][0] for wave in state['waves'] if wave['records']]
    excluded = [origin]
    nominal, measured, outcomes = {}, [], []

    def remember(parameters, passed):
        coordinate = coordinates(parameters, center, EXPANDED)
        if coordinate is not None:
            key = tuple(coordinate)
            require(type(passed) is bool and nominal.get(key, passed) is passed,
                    'Conflicting ordered native control evidence')
            nominal[key] = passed

    for parameters in reservations:
        active = coordinates(parameters, center, INITIAL)
        if active is not None:
            excluded.append(active)
    for row in nominal_observations:
        remember(row['parameters'], row['passed'])
        active = coordinates(row['parameters'], center, INITIAL)
        if active is not None:
            excluded.append(active)
    actual = set()
    for row in (*initial, *live):
        parameters, score = row['parameters'], row['score']
        key = prior.digest(parameters)
        require(key not in actual, 'A physical circuit already has an R1 record')
        actual.add(key)
        active = coordinates(parameters, center, INITIAL)
        if active is not None:
            excluded.append(active)
        seeded = row in initial
        if not seeded and score.get('native_controls_eligible') is True:
            remember(parameters, True)
        elif not seeded and score.get('status') == 'native_control_ineligible':
            remember(parameters, False)
        model = coordinates(parameters, center, EXPANDED)
        if model is not None and (seeded or prior._valid(score)):
            measured.append(model)
            outcomes.append(measured_outputs(score))

    excluded = np.asarray(excluded)
    pool = proposal_pool(len(INITIAL), seed, origin, excluded, False, None)
    require(len(pool), 'No new distinct candidate in the registered physical search')
    full_pool = np.broadcast_to(model_center, (len(pool), len(model_center))).copy()
    full_pool[:, active_columns] = pool
    nominal_p = nominal_probabilities(np.asarray(list(nominal), dtype=float), list(nominal.values()), full_pool)
    diagnostics = []
    values = None
    if len(measured) >= 4 and np.linalg.matrix_rank(np.asarray(measured) - np.mean(measured, axis=0)) >= 3:
        try:
            values, method = acquisition(np.asarray(measured), np.asarray(outcomes), full_pool, [], seed, diagnostics)
            if not np.isfinite(values).all():
                raise ArithmeticError('Nonfinite acquisition scores')
        except (ArithmeticError, RuntimeError, ValueError) as error:
            diagnostics.append(f'Acquisition fallback: {type(error).__name__}')
            values = None
    if values is None:
        nearest = np.linalg.norm(pool[:, None, :] - excluded[None, :, :], axis=-1).min(axis=1)
        values = np.log(nearest)
        method = 'nominal_weighted_sobol_maximin'
    point = pool[int(np.argmax(values + np.log(np.clip(nominal_p, 1e-12, 1))))]
    update = {axis: float(low + x * (high - low))
              for (axis, (low, high)), x in zip(INITIAL.items(), point, strict=True)}
    parameters = replace(circuit(center), **update).to_dict()
    require(prior.digest(parameters) not in actual and parameters not in reservations
            and all(parameters != row['parameters'] for row in nominal_observations),
            'A proposed physical circuit already has measured or reserved evidence')
    return parameters, method, diagnostics


def choose_repeat(row, guide, resolved):
    return (prior.digest(row['parameters']) not in resolved and bool(prior._rank([row], guide)))


def accepted_r10(score):
    return prior._eligible(score) and prior._has_margin_gain(score)


def verify_checkpoint(state, work, task):
    def verify(row, tier):
        parameters = row['parameters']
        proof = prior._evaluation_path(state, work, parameters, tier, False)
        require(prior.read(proof) == row['score'], 'A checkpoint score differs from its exact evaluation')
        prior._normalize(row['score'], parameters, tier, task)

    resolved = {}
    for index, wave in enumerate(state['waves'], start=1):
        require(wave['number'] == index and len(wave['proposals']) == 1 and len(wave['records']) <= 1,
                'A hosted wave must resolve one physical measurement')
        if wave['records']:
            row, = wave['records']
            verify(row, R1)
            key = prior.digest(row['parameters'])
            require(key not in resolved and wave['proposals'] == [row['parameters']], 'R1 proposal history changed')
            resolved[key] = R1
        else:
            require(index == len(state['waves']) and state['pending'] ==
                    dict(parameters=wave['proposals'][0], repeat_ids=list(R1)), 'An unmeasured wave lost its pending trial')
    for tier, rows, prerequisite in ((R3, state['R3'], R1), (R10, state['R10_attempts'], R3)):
        for row in rows:
            verify(row, tier)
            key = prior.digest(row['parameters'])
            require(resolved.get(key) == prerequisite, 'A repeat tier lost its unique measured starter')
            resolved[key] = tier
            if tier == R10:
                require(row['accepted'] == accepted_r10(row['score']), 'A saved R10 decision differs from its evidence')
    finalists = [row for row in state['R10_attempts'] if row['accepted']]
    final = state['final']
    require(len(finalists) == int(final is not None)
            and (final is None or (state['pending'] is None and final['accepted'] is True
                 and final['locked_R10_report'] == finalists[0]['score']
                 and final['selection']['parameters'] == finalists[0]['parameters'])),
            'A completed checkpoint requires exactly one accepted paired R10 identity')


def run(*, task, incarnation, initial_center, initial_measurements, evaluate, work, baseline_R10, guide=None,
        before_evaluate=None, reservations=(), nominal_observations=(), archived_R3_resolved=()):
    """Stop only on strict native R10 acceptance or a recoverable interruption."""
    require(task in TASKS and isinstance(incarnation, str) and incarnation, 'Use one verified study identity')
    center = circuit(initial_center).to_dict()
    initial = list(initial_measurements)
    for row in initial:
        circuit(row['parameters'])
        measured_outputs(row['score'])
    require(any(row['parameters'] == center for row in initial), 'The fixed center needs a verified R1 measurement')
    prior._normalize(baseline_R10, center, R10, task, reference=True)
    if guide is not None:
        require(set(guide) == set(prior.OUTCOMES) and all(math.isfinite(x) and x >= 0 for x in guide.values()),
                'Use the sealed task-specific native variability guide')
    reservations = [circuit(point).to_dict() for point in reservations]
    nominal_observations = list(nominal_observations)
    archived_R3_resolved = [circuit(point).to_dict() for point in archived_R3_resolved]
    specification = prior.digest(dict(task=task, incarnation=incarnation, center=center, initial=initial,
                                      baseline_R10=baseline_R10, guide=guide, reservations=reservations,
                                      nominal_observations=nominal_observations,
                                      archived_R3_resolved=archived_R3_resolved))
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    (work/'evaluations').mkdir(exist_ok=True)
    checkpoint = work/'checkpoint.json'
    if checkpoint.is_file():
        state = prior.read(checkpoint)
        require(state['schema'] == SCHEMA and state['specification'] == specification
                and state['task'] == task and state['incarnation'] == incarnation,
                'Resume only the exact original hosted task and frozen warm start')
        verify_checkpoint(state, work, task)
    else:
        state = dict(schema=SCHEMA, task=task, incarnation=incarnation, specification=specification,
                     waves=[], R3=[], R10_attempts=[], pending=None, final=None)
        prior.write(checkpoint, state)

    while state['final'] is None:
        item = state['pending']
        if item is None:
            iteration = len(state['waves'])
            parameters, method, warnings = propose(initial, state, center, nominal_observations, reservations,
                                                    20261116 + 1000 * int(task[0]) + iteration)
            state['waves'].append(dict(number=iteration + 1, expanded=False, proposer=method, warnings=warnings,
                                       proposals=[parameters], records=[]))
            item = state['pending'] = dict(parameters=parameters, repeat_ids=list(R1))
            prior.write(checkpoint, state)

        parameters = item['parameters']
        tier = tuple(item['repeat_ids'])
        require(tier in (R1, R3, R10) and parameters == state['waves'][-1]['proposals'][0],
                'Pending repeats changed the selected physical circuit')
        score = prior._evaluate(state, work, evaluate, parameters, tier, task, before_evaluate)
        row = dict(parameters=parameters, score=score)
        state['pending'] = None
        if tier == R1:
            require(not state['waves'][-1]['records'], 'The pending R1 stage already has a recorded result')
            state['waves'][-1]['records'].append(row)
            resolved = {prior.digest(point) for point in archived_R3_resolved}
            resolved.update(prior.digest(row['parameters']) for row in state['R3'])
            if choose_repeat(row, guide, resolved):
                state['pending'] = dict(parameters=parameters, repeat_ids=list(R3))
        elif tier == R3:
            wins = sum(value is not None and value < -GUARD_TOLERANCE
                       for value in score.get('per_repeat_J_delta', []))
            ready = wins >= 2 and accepted_r10(score)
            state['R3'].append(dict(row, improved_pairs=wins, eligible_to_lock=ready))
            if ready:
                state['pending'] = dict(parameters=parameters, repeat_ids=list(R10))
        else:
            accepted = accepted_r10(score)
            state['R10_attempts'].append(dict(row, accepted=accepted))
            if accepted:
                state['final'] = dict(
                    schema=SCHEMA, task=task, incarnation=incarnation, status='accepted', accepted=True,
                    selection=dict(kind='paired_R3_candidate', parameters=parameters), recommended='locked_candidate',
                    locked_R10_report=score, reference_R10_report=baseline_R10,
                    recommendation_reason='Paired R10 meets the separate human margins, native safeguards and controls',
                    archived_R1_count=len(initial), archived_R1_sha256=prior.digest(initial), R1_waves=state['waves'],
                    R3=state['R3'], R10_attempts=state['R10_attempts'], fit_scope='descriptive_same_human_cohort',
                    RT_scored=False, used_raw_human_data=False)
        prior.write(checkpoint, state)

    final = work/'final_result.json'
    if final.is_file():
        require(prior.read(final) == state['final'], 'Stored delivery differs from the accepted checkpoint')
    else:
        prior.write(final, state['final'])
    return state['final']
