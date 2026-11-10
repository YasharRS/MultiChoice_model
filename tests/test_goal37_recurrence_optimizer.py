"""Synthetic native-measurement contracts; no human fitting or GPU requests."""
from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest

from behavioral.research import recurrence_interaction_ax as engine
from behavioral.research import recurrence_interaction_domain as domain
from tools import goal37_recurrence_optimizer as wrapper


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')
    return engine.bind(path)


def row(task, unit, J=1.2345678901234567, status='valid'):
    return dict(status=status, task=task, context='source_0', unit_point=unit,
        parameters=domain.circuit(task, unit).to_dict(), parameter_key=domain.key(task, 'source_0', unit),
        registration=dict(sha256='b'*64), actual_output_head_sha256=domain.HEADS[task],
        original_TRAIN_signature=domain.SUPPORT[task], ownTRAIN_native_paths=domain.TRAIN_IMAGES[task],
        human_TRAIN_rows=20*domain.TRAIN_IMAGES[task], full_presented_native_images=180*int(task[0]),
        original_TRAIN_margins=dict(synthetic=True), primary_confidence=domain.CONFIDENCE[task],
        actual_native_objective=True, score_is_surrogate_prediction=False, held_human_outcomes_read=False,
        native_controls_eligible=True, independent_observer_replay_passed=True,
        all_required_mean_groups_predicted=True, objective=J, noise_variance=None,
        constraint_noise_variances=None, choice_guard_deltas=dict.fromkeys(engine.CONSTRAINTS, -1e-12))


def initialized(tmp_path, task='3class', config=None):
    original = write(tmp_path/'old_native.json', dict(objective=1.2345678901234567))
    review = write(tmp_path/'old_review.json', dict(status='verified', result=original,
                                                  held_human_outcomes_read=False))
    identity = dict(task=task, context='source_0', head_sha256=domain.HEADS[task], objective_sha256='b'*64,
        support_sha256=domain.SUPPORT[task], anchor_sha256=domain.anchor_signature(task))
    state = engine.new_state(identity, 'd'*64, dict(anchor_measurement=original,
        anchor_independent_review=review, original_TRAIN_margins=dict(synthetic=True)), config)
    score = row(task, [.5]*3)
    score.update(cached_anchor_measurement=original, cached_anchor_independent_review=review)
    measurement = write(tmp_path/'new_anchor.json', score)
    return engine.tell(state, score, measurement, review, import_anchor=True)


def observe(tmp_path, state, candidate, J=None, status='valid'):
    score = row(state['identity']['task'], candidate['unit_point'],
                J=(1. + sum((x-.45)**2 for x in candidate['unit_point'])) if J is None else J,
                status=status)
    if status == 'measured_infeasible':
        score['choice_guard_deltas']['choice_jsd'] = .012345678901234567
    if status == 'invalid':
        score['objective'] = None; score['actual_native_objective'] = False
        score['independent_observer_replay_passed'] = False
    score.update(optimizer_identity_sha256=state['identity_sha256'],
                 evaluation_key=candidate['evaluation_key'], trial_index=candidate['trial_index'])
    stem = 'score_'+str(candidate['trial_index'])
    measurement = write(tmp_path/(stem+'.json'), score)
    review = write(tmp_path/(stem+'_review.json'), dict(status='verified', result=measurement,
                                                      held_human_outcomes_read=False))
    return engine.tell(state, score, measurement, review)


@pytest.mark.parametrize('task', ['3class', '4class'])
def test_protected_center_bounds_and_only_three_intrinsics_can_change(task):
    anchor = domain.anchor(task)
    assert domain.circuit(task, [.5]*3).to_dict() == anchor.to_dict()
    assert np.array_equal(domain.coordinates(task, anchor), [.5]*3)
    b = domain.bounds(task)
    assert np.array_equal(b[:2], [[1.5, 1.7], [.94, 1.06]])
    assert np.array_equal(b[2], [anchor.nmda_conductance_scale*.94, anchor.nmda_conductance_scale*1.06])
    moved = domain.circuit(task, [.1, .7, .8])
    fixed = {k: v for k, v in anchor.to_dict().items()
             if k not in (*domain.ORDER, 'w_minus', 'effective_w_plus', 'effective_w_minus')}
    assert all(moved.to_dict()[k] == v for k, v in fixed.items())
    with pytest.raises(ValueError, match='fixed protected'):
        domain.coordinates(task, replace(anchor, ampa_decay_ms=2.1))
    with pytest.raises(ValueError): domain.circuit(task, [.5]*6)
    with pytest.raises(ValueError): domain.circuit(task, [0., .5, 1.01])


def test_exact_cached_center_is_only_import_and_identity_is_frozen(tmp_path):
    state = initialized(tmp_path)
    assert state['records'][0]['origin'] == 'cached_anchor'
    assert state['records'][0]['data']['J'] == 1.2345678901234567
    assert all(state['records'][0]['data'][n] == -1e-12 for n in engine.CONSTRAINTS)
    changed = deepcopy(state); changed['identity']['head_sha256'] = 'a'*64
    with pytest.raises(ValueError, match='Protected'): engine.validate(changed)
    score = row('3class', [.1, .2, .3])
    measurement = write(tmp_path/'old_foreign.json', score)
    review = write(tmp_path/'old_foreign_review.json', dict(status='verified', result=measurement))
    with pytest.raises(ValueError, match='No matching pending'):
        engine.tell(state, score, measurement, review)


def test_three_sobol_reservations_are_fullrank_unique_pending_and_no_observations(tmp_path):
    state = initialized(tmp_path)
    after, request = engine.ask(state)
    assert len(state['records']) == 1 and len(after['records']) == 4
    assert len({r['parameter_key'] for r in request['candidates']}) == 3
    assert all(r['status'] == 'pending' and r['objective'] is None for r in request['candidates'])
    x = np.array([r['unit_point'] for r in after['records']])
    assert np.linalg.matrix_rank(x-x[0]) == 3
    assert len(engine.restore_exact_client(after).experiment.lookup_data().df) == 6
    with pytest.raises(ValueError, match='existing pending'): engine.ask(after)


def test_unknown_sem_and_subdecimal_guard_values_survive_sdk_restore_exactly(tmp_path):
    state, request = engine.ask(initialized(tmp_path))
    state = observe(tmp_path, state, request['candidates'][0], status='measured_infeasible')
    restored = engine.restore_exact_client(state)
    from ax.core.data_utils import DataLoaderConfig, extract_experiment_data
    df = restored.experiment.lookup_data().df
    assert df['sem'].isna().all()
    values = extract_experiment_data(restored.experiment, DataLoaderConfig()).observation_data
    stored = state['records'][1]
    assert values.xs(stored['trial_index'], level='trial_index')['mean'].iloc[0].dropna().to_dict() == stored['data']
    assert stored['data']['choice_jsd'] == .012345678901234567
    # Any unexpected SDK support/noise or substantial precision mutation fails.
    tampered = deepcopy(state); tampered['records'][1]['data']['J'] += .001
    with pytest.raises(ValueError, match='preserved measurement'): engine.restore_exact_client(tampered)


def test_invalid_observer_retains_only_actual_choice_guards_and_blocks_fake_GP(tmp_path):
    state, request = engine.ask(initialized(tmp_path))
    state = observe(tmp_path, state, request['candidates'][0], status='invalid')
    assert state['records'][1]['status'] == 'choice_only' and state['records'][1]['objective'] is None
    assert 'J' not in state['records'][1]['data']
    for candidate in request['candidates'][1:]:
        state = observe(tmp_path, state, candidate)
    assert engine.design_rank(state['records']) == 2
    with pytest.raises(ValueError, match='Insufficient full-rank actual J'): engine.ask(state)
    restored = engine.restore_exact_client(state)
    rows = restored.experiment.lookup_data().df
    assert len(rows[rows.metric_name == 'J']) == 3


def test_native_control_failure_cannot_be_scored_or_hide_feasibility(tmp_path):
    state, request = engine.ask(initialized(tmp_path)); score = row('3class', request['candidates'][0]['unit_point'])
    score['native_controls_eligible'] = False
    measurement = write(tmp_path/'bad.json', score)
    review = write(tmp_path/'badreview.json', dict(status='verified', result=measurement))
    with pytest.raises(ValueError, match='finite J'): engine.tell(state, score, measurement, review)
    score['native_controls_eligible'] = True; score['choice_guard_deltas']['choice_jsd'] = .01
    measurement = write(tmp_path/'bad.json', score); review = write(tmp_path/'badreview.json', dict(status='verified', result=measurement))
    with pytest.raises(ValueError, match='feasibility'): engine.tell(state, score, measurement, review)


def test_nominal_failure_before_images_resolves_trial_without_any_fake_observation(tmp_path):
    state, request = engine.ask(initialized(tmp_path))
    score = row('3class', request['candidates'][0]['unit_point'])
    score.update(status='native_control_infeasible', native_controls_eligible=False, objective=None,
        ownTRAIN_native_paths=0, full_presented_native_images=0, expected_full_presented_images=540,
        choice_guard_deltas=None, observer_fits_started=False,
        independent_observer_replay_passed=False, all_required_mean_groups_predicted=False)
    score.update(optimizer_identity_sha256=state['identity_sha256'],
                 evaluation_key=request['candidates'][0]['evaluation_key'],
                 trial_index=request['candidates'][0]['trial_index'])
    measurement = write(tmp_path/'nominal_failure.json', score)
    review = write(tmp_path/'nominal_review.json', dict(status='verified', result=measurement))
    resolved = engine.tell(state, score, measurement, review)
    assert resolved['records'][1]['status'] == 'native_control_infeasible'
    assert resolved['records'][1]['objective'] is None and resolved['records'][1]['data'] == {}
    assert len(engine.restore_exact_client(resolved).experiment.lookup_data().df) == 6
    score['choice_guard_deltas'] = dict.fromkeys(engine.CONSTRAINTS, -1e-12)
    measurement = write(tmp_path/'nominal_failure_bad.json', score)
    review = write(tmp_path/'nominal_bad_review.json', dict(status='verified', result=measurement))
    with pytest.raises(ValueError, match='no invented guards'):
        engine.tell(state, score, measurement, review)


def test_same_physical_point_cannot_borrow_another_optimizer_trial(tmp_path):
    state, request = engine.ask(initialized(tmp_path)); candidate = request['candidates'][0]
    score = row('3class', candidate['unit_point'])
    score.update(optimizer_identity_sha256='f'*64, evaluation_key=candidate['evaluation_key'],
                 trial_index=candidate['trial_index'])
    measurement = write(tmp_path/'foreign_trial.json', score)
    review = write(tmp_path/'foreign_trial_review.json', dict(status='verified', result=measurement))
    with pytest.raises(ValueError, match='exact reserved Ax trial'):
        engine.tell(state, score, measurement, review)


def test_wrapper_task_local_stop_and_crash_transaction_do_not_reask(tmp_path, monkeypatch):
    monkeypatch.setattr(wrapper, 'check_registration', lambda state: None)
    states = []
    for task in ('3class', '4class'):
        folder = tmp_path/task; folder.mkdir(); state = initialized(folder, task)
        state['provenance']['registration'] = dict(path='synthetic', sha256='e'*64)
        state['contract_sha256'] = engine._contract(state)
        path = folder/'state.json'; wrapper.write(path, state); states.append(path)
    real_ask = engine.ask
    def ask(state, count):
        if state['identity']['task'] == '4class':
            raise ValueError('Insufficient full-rank actual J support for qLogNEI; no synthetic fallback')
        return real_ask(state, count)
    monkeypatch.setattr(engine, 'ask', ask)
    receipt = wrapper.ask_files(states, tmp_path/'request.json')
    assert len(receipt['tasks']['3class']['candidates']) == 3
    assert receipt['tasks']['4class']['candidates'] == [] and 'stop_reason' in receipt['tasks']['4class']
    assert wrapper.ask_files(states, tmp_path/'request.json') == receipt
    # A fresh export carries the same pending trials, no new ask or observations.
    second = wrapper.ask_files(states, tmp_path/'second_export.json')
    assert second['tasks']['3class']['candidates'] == receipt['tasks']['3class']['candidates']


def test_no_partial_state_save_without_full_recoverable_transaction(tmp_path, monkeypatch):
    monkeypatch.setattr(wrapper, 'check_registration', lambda state: None)
    folder = tmp_path/'task'; folder.mkdir(); state = initialized(folder)
    state['provenance']['registration'] = dict(path='synthetic', sha256='e'*64)
    state['contract_sha256'] = engine._contract(state)
    path = folder/'state.json'; wrapper.write(path, state); before = wrapper.read(path)
    real_save = wrapper.save
    monkeypatch.setattr(wrapper, 'save', lambda *args: (_ for _ in ()).throw(OSError('synthetic disk failure')))
    with pytest.raises(OSError, match='synthetic disk'): wrapper.ask_files([path], tmp_path/'request.json')
    transactions = list((tmp_path/'transactions').glob('*.json'))
    assert len(transactions) == 1
    saved = wrapper.read(transactions[0])
    assert len(saved['states'][0]['state']['records']) == 4
    assert wrapper.read(path) == before and not (tmp_path/'request.json').exists()
    monkeypatch.setattr(wrapper, 'save', real_save)
    result = wrapper.recover_transaction(transactions[0], tmp_path/'request.json')
    assert len(result['tasks']['3class']['candidates']) == 3
    assert len(wrapper.read(path)['records']) == 4
    assert wrapper.recover_transaction(transactions[0], tmp_path/'request.json') == result


def test_real_constrained_GP_uses_only_exact_actual_rows_then_finite_stage_stops(tmp_path):
    config = dict(acquisition_num_restarts=2, acquisition_raw_samples=16, acquisition_maxiter=5)
    state, request = engine.ask(initialized(tmp_path, config=config))
    for candidate in request['candidates']:
        state = observe(tmp_path, state, candidate)
    next_state, second = engine.ask(state)
    assert len(second['candidates']) == 3
    assert all(r['method'] == 'Ax_BoTorch_constrained_qLogNEI' for r in second['candidates'])
    assert len(engine.restore_exact_client(next_state).experiment.lookup_data().df) == 24
    assert len([r for r in next_state['records'] if r['status'] == 'pending']) == 3
    for candidate in second['candidates']:
        next_state = observe(tmp_path, next_state, candidate)
    assert engine.progress(next_state)['operational_stage_complete'] is True
    with pytest.raises(ValueError, match='Finite native allowance'): engine.ask(next_state)
