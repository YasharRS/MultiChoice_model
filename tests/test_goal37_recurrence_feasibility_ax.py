"""Synthetic sparse native observations; no actual project GP or proposal."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from behavioral.research import recurrence_feasibility_ax as engine
from behavioral.research import recurrence_interaction_ax as old
from behavioral.research import recurrence_interaction_domain as domain
from tools import goal37_recurrence_feasibility_optimizer as wrapper

spec = importlib.util.spec_from_file_location('prior_synthetic_recurrence_fixtures',
    Path(__file__).with_name('test_goal37_recurrence_optimizer.py'))
fixtures = importlib.util.module_from_spec(spec); spec.loader.exec_module(fixtures)


def fixture(tmp_path, task='4class', config=None, finite_new=None):
    state = fixtures.initialized(tmp_path, task)
    state, request = old.ask(state)
    for number, point in enumerate(request['candidates']):
        if number < (finite_new if finite_new is not None else (2 if task == '3class' else 1)):
            state = fixtures.observe(tmp_path, state, point, status='valid' if number == 0 else 'measured_infeasible')
        else:
            score = fixtures.row(task, point['unit_point'])
            score.update(status='native_control_infeasible', native_controls_eligible=False, objective=None,
                ownTRAIN_native_paths=0, full_presented_native_images=0, expected_full_presented_images=180*int(task[0]),
                choice_guard_deltas=None, observer_fits_started=False, independent_observer_replay_passed=False,
                all_required_mean_groups_predicted=False, optimizer_identity_sha256=state['identity_sha256'],
                evaluation_key=point['evaluation_key'], trial_index=point['trial_index'])
            m = fixtures.write(tmp_path/f'failed_{number}.json', score)
            r = fixtures.write(tmp_path/f'failed_review_{number}.json', dict(status='verified', result=m))
            state = old.tell(state, score, m, r)
    parent_path = tmp_path/'parent.json'; wrapper.write(parent_path, state)
    parent = wrapper.read(parent_path); parent_binding = engine.bind(parent_path)
    bank = fixtures.write(tmp_path/'bank.json', dict(status='verified'))
    controls = []
    for r in parent['records']:
        passed = r['status'] != 'native_control_infeasible'
        preferred = dict(n=15 if task == '3class' else 16, unique_fraction=1. if passed else 0.,
            preferred_accuracy=1. if passed else 0., recall=[1. if passed else 0.]*int(task[0]), eligible=passed)
        controls.append(dict(trial_index=r['trial_index'], parameter_key=r['parameter_key'],
            unit_point=r['unit_point'], parameters=r['parameters'], status=r['status'],
            measurement=r['measurement'], independent_review=r['independent_review'], native_bank=bank,
            background_crossings=0, preferred_control=preferred,
            nominal_margin=engine.native_margin(0, preferred, int(task[0])), nominal_controls_eligible=passed,
            actual_control_replay_passed=True))
    identity = dict(parent['identity'], objective_sha256='e'*64)
    new = engine.new_state(identity, parent['objective_signature_sha256'], parent, parent_binding,
        controls, dict(original_TRAIN_margins=parent['provenance']['original_TRAIN_margins'],
                       parent_state=parent_binding), config)
    return new, parent, controls, parent_binding


def test_sparse_support_retains_four_nominal_rows_but_only_two_real_J(tmp_path):
    state, parent, _, _ = fixture(tmp_path)
    data = engine.training_data(state)
    assert engine.readiness(state)['ready'] is True
    assert len(data['J']['X']) == 2 and len(data['nominal_margin']['X']) == 4
    assert np.linalg.matrix_rank(np.array(data['J']['X'])-.5) == 1
    assert all(len(data[n]['X']) == 2 for n in old.CONSTRAINTS)
    assert state['records'][2]['data'] == {} and state['records'][2]['objective'] is None
    client = engine.restore_exact_client(state)
    assert client.experiment.lookup_data().df['sem'].isna().all()
    assert len(client.experiment.lookup_data().df) == 12
    assert parent['identity']['objective_sha256'] != state['identity']['objective_sha256']
    assert all(r['origin'] == 'inherited_compatible_native' for r in state['records'])


def test_incompatible_identity_history_and_fake_nominal_margin_rejected(tmp_path):
    state, parent, controls, parent_binding = fixture(tmp_path)
    identity = dict(state['identity'], head_sha256='f'*64)
    with pytest.raises(ValueError, match='Protected'):
        engine.new_state(identity, parent['objective_signature_sha256'], parent, parent_binding,
                         controls, state['provenance'])
    bad = deepcopy(controls); bad[2]['nominal_margin'] = -.05
    with pytest.raises(ValueError, match='control observation differs'):
        engine.new_state(state['identity'], parent['objective_signature_sha256'], parent, parent_binding,
                         bad, state['provenance'])
    with pytest.raises(ValueError, match='same terminal 3D'):
        engine.new_state(state['identity'], 'f'*64, parent, parent_binding, controls, state['provenance'])
    # Even a consistently changed Ax snapshot may not change the bound native J.
    client = engine.restore_exact_client(state)
    client.experiment.trials[1].update_trial_data(raw_data={
        n: (v+.01 if n == 'J' else v, None) for n, v in state['records'][1]['data'].items()})
    changed = deepcopy(state); changed['records'][1]['objective'] += .01
    changed['records'][1]['data']['J'] += .01; changed['ax_snapshot'] = client.to_json_snapshot()
    with pytest.raises(ValueError, match='frozen parent record'):
        engine.restore_exact_client(changed)


def test_nominal_margin_preserves_original_discrete_control_acceptance():
    good = dict(unique_fraction=.5, preferred_accuracy=.5, recall=[.2, .4, .8, .2], eligible=True)
    assert engine.native_margin(1, good, 4) == 0.
    bad = dict(good, preferred_accuracy=.25, eligible=False)
    assert engine.native_margin(1, bad, 4) > 0
    assert engine.native_margin(2, good, 4) > 0
    bad = dict(good, recall=[0., .4, .8, .2], eligible=False)
    assert engine.native_margin(1, bad, 4) > 0
    bad = dict(good, unique_fraction=3/16, eligible=False)
    assert engine.native_margin(0, bad, 4) == .3125


def test_real_sparse_constrained_GP_proposes_three_without_fake_observations(tmp_path):
    state, _, _, _ = fixture(tmp_path, config=dict(pool_size=64, MC_samples=16,
        surrogate_maxiter=1000, surrogate_timeout_seconds=30.))
    after, request = engine.ask(state, output=tmp_path/'acquisition')
    assert len(after['records']) == 7 and len(request['candidates']) == 3
    assert all(r['trial_index'] in (4, 5, 6) and r['objective'] is None and r['status'] == 'pending'
               and r['method'] == 'BoTorch_sparse_native_qLogNEI' for r in request['candidates'])
    assert len(engine.restore_exact_client(after).experiment.lookup_data().df) == 12
    assert len(engine.training_data(after)['J']['X']) == 2
    assert len(engine.training_data(after)['nominal_margin']['X']) == 4
    assert len({r['parameter_key'] for r in request['candidates']}) == 3
    for p in request['candidates']:
        assert p['parameters'] == domain.circuit('4class', p['unit_point']).to_dict()
    review = engine.bound(request['acquisition_review'])
    assert review['fit']['behavioral_J_imputed'] is False
    assert [r['actual_points'] for r in review['fit']['fits']] == [2, 2, 2, 2, 2, 2, 4]
    assert all(r['noise_variance_given'] is None for r in review['fit']['fits'])
    with pytest.raises(ValueError, match='existing reservations'): engine.ask(after, output=tmp_path/'duplicate')
    candidate = request['candidates'][0]
    score = fixtures.row('4class', candidate['unit_point'], J=.95)
    score.update(registration=dict(sha256='e'*64), trial_index=candidate['trial_index'],
        evaluation_key=candidate['evaluation_key'], optimizer_identity_sha256=after['identity_sha256'])
    measurement = fixtures.write(tmp_path/'new_native.json', score)
    certificate = fixtures.write(tmp_path/'new_review.json', dict(status='verified', result=measurement))
    native = deepcopy(after['records'][0]['nominal_observation'])
    native.update(trial_index=candidate['trial_index'], parameter_key=candidate['parameter_key'],
        unit_point=candidate['unit_point'], parameters=candidate['parameters'],
        measurement=measurement, independent_review=certificate)
    resolved = engine.tell(after, score, measurement, certificate, native)
    assert len(engine.training_data(resolved)['J']['Y']) == 3
    assert len(engine.training_data(resolved)['nominal_margin']['Y']) == 5
    assert engine.tell(resolved, score, measurement, certificate, native) == resolved
    assert len(engine.restore_exact_client(resolved).experiment.lookup_data().df) == 18
    candidate = request['candidates'][1]
    failed = fixtures.row('4class', candidate['unit_point'], J=None)
    failed.update(status='native_control_infeasible', registration=dict(sha256='e'*64),
        trial_index=candidate['trial_index'], evaluation_key=candidate['evaluation_key'],
        optimizer_identity_sha256=resolved['identity_sha256'], objective=None, native_controls_eligible=False,
        ownTRAIN_native_paths=0, full_presented_native_images=0, expected_full_presented_images=720,
        choice_guard_deltas=None, observer_fits_started=False, independent_observer_replay_passed=False,
        all_required_mean_groups_predicted=False)
    m = fixtures.write(tmp_path/'new_nominal_failure.json', failed)
    r = fixtures.write(tmp_path/'new_nominal_review.json', dict(status='verified', result=m))
    nominal = deepcopy(resolved['records'][2]['nominal_observation'])
    nominal.update(trial_index=candidate['trial_index'], parameter_key=candidate['parameter_key'],
        unit_point=candidate['unit_point'], parameters=candidate['parameters'], measurement=m, independent_review=r)
    done = engine.tell(resolved, failed, m, r, nominal)
    assert len(engine.training_data(done)['J']['Y']) == 3 and len(engine.training_data(done)['nominal_margin']['Y']) == 6
    assert done['records'][5]['data'] == {} and done['records'][5]['objective'] is None


def test_missing_all_new_J_is_an_explicit_readiness_result(tmp_path):
    state, _, _, _ = fixture(tmp_path, finite_new=0)
    assert engine.readiness(state)['ready'] is False
    with pytest.raises(ValueError, match='two actual J'):
        engine.fit_surrogates(state, tmp_path/'not_fitted')


def test_pending_export_and_transaction_recovery_do_not_refit(tmp_path, monkeypatch):
    state, _, _, _ = fixture(tmp_path)
    state['provenance']['registration'] = dict(path='synthetic', sha256='e'*64)
    state['contract_sha256'] = engine._contract(state)
    path = tmp_path/'state.json'; wrapper.write(path, state)
    monkeypatch.setattr(wrapper, 'check_state', lambda value: None)
    def ask(value, count, output):
        out = deepcopy(value)
        for trial, unit in ((4, [.6, .5, .5]), (5, [.5, .6, .5]), (6, [.5, .5, .6])):
            key = domain.key('4class', 'source_0', unit)
            out['records'].append(dict(trial_index=trial, unit_point=unit,
                parameters=domain.circuit('4class', unit).to_dict(), parameter_key=key,
                evaluation_key=engine.fingerprint(dict(identity_sha256=out['identity_sha256'], parameter_key=key)),
                status='pending', origin='new_native_request', objective=None))
        return out, {}
    monkeypatch.setattr(engine, 'ask', ask)
    actual_save = wrapper.save
    monkeypatch.setattr(wrapper, 'save', lambda *args: (_ for _ in ()).throw(OSError('synthetic disk failure')))
    with pytest.raises(OSError): wrapper.ask_files([path], tmp_path/'requests.json')
    journal, = list((tmp_path/'transactions').glob('*.json'))
    assert len(wrapper.read(path)['records']) == 4
    monkeypatch.setattr(wrapper, 'save', actual_save)
    result = wrapper.recover(journal, tmp_path/'requests.json')
    assert len(result['tasks']['4class']['candidates']) == 3
    monkeypatch.setattr(engine, 'ask', lambda *args: (_ for _ in ()).throw(AssertionError('must not re-ask')))
    assert wrapper.ask_files([path], tmp_path/'requests.json') == result
