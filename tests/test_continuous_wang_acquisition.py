from dataclasses import replace

import numpy as np
import pytest

from decision.synaptic_precision import SynapticCircuit
from tools import continuous_wang_acquisition as optimizer
from tools.continuous_wang_acquisition import expected_violation_gain, measured_outputs, nominal_probabilities
from tools.propose_final_wang_fit import INITIAL, SCHEMA, checked, coordinates, save


def test_prioritizes_restoring_constraints_over_lower_joint_cost():
    # First point has an attractive joint cost and poor acceptance margins.
    # The acquisition is allowed to choose the second point until feasibility is reached.
    samples = np.array([[[-.1, 1.2, -.3], [-2., .1, .2]],
                        [[-.1, 1.4, -.2], [-2., .2, .1]]])
    np.testing.assert_allclose(expected_violation_gain(samples, 1.), [0., .8])


def test_nominal_failures_influence_proposals_without_behavioral_costs():
    train = np.array([[0., 0.], [0., .1], [1., .9], [.9, 1.]])
    p = nominal_probabilities(train, [False, False, True, True], [[0., 0.], [1., 1.]])
    assert p[0] < .5 < p[1]


def test_finite_measurement_preserves_separate_margin_ratios():
    record = dict(J=1.3, margins=dict(choice_jsd=.01, accuracy=.1, DT=.1, C=10.),
        guard_deltas=dict(choice_jsd=0., accuracy_mae=0., max_response_bias=.01, tie_fraction=0., timeout_fraction=0.),
        arms=dict(candidate=dict(metrics=dict(choice_jsd=.04, accuracy_mae=.11, DT_mean_mae_s=.04, C_mean_mae=8.)),
                  no_image=dict(objective=dict(J=8.))))
    measured = measured_outputs(record)
    np.testing.assert_allclose(measured[:5], [-1.3, 3., .1, -.6, -.2])
    assert measured[7] > 0 and measured[-1] < 0


def test_bounded_nominal_proposal_stays_on_the_observed_pass_side(tmp_path, monkeypatch):
    center = SynapticCircuit()
    anchor = replace(center, w_plus=1.75).to_dict()
    failed = replace(center, w_plus=1.55).to_dict()
    near_pass = replace(center, w_plus=1.81).to_dict()
    near_failure = replace(center, w_plus=1.58).to_dict()
    objective = save(tmp_path/'objective.json', {})
    evidence = save(tmp_path/'control.json', {})
    state = dict(incumbent_parameters=center.to_dict(), measurements=[], pending=[], nominal_observations=[
        dict(parameters=anchor, passed=True, receipt=evidence),
        dict(parameters=failed, passed=False, receipt=evidence),
    ])
    history = save(tmp_path/'history.json', dict(schema=SCHEMA, objective_registration=objective,
                   tasks={'3class': state}))
    pool = np.array([coordinates(p, center.to_dict(), INITIAL) for p in (near_failure, near_pass)])
    monkeypatch.setattr(optimizer, 'proposal_pool', lambda *args: pool)
    result = checked(optimizer.propose(history['path'], '3class', ['yasharrs'], tmp_path/'proposal.json',
                     iteration=0, trust_half_width=.4, nominal_anchor=anchor))
    np.testing.assert_allclose([result['requests'][0]['parameters'][p] for p in INITIAL],
                               [near_pass[p] for p in INITIAL], rtol=0, atol=1e-12)
    assert result['provenance']['nominal_local_support']['retained'] == 1
    with pytest.raises(ValueError, match='verified native-control pass'):
        optimizer.propose(history['path'], '3class', ['yasharrs'], tmp_path/'invalid.json',
                          iteration=0, trust_half_width=.4, nominal_anchor=failed)
