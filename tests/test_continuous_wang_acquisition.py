import numpy as np

from tools.continuous_wang_acquisition import expected_violation_gain, measured_outputs, nominal_probabilities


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
