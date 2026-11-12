import numpy as np

from tools import audit_goal43_k4_reference_full_trace as assay


def test_phase_projection_uses_fixed_duration_and_one_event_integral():
    activity = np.zeros((1, 30, 2))
    weights = np.arange(1., 31.)
    activity[0, 4, 0] = 2.
    activity[0, 14, 1] = 3.
    raw = assay.summaries(activity, weights, cumulative=False).reshape(3, 2)
    spikes = assay.summaries(activity, weights, cumulative=True).reshape(3, 2)
    a = 2. * weights[4] / weights[:5].sum()
    b = 3. * weights[14] / weights[5:15].sum()
    np.testing.assert_allclose(raw, [[a, 0.], [0., b], [0., 0.]])
    np.testing.assert_allclose(spikes, [[a, 0.], [2., b], [2., 3.]])


def test_archived_forward_and_three_fixed_epochs_are_bound():
    plan = assay.plan()
    assert plan["legacy_forward"]["preprocessing"]["profile"] == "v31_reference"
    assert plan["legacy_forward"]["thresholds"] == [10, 60, 2]
    assert plan["fixed_epochs"] == [[0, 5], [5, 15], [15, 30]]
    assert plan["inputs"]["spike"]["sha256"] != plan["inputs"]["potential"]["sha256"]
    assert plan["ownTRAIN_targets_opened"] is False
    assert plan["held_outcomes_allowed"] is False
