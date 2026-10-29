"""Prevent misleading units, input schedules and animated decision markers."""
import numpy as np
import pytest

from tools.wang_visual_data import contrast_basis, decision_tick, sensory_inputs, state_coordinates


@pytest.mark.parametrize("k", [3, 4])
def test_relative_projection_removes_only_common_activity(k):
    basis = contrast_basis(k)
    np.testing.assert_allclose(basis.T @ basis, np.eye(k-1), atol=1e-14)
    np.testing.assert_allclose(np.ones(k) @ basis, 0, atol=1e-14)
    rates = np.arange(5*k).reshape(5,k).astype(float)
    np.testing.assert_allclose(rates @ basis, (rates + 100) @ basis, atol=1e-13)
    reconstructed = (rates @ basis) @ basis.T
    np.testing.assert_allclose(reconstructed, rates - rates.mean(axis=-1, keepdims=True), atol=1e-13)
    if k == 3:
        np.testing.assert_array_equal(state_coordinates(rates, 3), rates)


def test_sensory_plot_obeys_onset_offset_and_mean_per_neuron():
    case = dict(condition=dict(rates_hz=[45.12, 38.2933333333333, 38.2933333333333, 38.2933333333333]))
    values = sensory_inputs(case, [0,49.9,50,1999.9,2000,2999.9])
    np.testing.assert_array_equal(values[:, [0,1,4,5]], 0)
    np.testing.assert_allclose(values[:, 2:4].mean(axis=0), [40,40], atol=1e-12)
    assert values[0,2] == 45.12


def test_decision_marker_keeps_saved_tick_not_animation_frame():
    times = np.arange(30000) * .1
    case = dict(time_ms=times, readout=dict(crossing_time_ms=np.array([times[9126],np.nan])))
    assert decision_tick(case,0) == 9126
    assert decision_tick(case,1) is None
    case["readout"]["crossing_time_ms"][0] = 912.65
    with pytest.raises(ValueError, match="simulation tick"):
        decision_tick(case,0)
