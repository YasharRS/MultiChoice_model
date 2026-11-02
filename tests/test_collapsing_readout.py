import numpy as np
import pytest
from behavioral.research.collapsing_readout import apply_collapsing, threshold_schedule
from behavioral.research.case_locked_readout import apply_policy


def test_constant_bound_reproduces_preserved_gated_rule_for_choices_times_gaps():
    time = np.arange(1500.)
    rates = np.zeros((3, 3, len(time))); rates[0, 1, 50:] = 30.
    rates[1, 2, 700:] = 25.; rates[2, :2, 500:] = 30.
    for gate in (0., .25):
        old = apply_policy(rates, time, dict(rule='gated_sustained_same_winner', threshold_hz=20.,
            margin_hz=0., dwell_ms=50., gate_fraction=gate), window_ms=1000.)
        new = apply_collapsing(rates, time, gate_fraction=gate, floor_hz=20.)
        assert old.keys() == new.keys()
        for field in old:
            np.testing.assert_allclose(new[field], old[field], rtol=0, atol=0, equal_nan=True)


def test_late_lowering_is_causal_does_not_backdate_or_invent_a_tied_winner():
    time = np.arange(1500.); rates = np.zeros((3, 3, len(time)))
    rates[0, 2, 50:] = 15.; rates[1, 0, 50:] = 30.; rates[2, :2, 50:] = 30.
    result = apply_collapsing(rates, time, gate_fraction=0.)
    assert result['choice'].tolist() == [2, 0, -1]
    assert result['crossing_time_ms'][0] == 851.  #15Hzfirst exceeds bound at801,50msdwell ends851.
    assert result['dwell_start_ms'][0] == 801.
    assert result['timeout'][2] and np.isnan(result['neural_latency_ms'][2])
    changed = rates.copy(); changed[:, :, 1100:] = np.random.default_rng(0).uniform(0, 100, changed[:, :, 1100:].shape)
    altered = apply_collapsing(changed, time, gate_fraction=0.)
    for name in ('choice', 'crossing_time_ms', 'confidence_rate_gap_hz'):
        np.testing.assert_equal(result[name][:2], altered[name][:2])


def test_schedule_uses_actual_window_and_silence_remains_unanswered():
    clock = np.array([0., 50., 549., 550., 800., 1050., 1500.])
    np.testing.assert_equal(threshold_schedule(clock), [20., 20., 20., 20., 15., 10., 10.])
    np.testing.assert_allclose(threshold_schedule(clock, window_ms=500.), [20., 20., 10.04, 10., 10., 10., 10.], atol=1e-12, rtol=0)
    blank = apply_collapsing(np.zeros((1, 3, 1500)), np.arange(1500.), gate_fraction=.25)
    assert blank['timeout'][0] and blank['choice'][0] == -1
    with pytest.raises(ValueError, match='positive nonincreasing'):
        threshold_schedule(clock, floor_hz=30.)
