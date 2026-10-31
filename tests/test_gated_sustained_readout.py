import numpy as np
import pytest
from behavioral.research.dominance_readout import population_order
from behavioral.research.sustained_readout import evaluate
from behavioral.research.gated_sustained_readout import evaluate_gated


def policy(gate=.5):
    return dict(id='probe', rule='gated_sustained_same_winner', threshold_hz=10.,
                margin_hz=0., dwell_ms=50., gate_fraction=gate)


def test_gate_resets_observed_dwell_and_retains_original_onset():
    clock = np.arange(1001, dtype=float); rates = np.zeros((1, 2, len(clock)))
    rates[:, 0, 60:] = 30.
    result = evaluate_gated(population_order(rates), clock, [policy()], window_ms=500.)
    assert result['dwell_start_ms'][0, 0] == 300.
    assert result['crossing_time_ms'][0, 0] == 350.
    assert result['neural_latency_ms'][0, 0] == 300.
    assert result['availability_gate_ms'][0, 0] == 300.
    assert not result['pre_stimulus_crossing'][0, 0]


def test_zero_gate_reproduces_existing_sustained_rule_and_future_does_not_change_past_choice():
    clock = np.arange(1001, dtype=float); rates = np.zeros((2, 2, len(clock)))
    rates[:, 1, 100:] = 35.
    spec = policy(0.); ordered = population_order(rates)
    old = evaluate(ordered, clock, [dict(spec, rule='sustained_same_winner')])
    actual = evaluate_gated(ordered, clock, [spec], window_ms=500.)
    for key in old:
        np.testing.assert_array_equal(actual[key], old[key])
    rates[:, 0, 400:] = 100.
    later = evaluate_gated(population_order(rates), clock, [spec], window_ms=500.)
    for key in actual:
        np.testing.assert_array_equal(actual[key], later[key])


def test_equal_rates_and_no_activity_remain_unresolved_and_invalid_gate_is_explicit():
    clock = np.arange(1001, dtype=float); rates = np.full((2, 2, len(clock)), 25.)
    rates[1] = 0.
    result = evaluate_gated(population_order(rates), clock, [policy()], window_ms=500.)
    assert result['timeout'].all() and (result['choice'] == -1).all()
    with pytest.raises(ValueError, match='outside'):
        evaluate_gated(population_order(rates), clock, [policy()], window_ms=2500.)
