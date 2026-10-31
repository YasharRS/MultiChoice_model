import numpy as np
import pytest
from behavioral.research.sustained_readout import evaluate, configurations
from behavioral.research.dominance_readout import population_order, dominance_readout


def run(rates, clock, dwell=50., margin=5.):
    return evaluate(population_order(rates), clock, [dict(id='test', rule='sustained_same_winner',
        threshold_hz=20., margin_hz=margin, dwell_ms=dwell, gate_fraction=0.)])


def test_decision_is_end_of_dwell_and_does_not_count_prestimulus_history():
    clock=np.arange(200.); rates=np.zeros((1, 3, 200)); rates[0, 1, :]=40.
    value=run(rates, clock)
    assert value['crossing_time_ms'][0, 0] == 100.
    assert value['dwell_start_ms'][0, 0] == 50.
    assert value['neural_latency_ms'][0, 0] == 50.


def test_winner_switch_and_brief_activity_dip_reset_the_whole_dwell():
    clock=np.arange(220.); rates=np.zeros((2, 3, 220))
    rates[0, 0, 50:90]=40.; rates[0, 1, 90:]=40.
    rates[1, 0, 50:]=40.; rates[1, 0, 90]=0.
    value=run(rates, clock)
    np.testing.assert_equal(value['crossing_time_ms'][0], [140., 141.])
    np.testing.assert_equal(value['choice'][0], [1, 0])


def test_zero_dwell_reproduces_independent_first_dominance_rule():
    rng=np.random.default_rng(0); clock=np.arange(300)*.1
    rates=rng.integers(0, 80, (4, 3, 300)).astype(float)
    a=run(rates, clock, dwell=0.)
    b=dominance_readout(population_order(rates), clock, threshold_hz=20., margin_hz=5., stimulus_on_ms=50.)
    for key in b: np.testing.assert_equal(a[key][0], b[key])
    # Also exercise a clock with real post-onset crossings.
    clock=np.arange(300.)
    a=run(rates, clock, dwell=0.)
    b=dominance_readout(population_order(rates), clock, threshold_hz=20., margin_hz=5.)
    for key in b: np.testing.assert_equal(a[key][0], b[key])


def test_equal_maxima_silence_and_short_runs_are_unanswered():
    clock=np.arange(100.); rates=np.zeros((3, 3, 100))
    rates[0, :, :]=40.; rates[1, 1, 60:]=40.
    value=run(rates, clock, margin=0.)
    assert np.all(value['choice'] == -1) and value['timeout'].all()
    assert not value['tie'].any() and np.isnan(value['neural_latency_ms']).all()


def test_future_samples_and_other_replicas_cannot_change_a_registered_decision():
    clock=np.arange(220.); rates=np.zeros((2, 3, 220)); rates[0, 2, 60:]=40.
    first=run(rates, clock); rates[0, 0, 111:]=100.; rates[1, 0, :]=100.
    second=run(rates, clock)
    for key in ('choice', 'crossing_time_ms', 'confidence_rate_gap_hz', 'dwell_start_ms'):
        np.testing.assert_equal(first[key][:, 0], second[key][:, 0])
    assert second['crossing_time_ms'][0, 0] == 110.


def test_vectorized_rule_matches_independent_tickwise_counter():
    rng=np.random.default_rng(14); clock=np.arange(250)*.1
    rates=rng.integers(0, 8, (4, 3, len(clock))).astype(float)*10
    value=run(rates, clock, dwell=.2)
    # Override onset here because the short trace otherwise has no post-onset time.
    configs=[dict(id='a', rule='sustained_same_winner', threshold_hz=20., margin_hz=5., dwell_ms=.2, gate_fraction=0.)]
    value=evaluate(population_order(rates), clock, configs, stimulus_on_ms=5.)
    for row in range(4):
        start=None; previous=None; expected=None
        for t, now in enumerate(clock):
            order=np.argsort(rates[row, :, t]); w=int(order[-1]); largest=rates[row, w, t]
            passed=now>=5. and largest>20. and largest-rates[row, order[-2], t]>5.
            if not passed: start=None; previous=None; continue
            if start is None or w != previous: start=now
            previous=w
            if now-start+1e-9>=.2: expected=(w, now); break
        if expected is None: assert value['timeout'][0, row]
        else: assert (value['choice'][0, row], value['crossing_time_ms'][0, row]) == expected


def test_invalid_inputs_fail_and_grid_is_frozen():
    clock=np.arange(200.); rates=np.zeros((1, 3, 200))
    with pytest.raises(ValueError): run(rates, clock, dwell=-1.)
    with pytest.raises(ValueError): run(rates, clock, margin=-1.)
    assert len(configurations()) == 18
