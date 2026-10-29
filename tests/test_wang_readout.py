"""Causal physical-rate and diagnostic-choice semantics, without Brian."""
import numpy as np
import pytest

from decision.readout import causal_rates, pilot_conditions, summarize_readout, threshold_readout


@pytest.mark.parametrize("k,total", [(2, 6), (3, 8), (4, 10)])
def test_pilot_cases_preserve_equal_mean_and_balance_favored_indices(k, total):
    cases = pilot_conditions(k)
    assert len(cases) == total and len({c["id"] for c in cases}) == total
    assert cases[0]["rates_hz"] == [0.] * k
    assert cases[1]["rates_hz"] == [40.] * k
    for case in cases[2:]:
        assert np.isclose(np.mean(case["rates_hz"]), 40.)
        assert np.argmax(case["rates_hz"]) == case["favored_pool"]
    assert [c["favored_pool"] for c in cases[2:]].count(0) == 2


def test_fixed_causal_window_counts_one_event_once_and_never_uses_future():
    counts = np.array([[[0, 1, 0, 0, 1, 0]]], dtype=np.uint16)
    expected = np.array([0, 1, 1, 1, 1, 1]) / .003
    rates = causal_rates(counts, dt_ms=1, pool_size=1, window_ms=3)
    np.testing.assert_allclose(rates[0, 0], expected)
    later = counts.copy()
    later[..., -1] = 50
    np.testing.assert_array_equal(causal_rates(later, dt_ms=1, pool_size=1, window_ms=3)[..., :-1], rates[..., :-1])


@pytest.mark.parametrize("counts", [np.array([[[.5]]]), np.array([[[-1]]]), np.array([[[np.nan]]]), np.zeros((2, 3))])
def test_invalid_counts_do_not_silently_become_hertz(counts):
    with pytest.raises(ValueError):
        causal_rates(counts)


def test_window_requires_exact_integration_ticks():
    with pytest.raises(ValueError):
        causal_rates(np.zeros((1, 3, 5)), dt_ms=.3, window_ms=50)


def test_first_crossing_uses_strict_bound_and_explicit_ties_timeouts():
    rates = np.zeros((4, 3, 5))
    rates[0, 1, 2:] = 25  # equality alone is not crossing
    rates[0, 1, 3:] = 26
    rates[0, 2, 4] = 100  # later stronger pool does not change initial choice
    rates[1, 0, 2] = rates[1, 2, 2] = 30
    rates[2, 0, 0] = 100  # prestimulus crossing is recorded but not chosen
    rates[3, 2, 2] = 32
    rates[3, 0, 2] = 24
    out = threshold_readout(rates, np.arange(5), stimulus_on_ms=1)
    assert out["choice"].tolist() == [1, -1, -1, 2]
    assert out["tie"].tolist() == [False, True, False, False]
    assert out["timeout"].tolist() == [False, False, True, False]
    assert out["pre_stimulus_crossing"].tolist() == [False, False, True, False]
    assert out["crossing_time_ms"][0] == 3
    assert out["neural_latency_ms"][0] == 2
    assert out["confidence_rate_gap_hz"][3] == 8
    summary = summarize_readout(out, 3, favored_pool=2)
    assert summary["choice_counts"] == [0, 1, 1]
    assert summary["choice_probability"] == [0, .25, .25]
    assert summary["conditional_choice_probability"] == [0, .5, .5]
    assert summary["favored_choice_fraction"] == .25
    assert summary["tie_fraction"] == summary["timeout_fraction"] == .25


def test_permuting_population_labels_permutates_unique_choices_not_timeout():
    rates = np.zeros((2, 4, 3))
    rates[0, 2, 1] = 30
    original = threshold_readout(rates, [0, 1, 2], stimulus_on_ms=1)
    permutation = np.array([2, 0, 3, 1])
    transformed = threshold_readout(rates[:, permutation], [0, 1, 2], stimulus_on_ms=1)
    assert transformed["choice"][0] == int(np.flatnonzero(permutation == original["choice"][0])[0])
    assert transformed["timeout"][1]


def test_missing_choices_cannot_be_excluded_from_denominator():
    out = threshold_readout(np.zeros((20, 3, 3)), [0, 1, 2], stimulus_on_ms=1)
    summary = summarize_readout(out, 3)
    assert summary["repetitions"] == 20 and summary["timeouts"] == 20
    assert summary["choice_probability"] == [0, 0, 0]
    assert summary["conditional_choice_probability"] is None
    out["timeout"][0] = False
    with pytest.raises(ValueError):
        summarize_readout(out, 3)
