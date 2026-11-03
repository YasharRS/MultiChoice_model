import numpy as np
import pytest
from behavioral.research.evidence_support import time_average, support


def test_actual_tick_bins_match_expanded_schedule_and_no_future():
    evidence = np.arange(90, dtype=float).reshape(30, 3)
    edges = np.rint(np.linspace(50., 1050., 31)/.1).astype(int)
    schedule = np.zeros((30000, 3))
    for i in range(30):
        schedule[edges[i]:edges[i+1]] = evidence[i]
    for tick in (0, 1, 333, 334, 450, 3000, 10000, 12000):
        expected = np.zeros(3) if tick == 0 else schedule[500:500+tick].mean(axis=0)
        np.testing.assert_allclose(time_average(evidence, tick*.0001), expected, rtol=0, atol=1e-12)
    later = evidence.copy()
    later[5:] += 1000
    np.testing.assert_array_equal(time_average(evidence, .1), time_average(later, .1))
    with pytest.raises(ValueError):
        time_average(evidence, -.1)


def test_zero_input_and_unresolved_latency_denominator():
    e = np.zeros((1, 30, 3))
    rows = [[dict(repeat=0, choice=1, L_s=.3), dict(repeat=1, choice=-1, L_s=None),
             dict(repeat=2, choice=-1, L_s=None)]]
    result = support(e, 1, [1.], rows)
    assert result['full_window_target_positive_fraction'] == 0
    assert result['before_native_decision']['positive'] == 0
    assert result['unique_native_mass_for_prefix'] == pytest.approx(1/3)
    assert result['human_response_conditioned_native_unresolved_fraction'] == pytest.approx(2/3)
