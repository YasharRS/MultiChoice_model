"""Verify exact temporal window and independently checked rank certificates."""

import numpy as np
import pytest

from tools import audit_goal42_temporal_rank_feasibility as audit


def test_convex_mix_can_reach_option_no_single_bin_supports():
    gaps = np.array([[3., -1.], [-1., 3.]])
    weights, dual, bounds, lp = audit.optimize(gaps)
    assert lp
    np.testing.assert_allclose(weights, [.5, .5], atol=1e-10)
    np.testing.assert_allclose(dual, [.5, .5], atol=1e-10)
    assert bounds[0] <= 1. <= bounds[1] and bounds[1] - bounds[0] < 1e-10
    with pytest.raises(ValueError, match="independent gap certificate"):
        audit.certificate(gaps, weights, np.array([0., 1.]))


def test_dominated_and_zero_programs_have_no_unique_reach():
    for gaps in (np.zeros((30, 2)), np.array([[-3., 1.], [-2., 2.]])):
        _, _, bounds, lp = audit.optimize(gaps)
        assert not lp
        assert bounds[1] <= audit.RANK_TOL


def test_early_clock_uses_exact_partial_boundary_bin():
    ticks = np.rint(np.linspace(500, 10500, 31)).astype(int)
    early = audit.window_overlap(ticks, 250)
    assert early.sum() == 2500 and np.count_nonzero(early) == 8
    assert 0 < early[7] < ticks[8] - ticks[7]
    np.testing.assert_array_equal(audit.window_overlap(ticks, 1000), np.diff(ticks))
