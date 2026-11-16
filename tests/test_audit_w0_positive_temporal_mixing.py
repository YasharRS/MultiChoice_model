"""Check strict-lead proofs under choice-common temporal mixing."""

import numpy as np

from tools import audit_w0_positive_temporal_mixing as audit


def test_rival_can_lead_only_after_combining_bins():
    rates = np.array([[5., 8., 0.], [5., 0., 8.]])
    lower, upper, time, _, status, dominated = audit.solve(rates, 0)
    assert status == audit.POSSIBLE and not dominated
    np.testing.assert_allclose([lower, upper], [1., 1.], rtol=0., atol=1e-9)
    np.testing.assert_allclose(time, [.5, .5], rtol=0., atol=1e-9)


def test_dual_can_rule_out_a_rival_without_one_binwise_dominator():
    rates = np.array([[4., 6., 3.], [4., 3., 6.]])
    lower, upper, _, dual, status, dominated = audit.solve(rates, 0)
    assert status == audit.IMPOSSIBLE and not dominated
    np.testing.assert_allclose([lower, upper], [-.5, -.5], rtol=0., atol=1e-9)
    np.testing.assert_allclose(dual, [.5, .5], rtol=0., atol=1e-9)


def test_exact_binwise_tie_and_uncertified_numeric_boundary_stay_distinct():
    binwise_tie = np.array([[2., 2., 0.], [5., 5., 4.]])
    mixed_tie = np.array([[5., 7., 3.], [5., 3., 7.]])
    assert audit.solve(binwise_tie, 0)[4:] == (audit.IMPOSSIBLE, True)
    assert audit.solve(mixed_tie, 0)[4:] == (audit.UNRESOLVED, False)
