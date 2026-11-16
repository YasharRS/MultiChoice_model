import numpy as np

from tools.audit_w0_temporal_lead_deadlines import category, prefixes


def test_prefix_distinguishes_first_uncertain_bin_from_first_strict_witness():
    rates = np.array([[5., 7., 3.], [5., 3., 7.], [8., 6., 6.]])
    assert prefixes(rates, 0) == (2, 3)


def test_deadline_requires_completed_witness_bins_and_preserves_no_commit():
    assert category(np.array([2000, 2100]), 500, 1300, 1500).startswith('witness_available')
    assert category(np.array([2000, 2100]), 500, 2101, 2500).startswith('no_possible')
    assert category(np.array([2000, 2100]), 500, 2100, 2500) == 'mixed_deadlines_or_bin_boundary'
    assert category(np.array([]), 500, 1300, 1500) == 'no_unique_commit'
