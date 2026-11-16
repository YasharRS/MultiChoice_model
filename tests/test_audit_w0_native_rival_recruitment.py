"""Threshold, dwell, and natural input boundaries for the exact W0 audit."""

import numpy as np
import pytest

from tools import audit_w0_native_rival_recruitment as audit


def test_strict_twenty_hz_and_fifty_ms_dwell_are_exact():
    equal_threshold = np.full((4, 501), 10, dtype=np.int64)
    equal_threshold[0] = 240
    assert audit.classify(equal_threshold, 0) == (0, True, False)

    transient_leader = equal_threshold.copy()
    transient_leader[0, :500] = 241
    assert audit.classify(transient_leader, 0) == (1, True, True)

    recruited_not_winner = transient_leader.copy()
    recruited_not_winner[0] = 241
    recruited_not_winner[1] = 242
    assert audit.classify(recruited_not_winner, 0) == (2, False, False)


def test_replayed_losing_rival_cannot_have_qualified_as_unique_winner():
    invalid = np.full((4, 501), 241, dtype=np.int64)
    invalid[0] += 1
    with pytest.raises(ValueError, match='would have won'):
        audit.classify(invalid, 0)


def test_natural_rate_ranking_counts_actual_elapsed_time_without_oracle():
    rates = np.array([[1., 2., 0.], [10., 0., 0.], [8., 4., 2.]])
    ticks = np.array([500, 833, 1167, 1500])
    assert audit.natural_input_lead(rates, ticks, 0, 833) == (False, False)
    assert audit.natural_input_lead(rates, ticks, 0, 1332) == (True, False)
    assert audit.natural_input_lead(rates, ticks, 0, 1333) == (True, True)
