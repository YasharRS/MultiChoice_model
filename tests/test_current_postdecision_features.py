from copy import deepcopy
import numpy as np
import pytest
from behavioral.research.current_postdecision_features import measure


def fixture():
    counts = np.zeros((20, 3, 30000), np.uint16)
    counts[0, 0, 1001:1501] = 1
    row = dict(slot=0, choice=0, L_s=.1, gap_hz=500/12, label=0)
    return counts, np.arange(30000)*.1, row


def test_matches_causal_window_and_preserves_original_choice():
    counts, clock, row = fixture()
    counts[0, 1, 2001:2501] = 2
    original = deepcopy(row); result = measure(counts, clock, [row])
    assert row == original
    np.testing.assert_allclose(result['signed_gap_hz'][0], [500/12, -1000/12, 0])
    assert result['other_pool_leads'][0].tolist() == [False, True, False]


def test_future_events_cannot_change_earlier_samples():
    counts, clock, row = fixture()
    first = measure(counts, clock, [row])
    counts[0, 2, 1501:] = 3
    changed = measure(counts, clock, [row])
    np.testing.assert_array_equal(first['rates_hz'][:, 0], changed['rates_hz'][:, 0])
    assert not np.array_equal(first['rates_hz'][:, 1:], changed['rates_hz'][:, 1:])


def test_unavailable_late_samples_are_missing_and_never_clipped():
    counts, clock, row = fixture(); counts[:] = 0
    row.update(L_s=2.9, gap_hz=500/12)
    counts[0, 0, 29001:29501] = 1
    result = measure(counts, clock, [row])
    assert result['available'].tolist() == [[True, False, False]]
    assert np.isnan(result['signed_gap_hz'][0, 1:]).all()


def test_no_response_produces_no_confidence_observation():
    counts, clock, row = fixture(); row.update(choice=-1, L_s=None, gap_hz=None)
    result = measure(counts, clock, [row])
    assert not result['available'].any()
    assert np.isnan(result['rates_hz']).all()


def test_rejects_wrong_clock_duplicate_slots_and_mismatched_initial_gap():
    counts, clock, row = fixture()
    with pytest.raises(ValueError, match='clock'):
        measure(counts, clock+.01, [row])
    with pytest.raises(ValueError, match='slot'):
        measure(counts, clock, [row, row])
    row['gap_hz'] += 1
    with pytest.raises(ValueError, match='raw spikes'):
        measure(counts, clock, [row])


def test_four_class_chosen_pool_and_class_metadata_are_not_reassigned():
    counts = np.zeros((20, 4, 30000), np.uint16)
    counts[7, 3, 1001:1501] = 2
    row = dict(slot=7, choice=3, L_s=.1, gap_hz=1000/12, label=3)
    first = measure(counts, np.arange(30000)*.1, [row])
    row['label'] = 0
    changed = measure(counts, np.arange(30000)*.1, [row])
    np.testing.assert_array_equal(first['rates_hz'], changed['rates_hz'])
    assert changed['rates_hz'][0, 0, 3] == pytest.approx(1000/12)
