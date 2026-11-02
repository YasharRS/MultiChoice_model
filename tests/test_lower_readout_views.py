import numpy as np
import pytest
from tools.derive_lower_readout_views import project
from behavioral.research.case_locked_readout import row_metadata


def inputs():
    old = dict(rule='gated_sustained_same_winner', threshold_hz=20., margin_hz=0., dwell_ms=50., gate_fraction=0.)
    new = dict(old, threshold_hz=10.)
    counts = np.zeros((20, 3, 30000), dtype=np.uint16)
    # About10.4Hz in pool1: real low activity, not a fabricated class response.
    counts[2, 1, 500:10500:4] = 1
    raw = dict(pool_counts=counts, time_ms=np.arange(30000)*.1)
    rows = [dict(slot=2, label=0, choice=-1, tie=False, timeout=True, L_s=None, gap_hz=None,
                 threshold_hz=20., readout_gate_fraction=0., **row_metadata(old))]
    return raw, rows, old, new


def test_lower_bound_uses_wrong_native_winner_instead_of_manufacturing_correct_answers():
    raw, rows, old, new = inputs()
    result = project(raw, rows, old, new)
    assert result[0]['choice'] == 1 and result[0]['label'] == 0
    assert not result[0]['timeout'] and result[0]['L_s'] > 0
    assert result[0]['threshold_hz'] == 10.


def test_silence_stays_unanswered_and_changed_source_clock_is_rejected():
    raw, rows, old, new = inputs(); raw['pool_counts'] *= 0
    result = project(raw, rows, old, new)
    assert result[0]['choice'] == -1 and result[0]['timeout']
    assert result[0]['L_s'] is None and result[0]['gap_hz'] is None
    bad = [dict(rows[0], L_s=.3)]
    with pytest.raises(ValueError, match='clock/gap'):
        project(raw, bad, old, new)
