"""Native-clock readout. No labels, targets, fitted decisions or search code."""
from fractions import Fraction

import numpy as np


def ticks(ms):
    value = Fraction(str(ms)) * 10
    if value.denominator != 1:
        raise ValueError(f'Not on a 0.1 ms clock: {ms}')
    return int(value)


def minimum(hz, size, ms):
    """Smallest integer spike total strictly above this rate."""
    return int(Fraction(str(hz)) * size * Fraction(str(ms)) / 1000) + 1


def read_counts(counts, rule, mapping):
    """Decode a batch of native [path, population, tick] integer counts."""
    n, k, horizon = counts.shape
    size = k * 120
    width, gate, dwell, last = (ticks(rule[key + '_ms'])
                                for key in ('window', 'gate', 'dwell', 'deadline'))
    if not (k in (3, 4) and counts.dtype == np.uint16 and 0 < width <= last + 1
            and 500 <= gate <= gate + dwell <= last < horizon
            and rule['threshold_hz'] > 0 and rule['gap_hz'] >= 0):
        raise ValueError('Invalid batch or reader')
    totals = np.cumsum(counts[:, :, :last + 1], axis=2, dtype=np.int32)
    totals[:, :, width:] -= totals[:, :, :-width].copy()
    leader = totals.argmax(axis=1).astype(np.int16)
    top = totals.max(axis=1)
    np.put_along_axis(totals, leader[:, None], -1, axis=1)
    gap = top - totals.max(axis=1)
    del totals
    ok = ((top >= minimum(rule['threshold_hz'], size, rule['window_ms'])) &
          (gap >= minimum(rule['gap_hz'], size, rule['window_ms'])))
    pre = ok[:, :500].any(axis=1)
    ok[:, :gate] = False

    # Start a new clock after a disqualification or a change of leader.
    starts = np.zeros_like(ok)
    starts[:, 1:] = ok[:, 1:] & (~ok[:, :-1] | (leader[:, 1:] != leader[:, :-1]))
    clock = np.arange(last + 1, dtype=np.int32)
    elapsed = clock - np.maximum.accumulate(np.where(starts, clock, 0), axis=1)
    hits = ok & (elapsed >= dwell)
    found = hits.any(axis=1)
    at = hits.argmax(axis=1)
    rows = np.arange(n)
    choice = np.where(found, leader[rows, at], -1).astype(np.int16)

    # R10 3-class stores the unsigned leader gap at tick zero for timeouts.
    # The confidence calculation instead requires a positive *chosen* gap.
    totals50 = np.array([counts[i, :, max(0, t-499):t+1].sum(axis=1, dtype=np.int64)
                         for i, t in enumerate(at)])
    ordered = np.sort(totals50, axis=1)
    gap50 = (ordered[:, -1] - ordered[:, -2]) / (size * .05)
    chosen = totals50[rows, choice]
    totals50[rows, choice] = -1
    signed = np.where(found, (chosen - totals50.max(axis=1)) / (size * .05), np.nan)
    x = mapping['intercept'] + mapping['slope'] * np.log1p(gap50)
    confidence = np.where(signed > 0, 100 / (1 + np.exp(-x)), np.nan)
    return dict(
        choice=choice, neural_latency_ms=np.where(found, (at - 500) * .1, np.nan),
        crossing_time_ms=np.where(found, at * .1, np.nan),
        timeout=~found, tie=np.zeros(n, bool), pre_stimulus_crossing=pre,
        confidence_rate_gap_hz=np.where(found, gap[rows, at] / (size * rule['window_ms'] / 1000), np.nan),
        dwell_window_start_ms=np.where(found, (at - dwell) * .1, np.nan),
        confidence_fixed50=confidence, confidence_output_gap50_hz=gap50,
        tick=np.where(found, at, -1), signed50_hz=signed)
