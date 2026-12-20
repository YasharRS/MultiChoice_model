"""Causal delayed-gate, sustained-winner decoder of stored integer counts.

Gate changes eligibility, never the original stimulus clock or rate history.
No human labels or outcomes enter this module.
"""
from __future__ import annotations
import numpy as np


def _tick(value, dt_ms):
    result = int(round(float(value) / dt_ms))
    if abs(result * dt_ms - value) > 1e-8:
        raise ValueError('Time must be an exact native clock tick')
    return result


def prepare_ordered_runs(ordered, *, pool_size, window_ms, threshold_hz,
                         gap_hz, dt_ms=.1, original_stimulus_on_ms=50.):
    largest, runner, winner = map(np.asarray, ordered)
    if (largest.ndim != 2 or runner.shape != largest.shape or winner.shape != largest.shape
            or np.any(largest < runner) or pool_size <= 0 or window_ms <= 0
            or threshold_hz <= 0 or gap_hz < 0 or dt_ms <= 0):
        raise ValueError('Invalid ordered trajectories or physical rule')
    scale = pool_size * window_ms / 1000.
    hc = int(np.floor(threshold_hz * scale + 1e-9))
    gc = int(np.floor(gap_hz * scale + 1e-9))
    original = _tick(original_stimulus_on_ms, dt_ms)
    runs = []; prestim = []
    for top, second, leader in zip(largest, runner, winner):
        gap = top.astype(np.int32) - second
        eligible = (top > hc) & (gap > gc)
        previous_ok = np.r_[False, eligible[:-1]]
        next_ok = np.r_[eligible[1:], False]
        changed_before = np.r_[True, leader[1:] != leader[:-1]]
        changed_after = np.r_[leader[1:] != leader[:-1], True]
        begins = np.flatnonzero(eligible & (~previous_ok | changed_before))
        ends = np.flatnonzero(eligible & (~next_ok | changed_after))
        assert len(begins) == len(ends) and np.all(ends >= begins)
        runs.append((begins, ends))
        prestim.append(bool(eligible[:original].any()))
    return dict(runs=runs, pre_stimulus_crossing=np.asarray(prestim),
        scale=scale, shape=largest.shape,
        parameters=(float(pool_size), float(window_ms), float(threshold_hz), float(gap_hz), float(dt_ms), float(original_stimulus_on_ms)))


def decode_ordered(ordered, *, pool_size, window_ms, threshold_hz, gap_hz,
                   gate_ms, dwell_ms, dt_ms=.1, original_stimulus_on_ms=50.,
                   prepared=None):
    """First END of a fully qualifying same-winner dwell after the gate.

    Dwell 0 is the instantaneous first qualifying crossing. Strict rate/gap
    tests apply at every sample including both dwell endpoints. A tie, rate/gap
    dip, or winning-population change interrupts the qualifying interval.
    """
    largest, runner, winner = map(np.asarray, ordered)
    parameters = (float(pool_size), float(window_ms), float(threshold_hz), float(gap_hz), float(dt_ms), float(original_stimulus_on_ms))
    if prepared is None:
        prepared = prepare_ordered_runs(ordered, pool_size=pool_size, window_ms=window_ms,
            threshold_hz=threshold_hz, gap_hz=gap_hz, dt_ms=dt_ms,
            original_stimulus_on_ms=original_stimulus_on_ms)
    if prepared['parameters'] != parameters or prepared['shape'] != largest.shape:
        raise ValueError('Prepared intervals belong to another physical rule')
    gate, dwell, original = (_tick(v, dt_ms) for v in (gate_ms, dwell_ms, original_stimulus_on_ms))
    if gate < original or gate >= largest.shape[1] or dwell < 0:
        raise ValueError('Gate must follow original stimulus onset; dwell nonnegative')
    n = len(largest)
    result = dict(choice=np.full(n, -1, np.int16), neural_latency_ms=np.full(n, np.nan),
        crossing_time_ms=np.full(n, np.nan), timeout=np.ones(n, bool), tie=np.zeros(n, bool),
        pre_stimulus_crossing=prepared['pre_stimulus_crossing'].copy(),
        confidence_rate_gap_hz=np.full(n, np.nan), dwell_window_start_ms=np.full(n, np.nan))
    for i, (begins, ends) in enumerate(prepared['runs']):
        possible = np.maximum(begins, gate) + dwell
        candidates = np.flatnonzero(possible <= ends)
        if not len(candidates):
            continue
        at = int(possible[candidates[0]])
        result['choice'][i] = winner[i, at]
        result['timeout'][i] = False
        result['crossing_time_ms'][i] = at * dt_ms
        result['neural_latency_ms'][i] = (at - original) * dt_ms
        result['confidence_rate_gap_hz'][i] = (int(largest[i, at]) - int(runner[i, at])) / prepared['scale']
        result['dwell_window_start_ms'][i] = (at - dwell) * dt_ms
    return result
