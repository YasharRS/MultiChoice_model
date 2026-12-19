"""Causal, same-winner rate/gap/dwell decoding of saved population counts.

No labels, noise levels or human outcomes enter these functions. All rate and
gap comparisons use integer spike counts. A dwell is reported at its END.
The older absolute-first-crossing observer remains in readout.py unchanged.
"""
import numpy as np
from scipy.ndimage import minimum_filter1d

DT_MS = .1
GATE_TICK = 500


def ordered_counts(counts, window_ms):
    counts = np.asarray(counts)
    ticks = int(round(window_ms / DT_MS))
    if (counts.ndim != 3 or not np.issubdtype(counts.dtype, np.integer)
            or counts.min() < 0 or ticks < 1
            or abs(ticks * DT_MS - window_ms) > 1e-8):
        raise ValueError('Nonnegative integer population counts and an exact clock window required')
    rates = np.cumsum(counts, axis=-1, dtype=np.int32)
    if ticks < rates.shape[-1]:
        rates[..., ticks:] -= rates[..., :-ticks].copy()
    winner = rates.argmax(axis=1).astype(np.int16)
    largest = np.take_along_axis(rates, winner[:, None, :], axis=1)[:, 0]
    # Do not sort all populations or keep another full-size rate tensor.
    np.put_along_axis(rates, winner[:, None, :], -1, axis=1)
    runner = rates.max(axis=1)
    return largest, runner, winner


def _count_boundary(hz, scale):
    # Strict integer count > physical boundary, including exact equality.
    return np.floor(np.asarray(hz, float) * scale + 1e-9).astype(np.int64)


def decode_grid(ordered, *, pool_size, window_ms, thresholds_hz,
                gaps_hz, dwells_ms, gate_tick=GATE_TICK):
    """Decode a Cartesian grid without scanning time once per threshold.

    At every tick the unique leader must exceed the absolute rate threshold
    AND the leader/runner gap. It must remain the same leader throughout the
    observed dwell. Ties interrupt stability. Gap=0 still requires a unique
    leader; that differs explicitly from the legacy observer's threshold ties.
    Pre-stimulus flags conservatively mark ANY instantaneous rate+gap crossing,
    matching the earlier sustained-readout diagnostic, even before a full dwell.
    """
    largest, runner, winner = map(np.asarray, ordered)
    if (largest.ndim != 2 or runner.shape != largest.shape or winner.shape != largest.shape
            or np.any(runner < 0) or np.any(largest < runner)
            or gate_tick < 0 or gate_tick >= largest.shape[1]):
        raise ValueError('Ordered trajectories and an in-range causal gate required')
    hs = np.asarray(thresholds_hz, float)
    gs = np.asarray(gaps_hz, float)
    ds = np.asarray(dwells_ms, float)
    if (not len(hs) or not len(gs) or not len(ds) or pool_size <= 0
            or window_ms <= 0 or not np.isfinite(np.r_[hs, gs, ds]).all()
            or np.any(hs <= 0) or np.any(gs < 0) or np.any(ds < 0)):
        raise ValueError('Positive thresholds/window and nonnegative gaps/dwells required')
    scale = pool_size * window_ms / 1000.
    hc, gc = _count_boundary(hs, scale), _count_boundary(gs, scale)
    configs = [dict(family='causal_same_winner', window_ms=float(window_ms),
                    threshold_hz=float(h), gap_hz=float(g), dwell_ms=float(d))
               for d in ds for g in gs for h in hs]
    shape = (len(configs), len(largest))
    result = dict(choice=np.full(shape, -1, np.int16),
                  neural_latency_ms=np.full(shape, np.nan),
                  crossing_time_ms=np.full(shape, np.nan),
                  timeout=np.ones(shape, bool), tie=np.zeros(shape, bool),
                  pre_stimulus_crossing=np.zeros(shape, bool),
                  confidence_rate_gap_hz=np.full(shape, np.nan),
                  dwell_window_start_ms=np.full(shape, np.nan))
    gap = largest - runner
    clock = np.arange(largest.shape[1], dtype=np.int32)[None, :]
    restart = np.ones_like(gap, bool)
    restart[:, 1:] = (winner[:, 1:] != winner[:, :-1]) | (gap[:, :-1] <= 0)
    starts = np.maximum.accumulate(np.where(restart | (gap <= 0), clock, 0), axis=1)
    starts = np.maximum(starts, gate_tick)
    for di, d in enumerate(ds):
        dwell_ticks = int(round(d / DT_MS))
        if abs(dwell_ticks * DT_MS - d) > 1e-8:
            raise ValueError('Dwell must be an exact number of simulation ticks')
        length = dwell_ticks + 1  # End minus beginning must span the full dwell.
        if length == 1:
            min_rate, min_gap = largest, gap
        else:
            kwargs = dict(size=length, axis=-1, origin=(length-1)//2,
                          mode='constant', cval=0)
            min_rate = minimum_filter1d(largest, **kwargs)
            min_gap = minimum_filter1d(gap, **kwargs)
        stable = ((clock - starts) >= dwell_ticks) & (gap > 0)
        for gi, gcount in enumerate(gc):
            base = (di * len(gs) + gi) * len(hs)
            valid = stable & (min_gap > gcount)
            for trial in range(len(largest)):
                pre = ((gap[trial, :gate_tick] > gcount)
                       & (largest[trial, :gate_tick] > 0))
                pre_peak = int(largest[trial, :gate_tick][pre].max()) if pre.any() else 0
                result['pre_stimulus_crossing'][base:base+len(hs), trial] = pre_peak > hc
                envelope = np.maximum.accumulate(np.where(
                    valid[trial, gate_tick:], min_rate[trial, gate_tick:], 0))
                positions = np.r_[0, np.flatnonzero(np.diff(envelope) > 0)+1]
                levels = envelope[positions]
                found = np.searchsorted(levels, hc, side='right')
                ok = np.flatnonzero(found < len(levels))
                if not len(ok):
                    continue
                at = positions[found[ok]] + gate_tick
                ix = base + ok
                result['choice'][ix, trial] = winner[trial, at]
                result['timeout'][ix, trial] = False
                result['crossing_time_ms'][ix, trial] = at * DT_MS
                result['neural_latency_ms'][ix, trial] = (at-gate_tick) * DT_MS
                result['confidence_rate_gap_hz'][ix, trial] = gap[trial, at] / scale
                result['dwell_window_start_ms'][ix, trial] = (at-dwell_ticks) * DT_MS
    return configs, result
