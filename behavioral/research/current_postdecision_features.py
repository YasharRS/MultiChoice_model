"""Sample causal population rates without revising a previously made choice.

Delays are modeled neural time after the recorded decision, not human RT or DT.
Unavailable late samples and missing original choices remain missing.
"""
import math
import numpy as np

DELAYS_MS = (0., 100., 250.)


def measure(counts, clock, rows, delays_ms=DELAYS_MS):
    counts, clock = np.asarray(counts), np.asarray(clock)
    if (counts.ndim != 3 or counts.shape[0] != 20 or counts.shape[1] not in (3, 4)
            or counts.shape[2] != 30000 or counts.dtype.kind not in 'iu'
            or np.any(counts < 0) or np.any(counts > 240)
            or clock.shape != (30000,) or not np.allclose(clock, np.arange(30000)*.1, rtol=0, atol=1e-8)):
        raise ValueError('Actual full20x2000 native counts and0.1ms clock required')
    delays = np.asarray(delays_ms, float)
    if (delays.ndim != 1 or not len(delays) or delays[0] != 0 or not np.isfinite(delays).all()
            or np.any(delays < 0) or np.any(np.diff(delays) <= 0)
            or not np.allclose(delays/.1, np.rint(delays/.1), rtol=0, atol=1e-8)):
        raise ValueError('Ordered nonnegative native-grid delays starting at zero required')
    shape = (len(rows), len(delays)); k = counts.shape[1]
    rate = np.full((*shape, k), np.nan); margin = np.full(shape, np.nan)
    available = np.zeros(shape, bool); switched = np.zeros(shape, bool)
    slots = [int(r['slot']) for r in rows]
    if len(set(slots)) != len(slots) or any(s != r['slot'] or not 0 <= s < 20 for s, r in zip(slots, rows)):
        raise ValueError('One canonical image/replica per physical slot required')
    for n, (slot, row) in enumerate(zip(slots, rows)):
        choice = row['choice']
        if choice < 0:
            continue
        if choice != int(choice) or not 0 <= choice < k:
            raise ValueError('Original class response outside this task')
        latency, recorded_gap = row.get('L_s'), row.get('gap_hz')
        if (latency is None or recorded_gap is None or not np.isfinite([latency, recorded_gap]).all()
                or latency < 0 or recorded_gap <= 0):
            raise ValueError('A unique original decision needs its finite native latency and positive gap')
        for d, delay in enumerate(delays):
            when = 50. + float(latency)*1000 + float(delay)
            tick = int(round(when/.1))
            if tick >= len(clock):
                continue
            if tick < 0 or not math.isclose(clock[tick], when, abs_tol=1e-7):
                raise ValueError('Recorded decision/delay is not on the actual native clock')
            # Fixed50ms denominator, matching the existing causal_rates rule.
            rates = counts[slot, :, max(0, tick-499):tick+1].sum(axis=1, dtype=np.float64)/12.
            other = float(np.delete(rates, choice).max())
            gap = float(rates[choice]-other)
            if d == 0 and not math.isclose(gap, recorded_gap, rel_tol=1e-10, abs_tol=1e-8):
                raise ValueError('Original unique choice/gap does not reproduce from its raw spikes')
            rate[n, d] = rates; margin[n, d] = gap; available[n, d] = True
            switched[n, d] = gap < 0
        if not available[n, 0]:
            raise ValueError('The original decision must remain inside the saved simulation')
    return dict(rates_hz=rate, signed_gap_hz=margin, available=available,
                other_pool_leads=switched, delays_ms=delays)
