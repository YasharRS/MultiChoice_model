"""Explicit assumed embedding of 30 ordinal visual bins into 50–550 ms."""


def construct_schedule(evidence,gain_hz,*,dt_ms=.1,duration_ms=3000.,onset_ms=50.,offset_ms=550.):
    import numpy as np
    e = np.asarray(evidence,dtype=np.float64)
    if e.ndim != 3 or e.shape[1] != 30 or e.shape[2] not in (2,3,4) or not np.isfinite(e).all() or np.any(e < 0):
        raise ValueError("Expected finite nonnegative evidence [B,30,K]")
    if not np.isfinite(gain_hz) or gain_hz < 0 or not 0 <= onset_ms < offset_ms <= duration_ms or dt_ms <= 0:
        raise ValueError("Invalid gain or physical schedule")
    ticks = round(duration_ms/dt_ms)
    if not np.isclose(ticks*dt_ms,duration_ms,atol=1e-9,rtol=0):
        raise ValueError("Duration must be an integer number of simulation steps")
    boundaries = np.rint(np.linspace(onset_ms,offset_ms,31)/dt_ms).astype(int)
    if np.any(np.diff(boundaries) < 1):
        raise ValueError("Every visual bin needs at least one simulation step")
    rates = np.zeros((ticks,e.shape[0],e.shape[2]),dtype=np.float64)
    for bin_index,(start,stop) in enumerate(zip(boundaries[:-1],boundaries[1:])):
        rates[start:stop] = e[:,bin_index,:]*gain_hz
    if np.any(rates*dt_ms/1000. > 1):
        raise ValueError("Evidence gain saturates the native Bernoulli source; do not silently clip")
    return rates
