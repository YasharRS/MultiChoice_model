"""Causal diagnostic readout of full-spiking Wang population counts.

These times are neural simulation times, not measured human reaction times.
Importing this module neither imports Brian nor starts a simulation.
"""
from __future__ import annotations

import math


def pilot_conditions(n_choices, *, mean_rate_hz=40.0, coherences=(0.128, 0.256)):
    """Balanced sensory-rate cases; each favored case preserves mean drive."""
    if isinstance(n_choices, bool) or n_choices not in (2, 3, 4):
        raise ValueError("n_choices must be 2, 3 or 4")
    if not math.isfinite(mean_rate_hz) or mean_rate_hz <= 0:
        raise ValueError("mean_rate_hz must be finite and positive")
    cases = [dict(id="background_only", kind="background_only", favored_pool=None,
                  coherence=None, rates_hz=[0.0] * n_choices),
             dict(id="equal", kind="equal", favored_pool=None,
                  coherence=0.0, rates_hz=[float(mean_rate_hz)] * n_choices)]
    for coherence in coherences:
        if not math.isfinite(coherence) or not 0 < coherence < 1:
            raise ValueError("Pilot coherences must be finite fractions in (0,1)")
        for favored in range(n_choices):
            rates = [float(mean_rate_hz * (1 - coherence / (n_choices - 1)))] * n_choices
            rates[favored] = float(mean_rate_hz * (1 + coherence))
            cases.append(dict(id=f"favored_{favored + 1}_c{coherence:.3f}".replace(".", "p"),
                kind="favored", favored_pool=favored, coherence=float(coherence), rates_hz=rates))
    return cases


def causal_rates(pool_counts, *, dt_ms=0.1, pool_size=240, window_ms=50.0):
    """Return float64 rates [replica,pool,time] using only current/past counts.

    The fixed window includes zero prehistory at the beginning of a trial.
    Counts are spikes per population per integration tick, never cumulative flags.
    """
    import numpy as np

    counts = np.asarray(pool_counts)
    if (counts.ndim != 3 or any(v < 1 for v in counts.shape) or
            not np.issubdtype(counts.dtype, np.number) or not np.isfinite(counts).all() or
            np.any(counts < 0) or np.any(counts != np.floor(counts))):
        raise ValueError("Expected nonnegative integer spike counts [replica,pool,time]")
    if (not math.isfinite(dt_ms) or dt_ms <= 0 or not math.isfinite(window_ms) or window_ms <= 0 or
            isinstance(pool_size, bool) or not isinstance(pool_size, int) or pool_size < 1):
        raise ValueError("Positive physical timestep, window and integer pool size are required")
    width = round(window_ms / dt_ms)
    if width < 1 or not math.isclose(width * dt_ms, window_ms, abs_tol=1e-9, rel_tol=1e-9):
        raise ValueError("The causal window must contain an integer number of integration ticks")
    cumulative = np.cumsum(counts, axis=-1, dtype=np.float64)
    rolling = cumulative.copy()
    if width < counts.shape[-1]:
        rolling[..., width:] -= cumulative[..., :-width]
    return rolling / (pool_size * window_ms / 1000.0)


def threshold_readout(rates_hz, time_ms, *, threshold_hz=25.0, stimulus_on_ms=50.0):
    """First strict causal crossing; simultaneous first crossers remain ties.

    Choice -1 denotes no unique choice. A tie is distinct from a timeout. No
    pool-index tie breaker is used, and unanswered trials remain in denominators.
    """
    import numpy as np

    rates, times = np.asarray(rates_hz), np.asarray(time_ms, dtype=np.float64)
    if (rates.ndim != 3 or not np.isfinite(rates).all() or np.any(rates < 0) or
            times.shape != (rates.shape[-1],) or not len(times) or not np.isfinite(times).all() or
            np.any(np.diff(times) <= 0) or not math.isfinite(threshold_hz) or threshold_hz <= 0 or
            not math.isfinite(stimulus_on_ms) or stimulus_on_ms < 0):
        raise ValueError("Finite [replica,pool,time] rates and increasing physical times are required")
    n = rates.shape[0]
    choices = np.full(n, -1, dtype=np.int16)
    crossing = np.full(n, np.nan, dtype=np.float64)
    gaps = np.full(n, np.nan, dtype=np.float64)
    ties, timeout = np.zeros(n, bool), np.ones(n, bool)
    pre_stim = np.any(rates[..., times < stimulus_on_ms] > threshold_hz, axis=(1, 2))
    valid_time = times >= stimulus_on_ms
    above = (rates > threshold_hz) & valid_time[None, None, :]
    for replica in range(n):
        candidates = np.flatnonzero(np.any(above[replica], axis=0))
        if not len(candidates):
            continue
        tick = int(candidates[0])
        first = np.flatnonzero(above[replica, :, tick])
        crossing[replica], timeout[replica] = times[tick], False
        if len(first) != 1:
            ties[replica] = True
            continue
        winner = int(first[0])
        choices[replica] = winner
        competitors = np.delete(rates[replica, :, tick], winner)
        gaps[replica] = rates[replica, winner, tick] - competitors.max()
    return dict(choice=choices, crossing_time_ms=crossing,
                neural_latency_ms=crossing - stimulus_on_ms,
                confidence_rate_gap_hz=gaps, tie=ties, timeout=timeout,
                pre_stimulus_crossing=pre_stim)


def _wilson(successes, total):
    if total <= 0:
        return None
    z, p = 1.959963984540054, successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def summarize_readout(readout, n_choices, *, favored_pool=None):
    import numpy as np

    choices = np.asarray(readout["choice"])
    ties, timeout = np.asarray(readout["tie"], bool), np.asarray(readout["timeout"], bool)
    if (choices.ndim != 1 or not len(choices) or ties.shape != choices.shape or timeout.shape != choices.shape or
            np.any(ties & timeout) or np.any((choices < -1) | (choices >= n_choices)) or
            np.any((choices >= 0) & (ties | timeout)) or np.any((choices < 0) & ~(ties | timeout))):
        raise ValueError("Choices, ties and timeouts must define a complete disjoint trial outcome")
    n = len(choices)
    counts = [int(np.sum(choices == index)) for index in range(n_choices)]
    answered = sum(counts)
    latency = np.asarray(readout["neural_latency_ms"], float)
    chosen_latency = latency[choices >= 0]
    if latency.shape != choices.shape or not np.isfinite(chosen_latency).all() or np.any(chosen_latency < 0):
        raise ValueError("Unique choices require finite nonnegative neural latencies")
    result = dict(repetitions=n, choice_counts=counts, choice_probability=[v / n for v in counts],
        choice_probability_wilson95=[_wilson(v, n) for v in counts],
        conditional_choice_probability=[v / answered for v in counts] if answered else None,
        unique_choices=answered, ties=int(ties.sum()), timeouts=int(timeout.sum()),
        tie_fraction=float(ties.mean()), timeout_fraction=float(timeout.mean()),
        pre_stimulus_crossing_count=int(np.asarray(readout["pre_stimulus_crossing"], bool).sum()),
        neural_latency_ms_quantiles=np.quantile(chosen_latency, [.1, .5, .9]).tolist() if answered else None,
        timing_units="ms_from_stimulus_onset_in_simulation_not_human_RT",
        threshold_rule="first_strict_causal_rate_crossing; simultaneous_first_crossers_are_ties",
        confidence_rule="winner_minus_largest_competitor_rate_at_first_crossing; uncalibrated_Hz",
        uncertainty_note="20 repetitions are a pilot; per-class Wilson intervals are descriptive and unadjusted.")
    if favored_pool is not None:
        if isinstance(favored_pool, bool) or favored_pool not in range(n_choices):
            raise ValueError("favored_pool must index a selective population")
        result.update(favored_pool=int(favored_pool), favored_choice_fraction=counts[favored_pool] / n,
                      favored_choice_fraction_wilson95=_wilson(counts[favored_pool], n))
    return result
