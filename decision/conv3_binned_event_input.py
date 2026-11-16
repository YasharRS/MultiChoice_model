"""Replay observed coarse Conv3 events as sparse additive sensory AMPA arrivals.

Counts become available at the end of each recorded bin. No location within a
pooled region, or arrival tick within a bin, is inferred. The original sensory
Poisson group remains active with its usual random stream and can carry the
reference part of a mixture. The direct part uses no simulation randomness.
"""
import math

import numpy as np


TICKS = np.rint(np.linspace(50., 1050., 31) / .1).astype(np.int64)
TICKS.setflags(write=False)
FANOUT = 120
ROUTING_SEED = 0x434F4E56
NOMINAL_AMPA_JUMP = 2.1 / 25.
ORIGINAL_THRESHOLD = "rand() < rates * dt"


def _clock(config, tick_edges):
    edges = np.asarray(tick_edges)
    ticks = round(config.duration_ms / config.dt_ms)
    if (edges.dtype.kind not in "iu" or not np.array_equal(edges, TICKS)
            or config.dt_ms != .1 or config.stim_on_ms != 50. or config.stim_off_ms != 1050.
            or ticks <= int(TICKS[-1])
            or not math.isclose(ticks * config.dt_ms, config.duration_ms, rel_tol=0., abs_tol=1e-9)):
        raise ValueError("Exact 30-bin Conv3 clock and a full final sensory arrival are required")
    return ticks


def zero_pulses(config):
    """Compact dimensionless event-equivalent increments for each E cell."""
    _clock(config, TICKS)
    return np.zeros((32, config.batch_size * config.n_e), dtype=np.float64)


def _routing(weights, pool_size):
    """Fixed independently selected target subsets, retaining the pool mean."""
    if pool_size != 240:
        raise ValueError("Expected the original 240-neuron selective populations")
    features, choices = weights.shape
    route = np.zeros((features, choices, pool_size), dtype=np.float64)
    for feature in range(features):
        for choice in range(choices):
            if weights[feature, choice] == 0.:
                continue
            rng = np.random.default_rng(np.random.SeedSequence(ROUTING_SEED, spawn_key=(feature, choice)))
            targets = rng.choice(pool_size, FANOUT, replace=False)
            route[feature, choice, targets] = weights[feature, choice] * (pool_size / FANOUT)
    return route


def pulse_amplitudes(config, event_counts, event_weights, tick_edges=TICKS, *, gain=1.):
    """Convert [replica,bin,feature] counts and [feature,pool] weights to pulses.

    Row 0 is the no-arrival sentinel. Rows 1–30 deliver bins 0–29 at the
    corresponding ending edge. Row 31 is reserved and remains zero.
    """
    _clock(config, tick_edges)
    counts, weights = np.asarray(event_counts), np.asarray(event_weights)
    if (counts.dtype != np.uint16 or counts.ndim != 3 or counts.shape[:2] != (config.batch_size, 30)
            or counts.shape[-1] == 0 or weights.dtype != np.float64
            or weights.shape != (counts.shape[-1], config.n_choices)
            or np.any(counts.sum(axis=1, dtype=np.uint32) > 25)
            or not np.isfinite(weights).all() or np.any(weights < 0.)
            or isinstance(gain, (bool, np.bool_)) or not math.isfinite(gain) or gain < 0.):
        raise ValueError("Expected authentic pooled first-event counts and finite nonnegative weights")
    route = _routing(weights * gain, config.pool_size)
    selected = (counts @ route.reshape(len(weights), -1)).reshape(
        config.batch_size, 30, config.n_choices, config.pool_size)
    expected = counts @ (weights * gain)
    np.testing.assert_allclose(selected.mean(axis=-1), expected, rtol=1e-14, atol=1e-13)
    # The paired rate twin could deliver at most one sensory event per tick.
    limit = np.diff(TICKS)[None, :, None, None]
    if not np.isfinite(selected).all() or np.any(selected > limit):
        raise ValueError("A target's binned charge exceeds the native per-bin event capacity")
    values = zero_pulses(config)
    values[1:31].reshape(30, config.batch_size, config.n_e)[:, :, :config.n_choices * config.pool_size] = (
        selected.reshape(config.batch_size, 30, -1).transpose(1, 0, 2))
    return values


def paired_rate_amplitudes(config, pulses, baseline_hz=None):
    """Match routed event dose at every target in expectation over each bin."""
    values = np.asarray(pulses)
    if (values.shape != zero_pulses(config).shape or values.dtype != np.float64
            or np.any(values < 0.) or not np.isfinite(values).all()
            or np.any(values[[0, -1]])):
        raise ValueError("Expected valid routed Conv3 pulse amplitudes")
    selected = config.n_choices * config.pool_size
    probability = values.copy()
    probability[1:31] /= np.diff(TICKS)[:, None]
    shaped = probability.reshape(32, config.batch_size, config.n_e)
    if np.any(shaped[:, :, selected:]) or np.any(probability > 1.):
        raise ValueError("Routed rate must address only selective target cells at valid probabilities")
    if baseline_hz is not None:
        baseline = np.asarray(baseline_hz, dtype=np.float64)
        if (baseline.shape != (config.batch_size, 30, config.n_choices)
                or np.any(baseline < 0.) or not np.isfinite(baseline).all()):
            raise ValueError("Expected the matching conventional Poisson bins")
        routed = shaped[1:31, :, :selected].reshape(30, config.batch_size, config.n_choices, -1)
        maximum = routed.max(axis=-1).transpose(1, 0, 2) + baseline * (config.dt_ms / 1000.)
        if np.any(maximum > 1.):
            raise ValueError("Combined routed and conventional sensory probability exceeds one")
    return probability


def attach(model):
    """Attach one zero-initialized compact TimedArray before first model.run()."""
    import brian2 as br

    config = model.config
    ticks = _clock(config, TICKS)
    if "conv3_event_slot" in model.E.namespace or "conv3_event_values" in model.E.namespace:
        raise ValueError("Direct Conv3 input is already attached")
    values = br.TimedArray(zero_pulses(config), dt=config.dt_ms * br.ms, name="wang_conv3_event_values")
    slots = np.zeros(ticks, dtype=np.float64)
    slots[TICKS[1:]] = np.arange(1, 31, dtype=np.float64)
    slot_array = br.TimedArray(slots, dt=config.dt_ms * br.ms, name="wang_conv3_event_slot")
    model.E.namespace = {**model.E.namespace, "conv3_event_slot": slot_array, "conv3_event_values": values,
                         "conv3_ampa_jump": NOMINAL_AMPA_JUMP}
    sensory_scale = "*fit_sensory_jump" if "fit_sensory_jump" in model.E.variables else ""
    # Brian2CUDA consumes one shared RNG buffer step per network clock.
    # Use the existing neuron clock even when a new clock would have the same dt.
    model.E.run_regularly(
        f"gea += conv3_ampa_jump{sensory_scale} * conv3_event_values(conv3_event_slot(t) * dt, i)",
        clock=model.E.clock, when="synapses", order=1, name="wang_conv3_event_arrivals",
    )
    return values


def attach_pair(model):
    """Attach direct events and a spatially identical within-bin Poisson twin."""
    import brian2 as br

    config = model.config
    ticks = _clock(config, TICKS)
    stimulus = model.objects["stimulus_e"]
    if (not isinstance(stimulus, br.PoissonGroup) or stimulus.events != {"spike": ORIGINAL_THRESHOLD}
            or "conv3_rate_slot" in stimulus.namespace):
        raise ValueError("Expected the unchanged native sensory RNG and one-to-one Poisson graph")
    event_values = attach(model)
    rate_values = br.TimedArray(zero_pulses(config), dt=config.dt_ms * br.ms, name="wang_conv3_rate_values")
    slots = np.zeros(ticks, dtype=np.float64)
    slots[TICKS[0]:TICKS[-1]] = np.repeat(np.arange(1, 31, dtype=np.float64), np.diff(TICKS))
    slot_array = br.TimedArray(slots, dt=config.dt_ms * br.ms, name="wang_conv3_rate_slot")
    stimulus.namespace = {**stimulus.namespace, "conv3_rate_slot": slot_array, "conv3_rate_values": rate_values}
    # Retain the original code object's single rand() sample per target and tick.
    stimulus.events["spike"] = ORIGINAL_THRESHOLD + " + conv3_rate_values(conv3_rate_slot(t) * dt, i)"
    return event_values, rate_values
