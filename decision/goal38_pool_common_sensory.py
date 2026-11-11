"""Pool-common sensory events using the existing full Wang PoissonGroup."""
import math

import numpy as np

from .inputs import RateSchedule


# Separate switch and common-event draws by physical replica and pool.
STREAM_DOMAIN = 0x4B33504F
PRIVATE, FORCE_QUIET, FORCE_EVENT = 0., 1., 2.
ORIGINAL_THRESHOLD = "rand() < rates * dt"
TABLE_INDEX = "(i//NE)*(K+1) + int(clip((i%NE)//NP, 0, K))"
MODE = f"pool_common_modes(t, {TABLE_INDEX})"
SENSORY_THRESHOLD = f"(int({MODE} < .5)*int({ORIGINAL_THRESHOLD}) + int({MODE} > 1.5)) > 0"


def _rate_geometry(config, schedule):
    ticks = round(config.duration_ms / config.dt_ms)
    if (not isinstance(schedule, RateSchedule) or schedule.dt_ms != config.dt_ms
            or schedule.rates_hz.shape != (ticks, config.batch_size, config.n_choices)
            or not math.isclose(ticks * config.dt_ms, config.duration_ms, rel_tol=0, abs_tol=1e-9)):
        raise ValueError("Expected the exact integration-grid sensory schedule")
    return ticks


def _sensory_ticks(config):
    start, stop = (round(time / config.dt_ms) for time in (config.stim_on_ms, config.stim_off_ms))
    if not (math.isclose(start * config.dt_ms, config.stim_on_ms, rel_tol=0, abs_tol=1e-9)
            and math.isclose(stop * config.dt_ms, config.stim_off_ms, rel_tol=0, abs_tol=1e-9)):
        raise ValueError("The paired sensory gate must align to the integration clock")
    return slice(start, stop)


def mode_table(config, schedule, rho):
    """Precompute pass-through, quiet, or event codes without consuming Brian RNG."""
    ticks = _rate_geometry(config, schedule)
    if isinstance(rho, (bool, np.bool_)) or not math.isfinite(rho) or not 0 <= rho <= 1:
        raise ValueError("Pool event-switch probability must be between zero and one")
    active = _sensory_ticks(config)
    modes = np.zeros((ticks, config.batch_size, config.n_choices + 1), dtype=np.float64)
    if rho:
        for replica in range(config.batch_size):
            for pool in range(config.n_choices):
                switch, event = (np.random.Generator(np.random.PCG64(
                    np.random.SeedSequence(config.seed, spawn_key=(STREAM_DOMAIN, replica, pool, purpose))))
                    for purpose in (0, 1))
                use_common = switch.random(ticks)[active] < rho
                probability = schedule.rates_hz[active, replica, pool] * config.dt_ms / 1000.
                shared_event = event.random(ticks)[active] < probability
                modes[active, replica, pool] = np.where(
                    use_common, np.where(shared_event, FORCE_EVENT, FORCE_QUIET), PRIVATE)
    return modes.reshape(ticks, -1)


def attach_modes(model, schedule, modes):
    """Install a dimensionless TimedArray on the original sensory source only."""
    import brian2 as br

    config = model.config
    ticks = _rate_geometry(config, schedule)
    active = _sensory_ticks(config)
    shape = (ticks, config.batch_size, config.n_choices + 1)
    if (not isinstance(modes, np.ndarray) or modes.dtype != np.float64
            or modes.shape != (ticks, config.batch_size * (config.n_choices + 1))
            or not np.isin(modes, (PRIVATE, FORCE_QUIET, FORCE_EVENT)).all()):
        raise ValueError("Expected packed float64 sensory mode codes")
    codes = modes.reshape(shape)
    if (np.any(codes[:, :, -1] != PRIVATE)
            or np.any(codes[:active.start] != PRIVATE) or np.any(codes[active.stop:] != PRIVATE)
            or np.any((codes[:, :, :-1] == FORCE_EVENT) & (schedule.rates_hz == 0.))):
        raise ValueError("A mode would enter an inactive pool, tick or zero sensory rate")
    if not np.array_equal(model.stimulus_rates.values, schedule.packed(config)):
        raise ValueError("Mode program and native physical rate table differ")
    source = model.objects["stimulus_e"]
    if (not isinstance(source, br.PoissonGroup) or source.name != "wang_input_stimulus_e"
            or source.events != {"spike": ORIGINAL_THRESHOLD}
            or "pool_common_modes" in source.namespace):
        raise ValueError("Expected the unmodified native sensory PoissonGroup")
    table = br.TimedArray(modes.copy(), dt=config.dt_ms * br.ms, name="wang_pool_common_modes")
    source.namespace = {**source.namespace, "pool_common_modes": table}
    # Integer multiplication retains one private rand() evaluation per cell
    # and tick, even when the forced result makes that draw irrelevant.
    source.events["spike"] = SENSORY_THRESHOLD
    return table
