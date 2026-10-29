"""Physical-time input mapping and real short SNN scheduling regressions."""
from dataclasses import replace
import importlib.util

import numpy as np
import pytest

from decision.config import WangConfig
from decision.inputs import RateSchedule
from decision.model import WangNetwork, _rate_array, build_network
from decision import timed_validation as timed


def test_schedule_copies_values_and_packs_every_replica_with_nonselective_zero():
    config = WangConfig(3, batch_size=2, duration_ms=.5)
    values = np.arange(30, dtype=float).reshape(5, 2, 3)
    schedule = RateSchedule(values)
    digest = schedule.sha256
    values[:] = -1
    assert not schedule.rates_hz.flags.writeable
    assert schedule.sha256 == digest
    packed = schedule.packed(config)
    np.testing.assert_array_equal(packed[0], [0, 1, 2, 0, 3, 4, 5, 0])
    np.testing.assert_array_equal(packed[-1], [24, 25, 26, 0, 27, 28, 29, 0])
    np.testing.assert_array_equal(_rate_array(config, schedule), packed)
    assert schedule.duration_ms == .5


@pytest.mark.parametrize("value,dt", [(np.zeros((2, 3)), .1), (np.zeros((0, 1, 3)), .1),
    (np.zeros((2, 1, 5)), .1), (np.full((2, 1, 3), -1.), .1),
    (np.full((2, 1, 3), np.nan), .1), (np.full((2, 1, 3), np.inf), .1),
    (np.full((2, 1, 3), 10001.), .1), (np.zeros((2, 1, 3)), 0.), (np.zeros((2, 1, 3)), True)])
def test_invalid_schedule_rejected(value, dt):
    with pytest.raises(ValueError):
        RateSchedule(value, dt)


def test_schedule_rejects_wrong_dt_horizon_replica_count_and_pool_count():
    config = WangConfig(3, batch_size=2, duration_ms=1.)
    for schedule in (RateSchedule(np.zeros((10, 2, 3)), .2), RateSchedule(np.zeros((9, 2, 3))),
                     RateSchedule(np.zeros((10, 1, 3))), RateSchedule(np.zeros((10, 2, 4)))):
        with pytest.raises(ValueError):
            schedule.packed(config)


def test_full_horizon_schedule_preserves_half_open_50_to_550_ms_input():
    config = WangConfig(4, batch_size=2)
    values = np.zeros((30000, 2, 4))
    values[500:5500, 0, 0] = 60
    values[500:5500, 1, 3] = 90
    packed = RateSchedule(values).packed(config)
    assert packed.shape == (30000, 10)
    np.testing.assert_array_equal(packed[:, [4, 9]], 0)
    assert packed[499].sum() == 0 and packed[500].sum() == 150
    assert packed[5499].sum() == 150 and packed[5500].sum() == 0
    assert packed[-1].sum() == 0


@pytest.mark.skipif(importlib.util.find_spec("brian2") is None, reason="Brian2 optional locally")
def test_timed_run_arguments_preserve_hz_and_fixed_compiled_shape():
    import brian2 as br
    from brian2.devices.cpp_standalone.device import CPPStandaloneDevice
    from brian2.units.fundamentalunits import get_dimensions
    config = WangConfig(3, batch_size=2, duration_ms=1.)
    initial = RateSchedule(np.zeros((10, 2, 3)))
    array = br.TimedArray(initial.packed(config) * br.Hz, dt=.1 * br.ms)
    bundle = WangNetwork(config, None, None, None, {}, array, "cuda_standalone", "population_exact", {}, {})
    changed = RateSchedule(np.arange(60).reshape(10, 2, 3))
    device = CPPStandaloneDevice()
    for value in (initial, changed, [40, 50, 60], initial):
        arguments = bundle.run_args(value)
        assert get_dimensions(arguments[array]) == get_dimensions(br.Hz)
        _, _, _, prepared = device._prepare_timed_array_run_arg(array, arguments[array])
        assert prepared.shape == (10, 8)
        np.testing.assert_array_equal(prepared[:, [3, 7]], 0)
    legacy = br.TimedArray(np.zeros((1, 8)) * br.Hz, dt=1 * br.ms)
    bundle.stimulus_rates = legacy
    with pytest.raises(ValueError, match="compiled TimedArray"):
        bundle.run_args(changed)


@pytest.mark.skipif(importlib.util.find_spec("brian2") is None, reason="Brian2 optional locally")
def test_native_constant_matches_physically_tiled_schedule():
    assert timed.constant_tiled_parity(3)["passed"]


@pytest.mark.skipif(importlib.util.find_spec("brian2") is None, reason="Brian2 optional locally")
def test_actual_timed_lookup_matches_independent_events_and_b2_isolation():
    config = WangConfig(3, batch_size=2, duration_ms=20, stim_on_ms=5, stim_off_ms=15)
    schedule, replay, e, i = timed.fixture(config)
    batch = timed._cpu_run(config, schedule, replay, e, i)
    assert timed._source_checks(batch, config, schedule)["passed"]
    explicit = timed._explicit_replay_run(config, schedule, replay, e, i)
    assert timed.compare_snapshots(explicit, timed._neural(batch))["passed"]
    for trial in (0, 1):
        isolated = timed._cpu_run(*timed._isolated_inputs(config, schedule, replay, e, i, trial))
        assert timed.compare_snapshots(timed._neural(isolated), timed._trial_snapshot(timed._neural(batch), trial, config))["passed"]
    assert np.any(batch["stimulus_spike_times_ms"] < 5)
    assert np.any(batch["stimulus_spike_times_ms"] == 15)
    assert np.any(batch["stimulus_spike_times_ms"] > 15)


@pytest.mark.skipif(importlib.util.find_spec("brian2") is None, reason="Brian2 optional locally")
def test_missing_replay_stimulus_remains_empty_but_explicit_none_uses_schedule():
    import brian2 as br
    config = WangConfig(2, batch_size=1, duration_ms=1., stim_on_ms=0., stim_off_ms=2.)
    values = np.zeros((10, 1, 2)); values[0, 0, 0] = 10000.
    schedule = RateSchedule(values)
    emitted = []
    for replay in ({}, {"stimulus_e": None}):
        bundle = build_network(config, stimulus_rates_hz=schedule, replay=replay)
        source = br.SpikeMonitor(bundle.objects["stimulus_e"])
        bundle.network.add(source)
        bundle.run()
        emitted.append(source.num_spikes)
    assert emitted == [0, config.pool_size]

