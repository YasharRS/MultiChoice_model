"""Check the right-edge delivery and exact expected rate-twin dose."""
from types import SimpleNamespace

import numpy as np
import pytest

from decision.config import WangConfig
from decision.conv3_binned_event_input import (
    FANOUT, NOMINAL_AMPA_JUMP, TICKS, attach_pair, paired_rate_amplitudes, pulse_amplitudes,
)


def fixture():
    config = WangConfig(3, batch_size=2, duration_ms=1051., stim_on_ms=50., stim_off_ms=1050.)
    counts = np.zeros((config.batch_size, 30, 2), dtype=np.uint16)
    counts[0, 0, 0] = 1
    counts[0, 29, 1] = 2
    weights = np.array([[.4, 0., 0.], [0., .7, 0.]])
    return config, counts, weights


def test_dose_and_target_isolation():
    config, counts, weights = fixture()
    pulses = pulse_amplitudes(config, counts, weights)
    shaped = pulses.reshape(32, config.batch_size, config.n_e)
    size = config.pool_size
    assert np.count_nonzero(shaped[1, 0, :size]) == FANOUT
    assert np.count_nonzero(shaped[30, 0, size:2*size]) == FANOUT
    assert not shaped[:, 1].any()
    assert not shaped[:, :, 3*size:].any()
    assert not shaped[[0, -1]].any()
    np.testing.assert_allclose(shaped[1, 0, :size].mean(), .4)
    np.testing.assert_allclose(shaped[30, 0, size:2*size].mean(), 1.4)
    rate = paired_rate_amplitudes(config, pulses)
    np.testing.assert_allclose(rate[1:31] * np.diff(TICKS)[:, None], pulses[1:31], rtol=1e-15)
    with pytest.raises(ValueError, match="exceeds one"):
        paired_rate_amplitudes(config, pulses, np.full((2, 30, 3), 10000.))


def test_brian_rate_and_event_clock():
    br = pytest.importorskip("brian2")
    br.set_device("runtime")
    br.start_scope()
    br.prefs.codegen.target = "numpy"
    br.defaultclock.dt = .1 * br.ms
    config, counts, weights = fixture()
    num = config.n_e * config.batch_size
    group = br.NeuronGroup(num, "gea : 1\nfit_sensory_jump : 1", name="test_conv3_targets")
    group.fit_sensory_jump = 1.5
    source = br.PoissonGroup(num, rates=0 * br.Hz, name="test_conv3_source")
    model = SimpleNamespace(config=config, E=group, objects={"stimulus_e": source})
    event, rate = attach_pair(model)
    arrivals, = (obj for obj in group.contained_objects if obj.name == "wang_conv3_event_arrivals")
    assert arrivals.clock is group.clock is source.clock
    pulse = pulse_amplitudes(config, counts, weights)
    event.values[:] = pulse
    first = np.flatnonzero(pulse[1])[0]
    last = np.flatnonzero(pulse[30])[0]
    other = config.n_e + first
    rate.values[1, other] = 1.
    states = br.StateMonitor(group, "gea", record=[first, last, other], when="end")
    spikes = br.SpikeMonitor(source)
    br.Network(group, source, states, spikes).run(config.duration_ms * br.ms, namespace={})
    np.testing.assert_array_equal(np.asarray(spikes.i), other)
    spike_ticks = np.rint(np.asarray(spikes.t / br.ms) / config.dt_ms).astype(int)
    np.testing.assert_array_equal(spike_ticks, np.arange(TICKS[0], TICKS[1]))
    for row, target, bin_index in ((0, first, 1), (1, last, 30)):
        values = np.asarray(states.gea[row])
        tick = np.flatnonzero(values)[0]
        assert tick == TICKS[bin_index]
        np.testing.assert_allclose(values[tick], pulse[bin_index, target] * 1.5 * NOMINAL_AMPA_JUMP)
    assert not np.asarray(states.gea[2]).any()
