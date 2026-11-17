"""Protocol and small real-network checks, without long experiments or GPU jobs."""

import importlib.util
from dataclasses import asdict, replace
import numpy as np
import pytest
from decision.config import WangConfig
from decision.model import WangNetwork, _rate_array, build_network


@pytest.mark.parametrize("k,nonselective", [(2,1120),(3,880),(4,640)])
def test_full_size_and_source_weight_rule(k, nonselective):
    c = WangConfig(k)
    assert (c.n_e, c.n_i, c.pool_size, c.n_nonselective) == (1600,400,240,nonselective)
    assert c.w_minus == pytest.approx(0.8941176470588236)
    assert c.to_dict()["refractory_voltage"].startswith("integrates")


@pytest.mark.parametrize("k,total,expected", [(3, 3000, (2400, 600, 360, 1320)), (4, 4000, (3200, 800, 480, 1280))])
def test_enlarged_config_preserves_legacy_digests_and_has_distinct_geometry(k, total, expected):
    base = WangConfig(k)
    enlarged = WangConfig(k, total_neurons=total)
    legacy_fields = dict(n_choices=k, batch_size=20, dt_ms=.1, duration_ms=3000.,
                         stim_on_ms=50., stim_off_ms=2000., seed=1729)
    assert asdict(base) == legacy_fields and "total_neurons" not in base.to_dict()
    assert hash(base) == hash(tuple(legacy_fields.values()))
    assert (enlarged.n_e, enlarged.n_i, enlarged.pool_size, enlarged.n_nonselective) == expected
    assert enlarged.to_dict()["total_neurons"] == total
    assert enlarged.w_minus == base.w_minus
    assert enlarged != base and len({base, enlarged}) == 2
    assert replace(enlarged, batch_size=2).total_neurons == total


@pytest.mark.parametrize("kwargs", [{"n_choices":1},{"n_choices":3,"batch_size":0},
    {"n_choices":3,"dt_ms":.3},{"n_choices":3,"seed":-1},
    {"n_choices":3,"duration_ms":float("nan")},{"n_choices":3,"dt_ms":.5},
    {"n_choices":2,"total_neurons":3000},{"n_choices":3,"total_neurons":4000},
    {"n_choices":4,"total_neurons":3000},{"n_choices":3,"total_neurons":3000.0}])
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        WangConfig(**kwargs)


def test_rate_shape_preserves_trial_pool_mapping():
    c = WangConfig(3,batch_size=2)
    a = _rate_array(c, [[1,2,3],[4,5,6]])
    np.testing.assert_array_equal(a, [[1,2,3,0,4,5,6,0]])
    np.testing.assert_array_equal(_rate_array(c,[7,8,9]), [[7,8,9,0,7,8,9,0]])
    with pytest.raises(ValueError):
        _rate_array(c,[[1,2,3,4,5,6,7,8]])
    with pytest.raises(ValueError):
        _rate_array(c,[1,float("nan"),3])


@pytest.mark.parametrize("k", [3, 4])
@pytest.mark.skipif(importlib.util.find_spec("brian2") is None, reason="Brian2 optional locally")
def test_standalone_run_args_keep_hz_for_nonzero_conditions_after_background(k):
    import brian2 as br
    from brian2.devices.cpp_standalone.device import CPPStandaloneDevice
    from brian2.units.fundamentalunits import get_dimensions
    from decision.readout import pilot_conditions

    config = WangConfig(k)
    rates = br.TimedArray(np.zeros((1, config.batch_size * (k + 1))) * br.Hz,
                          dt=config.duration_ms * br.ms)
    bundle = WangNetwork(config, None, None, None, {}, rates,
                         "cuda_standalone", "population_exact", {}, {})
    device = CPPStandaloneDevice()
    cases = pilot_conditions(k)
    # Exercise the actual inherited Brian API that accepted v1's dimensionless
    # zero array but rejected its next 40 Hz condition before launching CUDA.
    for case in cases + cases[:1]:
        arguments = bundle.run_args(case["rates_hz"])
        value = arguments[rates]
        assert get_dimensions(value) == get_dimensions(br.Hz)
        _, _, _, prepared = device._prepare_timed_array_run_arg(rates, value)
        np.testing.assert_array_equal(prepared, _rate_array(config, case["rates_hz"]))
    np.testing.assert_array_equal(rates.values, 0)


@pytest.mark.skipif(importlib.util.find_spec("brian2") is None, reason="Brian2 optional locally")
def test_batch_replay_causality_and_no_cross_trial_arrivals():
    import brian2 as br
    c = WangConfig(3,batch_size=2,duration_ms=1)
    # One forced E spike in trial 0; trial 1 is at rest with no external noise.
    model = build_network(c,replay={},monitor_state={"e":[0,240,1600],"i":[0,400]})
    model.E.V = -70*br.mV
    model.I.V = -70*br.mV
    model.E.V[0] = -49*br.mV
    model.run()
    state = model.monitors["excitatory_state"]
    np.testing.assert_allclose(np.asarray(state.gea[2]),0,atol=0)
    np.testing.assert_allclose(np.asarray(state.gen[2]),0,atol=0)
    np.testing.assert_allclose(np.asarray(state.V[2]/br.mV),-70,atol=1e-12)
    assert np.asarray(state.gea[0])[4] == 0
    assert np.asarray(state.gea[0])[5] == pytest.approx(c.w_plus*.05/25)
    assert np.asarray(state.gea[1])[5] == pytest.approx(c.w_minus*.05/25)
    result = model.collect()
    assert result["pool_counts"].shape == (2,3,10)
    assert result["pool_counts"][0,0,0] == 1
    assert result["pool_counts"][1].sum() == 0


@pytest.mark.skipif(importlib.util.find_spec("brian2") is None, reason="Brian2 optional locally")
def test_native_replicas_are_not_copies_and_seed_rebuild_reproduces():
    c = WangConfig(2,batch_size=2,duration_ms=.3)
    first = build_network(c)
    first.run()
    a = np.asarray(first.E.gea[:]).copy()
    assert not np.array_equal(a[:1600],a[1600:])
    second = build_network(c)
    second.run()
    np.testing.assert_array_equal(np.asarray(second.E.gea[:]),a)


@pytest.mark.skipif(importlib.util.find_spec("brian2") is None, reason="Brian2 optional locally")
def test_limited_raster_matches_emitted_spikes_and_does_not_record_other_trials():
    import brian2 as br
    c = WangConfig(2,batch_size=2,duration_ms=3)
    model = build_network(c,replay={})
    full = br.SpikeMonitor(model.E)
    model.network.add(full)
    model.E.V = -70*br.mV
    model.I.V = -70*br.mV
    model.E.V[[0,1,1599,1600,1601,3199]] = -49*br.mV
    model.run()
    selected = np.asarray(full.i[:]) < c.n_e
    raster = model.collect()["raster"]
    np.testing.assert_array_equal(raster["indices"],np.asarray(full.i[:])[selected])
    np.testing.assert_array_equal(raster["times_ms"],np.asarray(full.t[:]/br.ms)[selected])
    assert np.asarray(full.i[:]).max() >= 1600
    assert raster["trial_ids"].max() == 0
    assert raster["pool_ids"].max() <= c.n_choices
    assert raster["pool_ids"][raster["indices"] == 1599].tolist() == [c.n_choices]
