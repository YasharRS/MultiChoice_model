"""Physical moments, unchanged reference and executable per-replica arguments."""
import numpy as np
import pytest

from decision.config import WangConfig
from decision.background_variance import (
    BackgroundVarianceCircuit, build_background_variance_network,
    parameter_vectors_background_variance)


@pytest.mark.parametrize("k", [3, 4])
def test_exact_bernoulli_moments_preserve_mean_without_clipping(k):
    cfg = WangConfig(k, batch_size=3)
    rows = [BackgroundVarianceCircuit(background_jump_scale=x) for x in (1, 1.5, 2)]
    v = parameter_vectors_background_variance(cfg, rows)
    for label, n, jump in (("background_e", 1600, .084), ("background_i", 400, .081)):
        rate = v[label + "_hz"].reshape(3, n)
        amp = v[label + "_jump"].reshape(3, n)
        p = rate * .1 / 1000
        mean = amp * p
        var = (1-p) * mean**2 + p * (amp-mean)**2
        np.testing.assert_allclose(mean, np.broadcast_to(mean[:1], mean.shape), rtol=1e-15)
        np.testing.assert_allclose(var, v[label + "_variance_step"].reshape(3,n), rtol=1e-15)
        p0 = p[0]
        np.testing.assert_allclose(var[2] / var[0], (2-p0)/(1-p0), rtol=1e-15)
        assert np.all(var[2] > var[1]) and np.all(var[1] > var[0])
        assert np.all(rate >= 0) and np.all(p <= 1)
        np.testing.assert_array_equal(amp[0], np.full(n, jump))


@pytest.mark.parametrize("value", [0, .5, 2.01, np.inf, np.nan])
def test_envelope_rejects_invalid_background_variability(value):
    with pytest.raises(ValueError):
        BackgroundVarianceCircuit(background_jump_scale=value)


def test_physical_run_args_address_each_replica_and_preserve_zero_sensory_input():
    import brian2 as br
    from brian2.devices.cpp_standalone.device import CPPStandaloneDevice
    cfg = WangConfig(3, batch_size=2, duration_ms=.1)
    model = build_background_variance_network(cfg)
    rows = [BackgroundVarianceCircuit(), BackgroundVarianceCircuit(background_jump_scale=2)]
    args = model.run_args(np.zeros(3), rows)
    device = CPPStandaloneDevice()
    prepared = {}
    for key, value in args.items():
        if key is model.stimulus_rates:
            assert np.count_nonzero(value) == 0
            continue
        _, _, _, array = device._prepare_variableview_run_arg(key, value)
        prepared[(key.group_name, key.name)] = array
    v = parameter_vectors_background_variance(cfg, rows)
    for label, n in (("background_e", 1600), ("background_i", 400)):
        syn = model.objects[label + "_connection"]
        np.testing.assert_array_equal(prepared[(syn.name, "w")], v[label + "_jump"])
        np.testing.assert_array_equal(np.asarray(syn.i[:]), np.arange(2*n))
        np.testing.assert_array_equal(np.asarray(syn.j[:]), np.arange(2*n))
        assert np.all(syn.delay[:] == 0*br.ms)
    assert len(model.E) == 3200 and len(model.I) == 800
    assert model.config == cfg
    assert not any(obj.name.startswith("wang_external") and "0_background" not in obj.name
                   and getattr(obj, "source", None) is model.objects["background_e"]
                   for obj in model.network.objects)


def test_wrong_replica_parameters_fail_before_any_updates():
    cfg = WangConfig(3, batch_size=2)
    with pytest.raises(ValueError):
        parameter_vectors_background_variance(cfg, [BackgroundVarianceCircuit()])
