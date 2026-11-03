from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np

from decision.config import WangConfig
from tools.nmda_charge_nominal_source import derive


def test_nominal_worker_has_only_declared_retained_probe_extensions():
    root = Path(__file__).resolve().parents[1]
    assert (root/'behavioral/research/nmda_charge_nominal.py').read_bytes() == derive(root)


def test_zero_native_output_is_preserved_and_nominal_inputs_are_not_amplitude_normalized(tmp_path, monkeypatch):
    from behavioral.research.nmda_charge_nominal import run_nominal_controls
    cfg = WangConfig(3, batch_size=20, seed=1729, stim_on_ms=50, stim_off_ms=1050)
    calls = []
    class Model:
        def run_args(self, schedule, parameters):
            calls.append((schedule.rates_hz.copy(), parameters))
            return {}
        def collect(self):
            return dict(pool_counts=np.zeros((20,3,30000), dtype=np.uint32), time_ms=np.arange(30000)*.1)
    monkeypatch.setitem(sys.modules, 'brian2', SimpleNamespace(device=SimpleNamespace(run=lambda **kwargs: None)))
    (tmp_path/'gpu0').mkdir()
    job = dict(nmda_area_points=[dict(tau_nmda_ms=75., nmda_conductance_scale=1.3294215237444917),
                               dict(tau_nmda_ms=150., nmda_conductance_scale=.6686569472355784)],
               decision_readout=dict(rule='gated_sustained_same_winner', threshold_hz=20.,
                                     margin_hz=0., dwell_ms=50., gate_fraction=.25))
    result = run_nominal_controls(Model(), cfg, tmp_path, 0, job)
    assert result[0]['background_crossings'] == 0
    assert result[1]['preferred_response']['eligible'] is False
    assert not calls[0][0].any()
    stimulus, parameters = calls[1]
    assert not stimulus[:500].any() and not stimulus[10500:].any()
    np.testing.assert_allclose(stimulus[500:10500].mean(axis=2), 40., rtol=0, atol=1e-12)
    assert parameters.nmda_conductance_scale == job['nmda_area_points'][0]['nmda_conductance_scale']
    for phase in ('background_control','rotating_control'):
        with np.load(tmp_path/'gpu0/nominal'/phase/'activity.npz', allow_pickle=False) as a:
            assert not a['pool_counts'].any()
