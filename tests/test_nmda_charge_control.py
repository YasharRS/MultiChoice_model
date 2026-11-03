from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest

from decision.config import WangConfig
from decision.nmda_charge import ExtendedCircuit, impulse_summary, charge_matched_scale, parameter_vectors
from tools.nmda_charge_graph_source import verify


def test_default_is_exact_reference_and_graph_changes_are_explicit():
    assert verify(Path(__file__).resolve().parents[1])
    assert charge_matched_scale(100.) == 1.
    assert ExtendedCircuit().nmda_conductance_scale == 1.


def test_isolated_charge_matches_but_centroid_is_allowed_to_change():
    reference = impulse_summary(100.)
    for tau in (75., 150.):
        value = impulse_summary(tau)
        gain = charge_matched_scale(tau)
        assert abs(gain*value['area_ms']/reference['area_ms']-1.) < 1e-12
        assert abs(value['centroid_ms']-reference['centroid_ms']) > 10.
        assert 0 < value['peak_gate'] < 1.


def test_per_replica_NMDA_amplitudes_reach_E_and_I_without_changing_other_parameters():
    cfg = WangConfig(3, batch_size=2)
    a = ExtendedCircuit(nmda_conductance_scale=.75)
    b = replace(a, nmda_conductance_scale=1.25)
    value = parameter_vectors(cfg, [a,b])
    assert np.all(value['nmda_e'][:1600] == .75) and np.all(value['nmda_e'][1600:] == 1.25)
    assert np.all(value['nmda_i'][:400] == .75) and np.all(value['nmda_i'][400:] == 1.25)
    assert np.all(value['wp'] == 1.6) and np.all(value['tau_nmda_ms'] == 100.)
    with pytest.raises(ValueError):
        ExtendedCircuit(nmda_conductance_scale=float('nan'))
