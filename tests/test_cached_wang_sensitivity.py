import numpy as np
import pytest
from decision.extended import ExtendedCircuit
from tools.audit_cached_wang_sensitivity import changes,native_curve


def test_circuit_and_input_contrasts_are_distinguished_from_mapping_changes():
    first=dict(gain=8.,contrast=1.,window_ms=1000.,mapping_sha256='fixed',
               circuit=ExtendedCircuit().to_dict())
    second=dict(first,circuit=ExtendedCircuit(w_plus=1.4).to_dict())
    assert changes(first,second)=={'w_plus':[1.6,1.4]}
    assert changes(first,dict(first,gain=16.,window_ms=500.))=={
        'gain':[8.,16.],'window_ms':[1000.,500.]}
    with pytest.raises(ValueError,match='mapping'):
        changes(first,dict(first,mapping_sha256='different'))


def test_missing_decisions_have_no_fabricated_latency_or_rate_gap():
    rows=[dict(noise_level=.68,label=0,source_id='a',choice=0,L_s=.2,gap_hz=10.),
          dict(noise_level=.68,label=1,source_id='b',choice=1,L_s=.4,gap_hz=30.),
          dict(noise_level=.92,label=0,source_id='a',choice=-1,L_s=None,gap_hz=None),
          dict(noise_level=.92,label=1,source_id='b',choice=-1,L_s=None,gap_hz=None)]
    curves=native_curve(rows)
    assert curves[0]['neural_latency_s']==pytest.approx(.3)
    assert curves[0]['winner_runner_gap_hz']==pytest.approx(20.)
    assert curves[1]['unique_fraction']==0
    assert curves[1]['neural_latency_s'] is None
    assert curves[1]['winner_runner_gap_hz'] is None
