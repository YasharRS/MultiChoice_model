import numpy as np
import pytest
from behavioral.research.locked_readout import apply_policy,validate_policy,require_row_policy,row_metadata
from behavioral.research.gated_readout import gated_readout


def test_true_dwell_is_causal_and_not_replaced_by_an_availability_gate():
    clock=np.arange(1200.);rates=np.zeros((1,3,1200));rates[0,1,200:]=35
    spec=dict(rule='sustained_same_winner',threshold_hz=30.,margin_hz=0.,dwell_ms=50.,gate_fraction=0.)
    result=apply_policy(rates,clock,spec,window_ms=1000.)
    assert result['choice'][0]==1 and result['crossing_time_ms'][0]==250 and result['dwell_start_ms'][0]==200
    assert result['neural_latency_ms'][0]==200 # relative to stimulus onset50, not dwell start
    changed=rates.copy();changed[:,:,500:]=100
    assert apply_policy(changed,clock,spec,window_ms=1000.)['crossing_time_ms'][0]==250
    with pytest.raises(ValueError,match='gate'):
        validate_policy(dict(spec,gate_fraction=.75))


def test_legacy_policy_is_exactly_the_historical_function():
    clock=np.arange(1200.);rates=np.zeros((1,3,1200));rates[0,2,100:]=35
    spec=dict(threshold_hz=30.,gate_fraction=.75)
    a=apply_policy(rates,clock,spec,window_ms=1000.)
    b=gated_readout(rates,clock,threshold_hz=30.,gate_fraction=.75,window_ms=1000.)
    assert a.keys()==b.keys()
    for key in a:np.testing.assert_array_equal(a[key],b[key])


def test_zero_and_tied_native_activity_never_acquire_a_fabricated_response():
    clock=np.arange(1200.);rates=np.zeros((2,3,1200));rates[1,:2,200:]=35
    spec=dict(rule='sustained_same_winner',threshold_hz=30.,margin_hz=0.,dwell_ms=50.,gate_fraction=0.)
    r=apply_policy(rates,clock,spec,window_ms=1000.)
    assert np.all(r['timeout']) and np.all(r['choice']==-1)


def test_repeated_outputs_bind_the_actual_sustained_policy_not_just_its_threshold():
    spec=dict(rule='sustained_same_winner',threshold_hz=30.,margin_hz=5.,dwell_ms=50.,gate_fraction=0.)
    row=dict(threshold_hz=30.,readout_gate_fraction=0.,**row_metadata(spec))
    require_row_policy(row,spec)
    with pytest.raises(ValueError,match='dwell'):
        require_row_policy(dict(row,readout_dwell_ms=100.),spec)
    with pytest.raises(ValueError,match='rule'):
        require_row_policy(dict(threshold_hz=30.,readout_gate_fraction=0.),spec)
