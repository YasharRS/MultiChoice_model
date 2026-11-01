import numpy as np
import pytest
from behavioral.research import locked_readout as preserved
from behavioral.research.case_locked_readout import apply_policy,validate_policy,row_metadata,require_row_policy
from behavioral.research.dominance_readout import population_order
from behavioral.research.gated_sustained_readout import evaluate_gated


def policy(gate=.5,**changed):
    return dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=gate,**changed)


def equal_fields(actual,expected):
    assert actual.keys()==expected.keys()
    for field in expected:np.testing.assert_array_equal(actual[field],expected[field])


def test_gated_dispatch_reproduces_every_existing_causal_algorithm_field_at_point1ms():
    clock=np.arange(10001,dtype=float)/10;rates=np.zeros((3,3,len(clock)))
    rates[0,1,clock>=60]=35.;rates[2,:2,clock>=60]=35.
    spec=policy();actual=apply_policy(rates,clock,spec,window_ms=500.)
    raw=evaluate_gated(population_order(rates),clock,[dict(spec,id='locked')],window_ms=500.,stimulus_on_ms=50.)
    equal_fields(actual,{key:value[0] for key,value in raw.items()})
    assert actual['choice'][0]==1
    assert actual['availability_gate_ms'][0]==pytest.approx(300.)
    assert actual['dwell_start_ms'][0]==pytest.approx(300.)
    assert actual['crossing_time_ms'][0]==pytest.approx(350.)
    assert actual['neural_latency_ms'][0]==pytest.approx(300.)
    assert not actual['pre_stimulus_crossing'][0]
    assert (actual['choice'][1:]==-1).all() and actual['timeout'][1:].all()


@pytest.mark.parametrize('spec',[
    dict(threshold_hz=30.,gate_fraction=.75),
    dict(rule='legacy_threshold_gate',threshold_hz=30.,gate_fraction=.75,dwell_ms=0.,margin_hz=None),
    dict(rule='sustained_same_winner',threshold_hz=20.,gate_fraction=0.,dwell_ms=100.,margin_hz=5.),
])
def test_existing_rules_delegate_without_field_or_numerical_changes(spec):
    clock=np.arange(1200.);rates=np.zeros((2,3,len(clock)));rates[:,2,clock>=100]=35.
    equal_fields(apply_policy(rates,clock,spec,window_ms=1000.),
                 preserved.apply_policy(rates,clock,spec,window_ms=1000.))
    assert validate_policy(spec)==preserved.validate_policy(spec)
    assert row_metadata(spec)==preserved.row_metadata(spec)


def test_zero_gate_is_the_existing_sustained_rule_and_future_cannot_backdate_a_choice():
    clock=np.arange(1001.);rates=np.zeros((1,3,len(clock)));rates[0,1,clock>=100]=35.
    spec=policy(0.)
    actual=apply_policy(rates,clock,spec,window_ms=500.)
    old=preserved.apply_policy(rates,clock,dict(spec,rule='sustained_same_winner'),window_ms=500.)
    assert set(actual)==set(old)|{'availability_gate_ms'}
    for field in old:np.testing.assert_array_equal(actual[field],old[field])
    assert actual['crossing_time_ms'][0]==150. and actual['neural_latency_ms'][0]==100.
    future=rates.copy();future[0,0,clock>=400]=100.
    equal_fields(apply_policy(future,clock,spec,window_ms=500.),actual)
    later=np.zeros_like(rates);later[0,2,clock>=600]=40.
    result=apply_policy(later,clock,policy(),window_ms=500.)
    assert result['dwell_start_ms'][0]==600. and result['crossing_time_ms'][0]==650.
    assert result['neural_latency_ms'][0]==600.


@pytest.mark.parametrize('change',[
    {'threshold_hz':11.},{'threshold_hz':float('nan')},{'threshold_hz':20.+0j},{'gate_fraction':.3},
    {'gate_fraction':float('nan')},{'gate_fraction':True},{'dwell_ms':25.},
    {'dwell_ms':-50.},{'margin_hz':10.},{'margin_hz':None},{'rule':'unregistered_rule'},
])
def test_unregistered_configs_are_explicit_errors(change):
    spec=policy();spec.update(change)
    with pytest.raises(ValueError):validate_policy(spec)


def test_invalid_clock_or_input_window_is_not_silently_adjusted():
    clock=np.arange(1001.);rates=np.zeros((1,3,len(clock)))
    with pytest.raises(ValueError,match='outside'):apply_policy(rates,clock,policy(),window_ms=2500.)
    with pytest.raises(ValueError):apply_policy(rates,clock,policy(),window_ms=-500.)
    with pytest.raises(ValueError):apply_policy(rates[:,:,:-1],clock,policy(),window_ms=500.)


def test_saved_rows_bind_rule_dwell_margin_and_actual_availability():
    spec=policy();row=dict(threshold_hz=20.,readout_gate_fraction=.5,**row_metadata(spec))
    require_row_policy(row,spec)
    for changed in ({'readout_gate_fraction':0.},{'readout_rule':'legacy_threshold_gate'},
                    {'readout_dwell_ms':100.},{'readout_margin_hz':5.}):
        with pytest.raises(ValueError):require_row_policy(dict(row,**changed),spec)
