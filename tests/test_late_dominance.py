import numpy as np
from tools.audit_late_wang_dominance import late_rule
from behavioral.research.dominance_readout import population_order
from behavioral.research.gated_readout import gated_readout


def test_two_suprathreshold_pools_with_different_rates_are_a_distinct_readout_hypothesis():
    clock=np.arange(0,301,50.);rates=np.zeros((1,3,len(clock)));rates[:,0,3:]=40.;rates[:,1,3:]=32.
    old=gated_readout(rates,clock,threshold_hz=25,window_ms=100,gate_fraction=1.)
    new=late_rule(population_order(rates),clock,threshold_hz=25,window_ms=100,gate_fraction=1.,margin_hz=5.)
    assert old['tie'][0] and old['choice'][0]==-1
    assert new['choice'][0]==0 and new['neural_latency_ms'][0]==100 and new['confidence_rate_gap_hz'][0]==8.


def test_equal_or_zero_activity_never_creates_an_index_tie_break_response():
    clock=np.arange(0,301,50.)
    for rates in (np.zeros((1,3,len(clock))),np.full((1,3,len(clock)),40.)):
        r=late_rule(population_order(rates),clock,threshold_hz=25,window_ms=100,gate_fraction=1.,margin_hz=1/24)
        assert r['choice'][0]==-1 and r['timeout'][0] and np.isnan(r['neural_latency_ms'][0])


def test_readout_availability_does_not_change_the_physical_input_latency_origin():
    clock=np.arange(0,301,50.);rates=np.zeros((1,3,len(clock)));rates[:,1,1:]=40.
    r=late_rule(population_order(rates),clock,threshold_hz=25,window_ms=200,gate_fraction=.75,margin_hz=5.)
    assert r['crossing_time_ms'][0]==200 and r['neural_latency_ms'][0]==150
    assert not r['pre_stimulus_crossing'][0]
