"""A margin rule is a new readout family, never an arbitrary tie breaker."""
import numpy as np
import pytest
from behavioral.research.dominance_readout import dominance_readout,population_order


def run(rates,times,margin=10.):
    return dominance_readout(population_order(rates),times,threshold_hz=25.,margin_hz=margin)


def test_positive_measured_margin_can_choose_between_two_active_pools():
    times=np.arange(300.);rates=np.zeros((3,3,300));rates[0,:,100:]=np.array([70,30,0])[:,None]
    rates[1,:2,100:]=40.
    value=run(rates,times)
    assert value['choice'].tolist()==[0,-1,-1]
    assert value['timeout'].tolist()==[False,True,True] and not value['tie'].any()
    assert value['neural_latency_ms'][0]==50 and value['confidence_rate_gap_hz'][0]==40
    assert np.isnan(value['confidence_rate_gap_hz'][1:]).all()


def test_future_activity_and_other_replicas_cannot_change_an_existing_choice():
    times=np.arange(300.);rates=np.zeros((2,4,300));rates[0,2,100:]=40.
    first=run(rates,times);changed=rates.copy();changed[0,1,200:]=500.;changed[1,0,:]=500.
    later=run(changed,times)
    assert first['choice'][0]==later['choice'][0]==2
    assert first['crossing_time_ms'][0]==later['crossing_time_ms'][0]==100
    assert first['timeout'][1] and later['choice'][1]==0


def test_both_thresholds_are_strict_and_input_onset_is_preserved():
    times=np.arange(80.);rates=np.zeros((1,3,80));rates[0,0,:]=30.;rates[0,1,:]=20.
    assert run(rates,times)['timeout'][0]
    rates[0,0,60:]=30.1;result=run(rates,times)
    assert result['crossing_time_ms'][0]==60 and result['neural_latency_ms'][0]==10
    with pytest.raises(ValueError,match='positive'):run(rates,times,margin=0.)


def test_vectorized_first_dominance_matches_independent_tickwise_definition():
    rng=np.random.default_rng(0);times=np.arange(200.)
    rates=rng.integers(0,60,(5,4,200)).astype(float);rates[-1]=0.
    actual=run(rates,times,margin=20.)
    for replica in range(5):
        expected=None
        for tick,t in enumerate(times):
            if t<50:continue
            ordered=sorted(enumerate(rates[replica,:,tick]),key=lambda pair:pair[1],reverse=True)
            if ordered[0][1]>25 and ordered[0][1]-ordered[1][1]>20:
                expected=ordered[0][0],t,ordered[0][1]-ordered[1][1];break
        if expected is None:assert actual['timeout'][replica] and actual['choice'][replica]==-1
        else:
            assert (actual['choice'][replica],actual['crossing_time_ms'][replica],actual['confidence_rate_gap_hz'][replica])==expected
