"""Gates preserve original timing, causal ordering, true ties and missing decisions."""
import numpy as np
from decision.readout import threshold_readout
from behavioral.research.gated_readout import gated_readout


def test_zero_gate_reproduces_canonical_and_later_gate_keeps_input_onset_origin():
    t=np.arange(1000.);rates=np.zeros((1,3,1000));rates[0,0,100:200]=30;rates[0,1,400:]=30
    zero=gated_readout(rates,t,threshold_hz=25,window_ms=500,gate_fraction=0)
    for key,value in threshold_readout(rates,t).items():np.testing.assert_array_equal(zero[key],value)
    later=gated_readout(rates,t,threshold_hz=25,window_ms=500,gate_fraction=.5)
    assert later['choice'][0]==1 and later['crossing_time_ms'][0]==400 and later['neural_latency_ms'][0]==350
    changed=rates.copy();changed[0,2,700:]=100
    assert gated_readout(changed,t,threshold_hz=25,window_ms=500,gate_fraction=.5)['choice'][0]==1


def test_gate_does_not_break_ties_or_invent_zero_activity_responses():
    t=np.arange(1000.);rates=np.zeros((2,3,1000));rates[0,:2,300:]=30
    value=gated_readout(rates,t,threshold_hz=25,window_ms=500,gate_fraction=.5)
    assert value['choice'].tolist()==[-1,-1] and value['tie'].tolist()==[True,False] and value['timeout'].tolist()==[False,True]
