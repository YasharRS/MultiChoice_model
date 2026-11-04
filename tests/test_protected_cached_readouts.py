import numpy as np
from tools.probe_protected_cached_readouts import policies,decoded_row
from tools.review_protected_cached_readouts import decode
from behavioral.research.case_locked_readout import apply_policy,require_row_policy
from decision.readout import causal_rates


def test_independent_spike_window_replays_gate_dwell_and_margin_clocks():
    counts=np.zeros((1,3,30000),dtype=np.uint16);counts[:,0,:]=1
    clock=np.arange(30000)*.1;rates=causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50.)
    for name,policy in policies().items():
        a=decode(counts[0],clock,policy);b=apply_policy(rates,clock,policy,window_ms=1000.)
        assert a['choice']==int(b['choice'][0])==0
        assert abs(a['L_s']-b['neural_latency_ms'][0]/1000.)<1e-12
        assert abs(a['L_s']-(policy['gate_fraction']+policy['dwell_ms']/1000))<1e-12
        row=decoded_row(dict(index=4),b,0,policy)
        require_row_policy(row,policy)


def test_no_future_counts_or_silent_input_create_or_backdate_decisions():
    x=np.zeros((3,30000),dtype=np.uint16);clock=np.arange(30000)*.1
    for p in policies().values():assert decode(x,clock,p)['timeout']
    x[0]=1;original=decode(x,clock,policies()['reference'])
    x[1,7000:]=3
    assert decode(x,clock,policies()['reference'])==original


def test_equal_leading_rates_never_invent_a_unique_choice():
    x=np.zeros((3,30000),dtype=np.uint16);x[:2]=1;clock=np.arange(30000)*.1
    result=decode(x,clock,policies()['reference'])
    assert result['choice']==-1 and result['timeout'] and result['L_s'] is None
