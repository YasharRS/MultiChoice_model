import numpy as np
from tools.probe_protected_cached_readouts import policies
from tools.review_protected_cached_readouts import decode as exact_integer_control
from tools.review_protected_cached_readouts_float64 import decode as native_float_replay
from decision.readout import causal_rates
from behavioral.research.case_locked_readout import apply_policy


def test_strict_margin_boundary_preserves_the_executed_native_float64_rule():
    t=np.arange(30000)*.1;phase=np.arange(30000)%500
    counts=np.zeros((1,3,30000),dtype=np.uint16)
    counts[0,0]=phase<403;counts[0,1]=phase<343
    policy=policies()['positive_margin']
    mathematical=exact_integer_control(counts[0],t,policy)
    reviewed=native_float_replay(counts[0],t,policy)
    actual=apply_policy(causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50.),t,policy,window_ms=1000.)
    assert mathematical['timeout']
    assert reviewed['choice']==actual['choice'][0]==0
    assert reviewed['L_s']==actual['neural_latency_ms'][0]/1000==.3
    assert reviewed['gap_hz']==actual['confidence_rate_gap_hz'][0]>5.
