import numpy as np
import pytest
from behavioral.research.bernoulli_race import event_ticks,readout,simulate,stream_template,RaceSetting,NO_EVENT

def test_deterministic_events_units_and_ties():
    p=np.zeros((2,1,3));p[0,0,0]=1.;p[1,0,:]=1.;u=np.full((2,1,3,4),.5)
    t=event_ticks(p,u,4,np.array([500,510]));np.testing.assert_array_equal(t[0,0],np.arange(500,504));r=readout(t)
    assert r['choice'].tolist()==[0,-1] and r['tie'].tolist()==[False,True]
    assert r['L_s'][0]==pytest.approx(.0003) and r['gap_hz'][0]==80.
    assert np.isnan(r['L_s'][1]) and np.isnan(r['gap_hz'][1])

def test_zero_evidence_is_timeout_and_out_of_domain_is_error():
    e=np.zeros((2,30,3));u=stream_template(3);slots=np.array([[0,5,10],[1,6,11]])
    r=simulate(e,slots,1.,RaceSetting(16.,.25,16),u)
    assert r['timeout'].all() and np.isnan(r['L_s']).all() and r['full_native_Wang'] is False
    with pytest.raises(ValueError):simulate(np.full_like(e,1000.),slots,1.,RaceSetting(32.,1.,4),u)

def test_geometric_counter_has_exact_binomial_mean_and_variance():
    rng=np.random.default_rng(14);n=20000;p=np.full((n,1,1),.3);u=rng.random((n,1,1,128))
    t=event_ticks(p,u,128,np.array([500,600]));counts=(t[:,0]<NO_EVENT).sum(1)
    assert abs(counts.mean()-30)<.15 and abs(counts.var()-21)<.5

def test_future_bins_bound_prefix_and_replicas_remain_causal():
    rng=np.random.default_rng(0);p=np.full((2,2,3),.1);u=rng.random((2,2,3,128));edges=np.array([500,520,540])
    t=event_ticks(p,u,128,edges);future=p.copy();future[0,1]=1.;changed=event_ticks(future,u,128,edges)
    np.testing.assert_array_equal(t[1],changed[1])
    for c in range(3):np.testing.assert_array_equal(t[0,c][t[0,c]<520],changed[0,c][changed[0,c]<520])
    small=event_ticks(p,u,3,edges);np.testing.assert_array_equal(small,t[:,:,:3])

def test_image_stream_order_does_not_change_aligned_results():
    e=np.random.default_rng(2).random((3,30,4));slots=np.array([[0,5,10],[1,6,11],[2,7,12]]);u=stream_template(4);s=RaceSetting(8.,.25,16)
    original=simulate(e,slots,1.,s,u);order=np.array([2,0,1]);permuted=simulate(e[order],slots[order],1.,s,u)
    for n in ('choice','L_s','gap_hz','signed_gap_hz'):np.testing.assert_array_equal(original[n][order],permuted[n])
