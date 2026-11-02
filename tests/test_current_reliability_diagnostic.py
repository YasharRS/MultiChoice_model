import numpy as np
from tools.audit_current_choice_reliability_train import partial_rank,metrics,gain_invariance_probe
from behavioral.research.native_choice_link import link_probabilities


def test_partial_rank_removes_a_controlled_feature_and_preserves_new_signal():
    x=np.arange(30,dtype=float);z=np.column_stack((x,np.cos(x)))
    assert partial_rank(x,x,z) is None
    a=np.sin(x*1.3);b=a.copy()
    assert partial_rank(a,b,z)>.999


def test_wrong_error_allocation_detects_equal_accuracy_different_errors():
    h=np.array([[.6,.3,.1,0,0],[.1,.6,.3,0,0],[.3,.1,.6,0,0]])
    m=np.array([[.6,.1,.3,0,0],[.3,.6,.1,0,0],[.1,.3,.6,0,0]])
    result=metrics(h,m)
    assert result['accuracy_mae']==0 and result['choice_jsd']>0 and result['conditional_wrong_response_JSD']>0


def test_proxy_rate_invariance_is_distinct_from_changed_native_choices():
    e=np.ones((2,30,4));e[0,:,0]*=2.;e[1,:,1]*=2.;lengths=np.full(30,1/30)
    p=link_probabilities(e,lengths,30.,diagnostic=True);q=link_probabilities(e*.25,lengths,30.,diagnostic=True)
    rows=[dict(index=i,slot=i,source_id=str(i),label=i,noise_level=.5,native_seed=1,repeat=0,choice=i,
        input_mean_hz=[4.,8.,12.,16.],setting={'mapping_sha256':'fixed'}) for i in range(2)]
    quarter=[dict(r,input_mean_hz=[1.,2.,3.,4.],choice=1 if i==0 else i) for i,r in enumerate(rows)]
    result=gain_invariance_probe(rows,quarter,p,q,4)
    assert result['native_choice_change_fraction']==.5
    assert result['maximum_proxy_probability_change_under_quartergain']<1e-6
