import numpy as np
from tools.audit_human_image_reliability import source_indices,residualize,measure


def test_source_bootstrap_keeps_all_noise_derivatives_together_and_classes_balanced():
    keys=[(source,noise) for source in ('a','b','c','d') for noise in (.68,.74,.8,.86,.92)]
    labels=np.repeat([0,0,1,1],5);ids=source_indices(keys,labels,np.random.default_rng(0))
    assert len(ids)==20 and np.sum(labels[ids]==0)==10 and np.sum(labels[ids]==1)==10
    for start in range(0,len(ids),5):assert len({keys[i][0] for i in ids[start:start+5]})==1


def test_condition_removal_does_not_mistake_noise_level_order_for_image_reliability():
    conditions=[(0,.68)]*3+[(0,.92)]*3
    np.testing.assert_array_equal(residualize([80]*3+[20]*3,conditions),0)
    x=np.column_stack([[80]*3+[20]*3,np.arange(1,7),np.arange(2,8)])
    r=measure(x,x,conditions)
    assert r['C_image_rho']==1 and r['C_within_class_noise_rho'] is None and r['C_mean_image_MAE']==0
