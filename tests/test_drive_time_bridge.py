import numpy as np
from scipy.special import softmax
from behavioral.research.drive_time_bridge import loss_gradient,physical_summary,probabilities,fit
from behavioral.research.onpolicy_native_link import design


def sample(k):
    rng=np.random.default_rng(k);x=rng.normal(size=(7,30,5));w=rng.normal(size=(5,k));prior=rng.normal(size=(5,k));c=rng.uniform(.1,1,size=(7,k));c/=c.sum();d=np.diff(np.rint(np.arange(31)*10000/30))*.0001
    return x,w,prior,c,d


def test_full_and_drive_time_analytic_gradients_include_amplitude_and_rectification():
    for k in (3,4):
      x,w,p,c,d=sample(k)
      for b in ([2.],[2.,3.,4.]):
        _,g=loss_gradient(w,x,c,p,.001,d,80.,b);numeric=np.zeros_like(w)
        for i in range(w.shape[0]):
          for j in range(k):
            z=np.zeros_like(w);z[i,j]=1e-6
            numeric[i,j]=(loss_gradient(w+z,x,c,p,.001,d,80.,b)[0]-loss_gradient(w-z,x,c,p,.001,d,80.,b)[0])/2e-6
        np.testing.assert_allclose(g,numeric,rtol=1e-5,atol=1e-7)


def test_training_link_exactly_matches_native_calibrator_physical_features():
    x,w,p,c,d=sample(4);raw,f,e=physical_summary(x,w,d,80.);q=lambda s:(s+1e-9)/(s.sum(1,keepdims=True)+4e-9)-.25
    a=np.log1p(f.sum(1)/160);b=np.array([2.,3.,4.]);logits=np.einsum('npk,p->nk',design(q(e),q(f),a,'drive_time'),b)
    np.testing.assert_allclose(probabilities(x,w,d,80.,b),softmax(logits,axis=1),rtol=0,atol=1e-14)


def test_zero_and_future_inputs_cannot_add_or_rewrite_sensory_rates():
    x,w,p,c,d=sample(3);zero,full,early=physical_summary(np.zeros_like(x),w,d,80.)
    assert not np.any(zero) and not np.any(full) and not np.any(early)
    changed=x.copy();changed[:,5:]+=10
    raw,_,_=physical_summary(x,w,d,80.);raw2,_,_=physical_summary(changed,w,d,80.)
    np.testing.assert_array_equal(raw[:,:5],raw2[:,:5])


def test_frozen_scale_does_not_silently_renormalize_new_heads():
    x,w,p,c,d=sample(3);b=[2.,0.,10.]
    assert np.max(np.abs(probabilities(x,w,d,80.,b)-probabilities(x,2*w,d,80.,b)))>1e-4


def test_class_permutation_keeps_loss_and_permutates_gradient():
    x,w,p,c,d=sample(4);order=[2,0,3,1];v,g=loss_gradient(w,x,c,p,.01,d,80.,[2.,3.,4.]);v2,g2=loss_gradient(w[:,order],x,c[:,order],p[:,order],.01,d,80.,[2.,3.,4.])
    np.testing.assert_allclose(v,v2,rtol=0,atol=1e-12);np.testing.assert_allclose(g[:,order],g2,rtol=0,atol=1e-12)


def test_numerical_fit_recovers_known_frozen_link_teacher_without_mutating_prior():
    rng=np.random.default_rng(0);x=rng.uniform(.1,1,(12,30,5));teacher=rng.uniform(.1,.5,(5,3));prior=teacher.copy()
    d=np.diff(np.rint(np.arange(31)*10000/30))*.0001;b=np.array([2.,3.,4.])
    _,f,e=physical_summary(x,teacher,d,80.);q=lambda s:(s+1e-9)/(s.sum(1,keepdims=True)+3e-9)-1/3
    a=np.log1p(f.sum(1)/120);target=softmax(np.einsum('npk,p->nk',design(q(e),q(f),a,'drive_time'),b),axis=1)/len(x)
    record,w=fit(x,target,prior,.9*teacher,.01,d,80.,b,seconds=5.)
    assert record['status']=='converged' and record['loss']<=record['initial_loss']+1e-12
    np.testing.assert_allclose(w,teacher,rtol=0,atol=1e-4);np.testing.assert_array_equal(prior,teacher)
