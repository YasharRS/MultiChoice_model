import numpy as np
import pytest
from behavioral.research.population_gain_fit import metrics,mixture,objective,fit_lambda,subgradient


def components(k):
    reference=np.full((5*k,k+2),0.)
    for i in range(5*k):reference[i,i%k]=.9;reference[i,(i+1)%k]=.1
    low=np.full_like(reference,0.);low[:,:k]=1/k
    high=reference.copy()
    for i in range(5*k):high[i,i%k]=1.;high[i,(i+1)%k]=0.
    return {.25:low,.5:low,1.:reference,2.:high}


def test_actual_component_mixture_finds_known_interior_weight():
    k=3;c=components(k);h=mixture(c,'moderate',.6,k)
    result=fit_lambda(h,c,'moderate',k,dict(choice_jsd=.02,accuracy=.08))
    assert result['status']=='converged' and result['lam']==pytest.approx(.6,abs=1e-10)
    assert result['objective']<1e-10 and result['creates_neural_trajectories'] is False


def test_boundary_reference_and_all_ties_timeouts_remain_probability_mass():
    k=4;c=components(k);m=dict(choice_jsd=.02,accuracy=.08)
    assert fit_lambda(c[1.],c,'wide',k,m)['lam']==0.
    c[.25][:]=0;c[.25][:,-1]=1.
    x=mixture(c,'wide',.7,k)
    assert np.all(x[:,-1]>0)
    assert metrics(c[1.],x,k)['timeout_fraction']==pytest.approx(.4)
    assert x.sum(1)==pytest.approx(np.ones(20))


def test_convex_derivative_matches_independent_finite_differences():
    k=3;c=components(k);h=mixture(c,'wide',.7,k);base=c[1.]
    d=mixture(c,'wide',1.,k)-base;m=dict(choice_jsd=.02,accuracy=.08)
    for x in (.12,.5,.9):
        lo,hi=subgradient(h,base,d,x,k,m)
        finite=(objective(h,base+(x+1e-6)*d,k,m)-objective(h,base+(x-1e-6)*d,k,m))/2e-6
        assert lo==pytest.approx(finite,abs=1e-7) and hi==pytest.approx(finite,abs=1e-7)


def test_persistence_cannot_be_identified_from_same_pooled_marginals():
    c=components(3)
    # Gain drawn once/person and once/trial have the same marginal mixture.
    persistent=mixture(c,'moderate',.5,3)
    iid_trial=2/6*c[.5]+.5*c[1.]+1/6*c[2.]
    assert np.array_equal(persistent,iid_trial)


def test_independent_scalar_reviewer_rejects_changed_weight_or_fabricated_loss():
    from copy import deepcopy
    from tools.review_population_gain import verify_fit
    c=components(3);h=mixture(c,'moderate',.6,3);m=dict(choice_jsd=.02,accuracy=.08)
    fitted=fit_lambda(h,c,'moderate',3,m)
    groups=[(.68+(i//3)*.06,i%3) for i in range(15)]
    convert=lambda a:dict(zip(groups,a.tolist()))
    native={g:convert(a) for g,a in c.items()}
    assert verify_fit(fitted,convert(h),native,'moderate',3,m)['status']=='verified'
    wrong=deepcopy(fitted);wrong['lam']=.2
    with pytest.raises(ValueError):verify_fit(wrong,convert(h),native,'moderate',3,m)
    wrong=deepcopy(fitted);wrong['objective']=-.5
    with pytest.raises(ValueError):verify_fit(wrong,convert(h),native,'moderate',3,m)
