from copy import deepcopy
import numpy as np
import pytest
from behavioral.research.log_population_gain import fit_alpha,mixture,weights
from tools.review_log_population_gain import verify_fit


def example():
    ref=np.zeros((15,5));low=ref.copy();high=ref.copy()
    for i in range(15):
        ref[i,i%3]=.9;ref[i,(i+1)%3]=.1
        low[i,:3]=1/3
        high[i,i%3]=1.
    return {.5:low,1.:ref,2.:high}


def test_interior_known_optimum_independent_scalar_certificate():
    c=example();h=mixture(c,.6,3);m=dict(choice_jsd=.02,accuracy=.08)
    fit=fit_alpha(h,c,3,m)
    assert fit['status']=='converged' and fit['alpha']==pytest.approx(.6,abs=1e-10)
    groups=[(.68+i//3*.06,i%3) for i in range(15)]
    convert=lambda a:dict(zip(groups,a.tolist()))
    components={g:convert(a) for g,a in c.items()}
    assert verify_fit(fit,convert(h),components,3,m)['status']=='verified'
    for field,value in [('alpha',.2),('objective',-.5),('arithmetic_mean_gain',1.)]:
        wrong=deepcopy(fit);wrong[field]=value
        with pytest.raises(ValueError):verify_fit(wrong,convert(h),components,3,m)


def test_new_law_is_log_centered_and_arithmetic_mean_is_not_fixed():
    w=weights(.8)
    assert sum(np.log(g)*p for g,p in w.items())==pytest.approx(0.)
    assert sum(g*p for g,p in w.items())==pytest.approx(1.2)
    assert w[.5]==w[2.]
    for a in (-.01,1.01,np.nan):
        with pytest.raises(ValueError):weights(a)


def test_omissions_remain_probability_mass_and_no_neural_trials_are_created():
    c=example();c[.5][:]=0;c[.5][:,-1]=1
    pred=mixture(c,.6,3)
    assert np.allclose(pred[:,-1],.3) and np.allclose(pred.sum(1),1)
    fitted=fit_alpha(pred,c,3,dict(choice_jsd=.02,accuracy=.08))
    assert fitted['creates_neural_trajectories'] is False


def test_reference_boundary_keeps_original_scientific_model():
    c=example();fit=fit_alpha(c[1.],c,3,dict(choice_jsd=.02,accuracy=.08))
    assert fit['alpha']==0 and fit['arithmetic_mean_gain']==1.
