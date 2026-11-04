import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative
from behavioral.research.ordinal_confidence import bin_index,probabilities,loss_gradient,kkt,ranked_score


def test_fixed_bins_include_real_zero_and_hundred_without_changing_values():
    x=np.array([0.,19.99,20.,40.,80.,100.]);original=x.copy()
    assert bin_index(x,5).tolist()==[0,0,1,2,4,4]
    assert bin_index([0.,100/3,200/3,100.],3).tolist()==[0,1,2,2]
    np.testing.assert_array_equal(x,original)
    with pytest.raises(ValueError):bin_index([101],3)


@pytest.mark.parametrize('levels',[3,5])
def test_ordinal_gradient_and_ordered_probability_mass(levels):
    rng=np.random.default_rng(0);x=rng.normal(size=(23,2));m=rng.uniform(size=(6,23));m/=m.sum(1,keepdims=True)
    h=rng.uniform(size=(6,levels));h/=h.sum(1,keepdims=True);t=np.r_[.7,-.4,np.linspace(-2,2,levels-1)]
    p=probabilities(t,x,levels);assert p.min()>=0
    np.testing.assert_allclose(p.sum(1),1.,atol=1e-14)
    _,g=loss_gradient(t,x,m,h,levels)
    numerical=approx_derivative(lambda theta:loss_gradient(theta,x,m,h,levels)[0],t).ravel()
    np.testing.assert_allclose(g,numerical,atol=2e-7,rtol=1e-6)
    with pytest.raises(ValueError):probabilities(np.r_[.7,-.4,np.linspace(2,-2,levels-1)],x,levels)


def test_kkt_accepts_only_valid_bound_gradient_direction():
    t=np.array([0.,-1.,-2.,2.]);b=np.array([[0,5],[-5,0],[-10,10],[-10,10]])
    assert kkt(t,np.array([1.,0.,0.,0.]),b)==0
    assert kkt(t,np.array([-1.,0.,0.,0.]),b)==1


def test_ranked_probability_score_is_zero_for_perfect_observed_category():
    p=np.eye(3)
    assert ranked_score(p,p)==0
    assert ranked_score(p,np.full((3,3),1/3))>0


def test_real_native_report_fit_preserves_choices_raw_confidence_and_order():
    from copy import deepcopy
    from behavioral.pilot.observation import make_native
    from behavioral.research.pooled_observation import make_target
    from behavioral.research.ordinal_confidence import fit,prediction
    paths=[];humans=[]
    for label in range(3):
        for s in range(4):
            source=f'class{label}/image{s}'
            for r in range(3):paths.append(dict(noise_level=.68,label=label,source_id=source,choice=label,tie=False,timeout=False,L_s=.3,gap_hz=1+10*label+s))
            for subject in range(20):humans.append(dict(noise_level=.68,true_label_vision=label,source_id=source,subject_id=str(subject),choice_vision=label,
                decision_time_s=.6,reaction_time_s=1.2,confidence_0_100=10+35*label+subject/2,valid_choice=True,valid_DT=True,valid_RT=True,valid_C=True))
    original=deepcopy((paths,humans));native=make_native(paths,3);target=make_target(humans,3,norms=dict(choice_jsd=1,DT=1,RT=1,C=100))
    result=fit(target,native,3,seconds=10,max_nfev=2000)
    assert result['status']=='converged'
    p,mean=prediction(native,result)
    assert np.all(np.diff(result['theta'][2:])>0) and np.isfinite(p).all() and np.all((mean>=0)&(mean<=100))
    np.testing.assert_allclose(p.sum(1),1,atol=1e-12)
    assert result['latent_intercept']==0 and result['latent_noise_scale']==1
    assert (paths,humans)==original


def test_dashboard_keeps_noise_only_limit_and_human_fit_status_explicit(tmp_path):
    from tools.ordinal_confidence_dashboard import reviewed,local_rows,stage_label
    assert reviewed(tmp_path) is None
    value=dict(summary={'3class':{'numeric':{'C_mean_MAE':13.57},'3':{'C_mean_MAE':10.55,'noimage_numeric_C_mean_MAE':6.81},'5':{'C_mean_MAE':10.55}}})
    assert 'not noise-only' in stage_label(value) and not local_rows(value)[0]['full_human_fit_acceptance_met']
