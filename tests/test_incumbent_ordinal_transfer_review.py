"""Independent reviewer corruption controls; no numerical fit or human files."""
from copy import deepcopy
import numpy as np
import pytest
from scipy.special import logit
from tools import review_incumbent_ordinal_transfer as review


def fixture(levels=3):
    groups=[(.68,0)]
    native=[dict(noise_level=.68,label=0,source_id='one-source',choice=0,gap_hz=10.,L_s=.5) for _ in range(2)]
    humans=[]
    for category in range(levels):
        for person in range(6):
            humans.append(dict(noise_level=.68,true_label_vision=0,source_id='one-source',
                subject_id=str(person),confidence_0_100=(category+.5)*100/levels,valid_C=True))
    target,reps=review.hist(humans,groups,levels)
    cuts=logit(np.arange(1,levels)/levels);initial_cuts=cuts+np.arange(levels-1)*.001
    theta=np.r_[0.,0.,cuts]
    model=dict(status='converged',family='ordinal_logistic',levels=levels,theta=theta.tolist(),
        scales=review.independent_scales(native),representatives=reps.tolist(),
        empty_TRAIN_bins_using_fixed_midpoints=[],latent_intercept=0.,latent_noise_scale=1.,
        confidence_boundaries=np.linspace(0,100,levels+1).tolist(),choice_or_neural_time_changed=False,
        selected_start=0,attempts=[])
    def loss(t):
        p=review.probabilities(native,groups,model,levels,t)
        return -float(np.mean(np.sum(target*np.log(p+1e-12),axis=1)))+.005*float(np.sum(np.asarray(t)[:2]**2))
    for number,beta in enumerate(([0.,0.],[1.,-1.],[.5,-.5])):
        start=np.r_[beta,initial_cuts]
        model['attempts'].append(dict(start=number,initial_theta=start.tolist(),initial_loss=loss(start),
            theta=theta.tolist(),loss=loss(theta),solver_success=True,KKT_inf=0.,status='converged'))
    return model,humans,native,groups


@pytest.mark.parametrize('levels',(3,5))
def test_stationary_three_and_five_category_models_are_replayed_without_fitting(levels):
    model,humans,native,groups=fixture(levels)
    result=review.verify_model(model,humans,native,groups,levels)
    assert result['status']=='verified' and len(result['attempts'])==3
    assert all(a['independent_KKT_inf']<=1e-4 for a in result['attempts'])


@pytest.mark.parametrize('drift',('raw_bins','representatives','scale','start','selected','decision'))
def test_report_metadata_or_training_selection_drift_rejected(drift):
    model,humans,native,groups=fixture()
    if drift=='raw_bins':model['confidence_boundaries'][1]+=1.
    elif drift=='representatives':model['representatives'][0]+=1.
    elif drift=='scale':model['scales']['mean'][0]+=1.
    elif drift=='start':model['attempts'][0]['initial_theta'][0]=.1
    elif drift=='selected':model['selected_start']=2
    else:model['choice_or_neural_time_changed']=True
    with pytest.raises((ValueError,AssertionError)):
        review.verify_model(model,humans,native,groups,3)


def test_producer_stationarity_claim_cannot_override_independent_finite_difference_KKT():
    model,humans,native,groups=fixture();target,_=review.hist(humans,groups,3)
    bad=np.array(model['theta']);bad[:2]=(.2,-.2);model['theta']=bad.tolist()
    p=review.probabilities(native,groups,model,3,bad)
    loss=-float(np.mean(np.sum(target*np.log(p+1e-12),axis=1)))+.005*float(np.sum(bad[:2]**2))
    for attempt in model['attempts']:
        attempt.update(theta=bad.tolist(),loss=loss,KKT_inf=0.)
    with pytest.raises(ValueError,match='KKT'):
        review.verify_model(model,humans,native,groups,3)
