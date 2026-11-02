import numpy as np
import pytest
from behavioral.research.native_choice_link import loss_gradient,fit_head
from tools.review_native_link_control import objective,verify_fit,subset,verify_temperature,conditional_loss


def test_review_replays_actual_objective_and_rejects_invalid_acceptance():
    rng=np.random.default_rng(6);x=rng.normal(size=(5,3,4));w=rng.normal(size=(4,4));prior=.8*w
    c=rng.uniform(.1,1,(5,4));lengths=np.ones(3)/3
    value,g=loss_gradient(w,x,c/c.sum(),prior,.01,lengths,5.)
    v,norm=objective(w,x,c,prior,lengths,5.)
    np.testing.assert_allclose([v,norm],[value,np.max(np.abs(g))],rtol=1e-10,atol=1e-12)
    with pytest.raises(AssertionError):
        verify_fit(dict(status='invalid_nonconverged_or_worse',solver_success=False),w,w,x,c,prior,lengths,5.)


def test_neural_weighting_does_not_turn_repeated_controls_into_extra_conditions():
    samples=[dict(label=0,noise_level=.1),dict(label=1,noise_level=.1)]
    data=dict(rates=np.array([[2.,1.,0.,0.]]*6),choices=np.zeros(6,int),
        sample_index=np.array([0,0,1,1,0,1]),condition=np.array([0,0,0,0,1,1]))
    q,y,w=subset(data,np.ones(2,bool),samples)
    np.testing.assert_allclose(w,[.125,.125,.125,.125,.25,.25])
    assert q.shape==(6,4) and len(y)==6


def test_deadline_retains_invalid_weights_and_never_claims_convergence():
    x=np.ones((2,3,2));counts=np.ones((2,4));prior=np.ones((2,4));warm=prior*.9
    record,w=fit_head(x,counts,prior,warm,.01,np.ones(3)/3,4.,seconds=0.)
    assert record['status']=='deadline' and not record['solver_success']
    np.testing.assert_array_equal(w,warm)
    assert record['process_seconds']>=0 and record['wall_seconds']>=0


def test_review_keeps_exact_tail_loss_in_addition_to_frozen_floored_diagnostic():
    samples=[dict(label=0,noise_level=.1),dict(label=1,noise_level=.1)]
    data=dict(rates=np.array([[4.,1.,0.,0.]]*2),choices=np.array([0,1]),
        sample_index=np.array([0,1]),condition=np.array([0,0]))
    tr=np.array([True,False]);va=~tr;t=64.
    q,y,w=subset(data,tr,samples);value,gradient=conditional_loss(q,y,w,t)
    first,_=conditional_loss(q,y,w,1.);uniform,_=conditional_loss(q,y,w,0.)
    q,y,w=subset(data,va,samples);exact,_=conditional_loss(q,y,w,t)
    record=dict(temperature=t,status='converged',KKT_verified=True,
        conditional_native_crossentropy=value,derivative=gradient,temperature1_crossentropy=first,
        uniform_crossentropy=uniform,held_neural_link_nll=-np.log(1e-9),
        held_neural_ratio_nll=-np.log(q[0,1]))
    check=verify_temperature(record,data,tr,samples,va)
    assert check['inner_neural_validation_CE']==pytest.approx(exact)
    assert check['numerical_floor_difference']>1.
