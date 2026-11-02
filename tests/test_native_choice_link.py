import numpy as np
import pytest
from scipy.special import softmax
from scipy.optimize._numdiff import approx_derivative
from behavioral.research.native_choice_link import temperature_fit,loss_gradient,link_probabilities


def test_temperature_calibrates_native_categorical_response_not_evidence_share():
    q=np.array([[.7,.2,.1],[.1,.7,.2],[.2,.1,.7]])
    temperature=5.;p=softmax(temperature*q,axis=1)
    # Exact expected-count quadrature for a synthetic native categorical link.
    x=np.repeat(q,3,axis=0);choices=np.tile(np.arange(3),3);weights=p.ravel()
    r=temperature_fit(x,choices,weights)
    assert r['status']=='converged' and r['temperature']==pytest.approx(temperature,abs=1e-8)
    assert r['KKT_verified'] and not r['actual_neural_repetitions_created']


def test_analytic_head_gradient_matches_finite_difference():
    rng=np.random.default_rng(8);phi=rng.normal(size=(7,4,5));w=rng.normal(size=(5,3))
    prior=rng.normal(size=w.shape);counts=rng.uniform(.1,1,(7,3));counts/=counts.sum();lengths=np.full(4,.25)
    value,g=loss_gradient(w,phi,counts,prior,.01,lengths,6.)
    numerical=approx_derivative(lambda v:loss_gradient(v,phi,counts,prior,.01,lengths,6.)[0],w.ravel())
    np.testing.assert_allclose(g.ravel(),numerical.ravel(),atol=1e-7,rtol=1e-5)
    assert np.isfinite(value)


def test_zero_ties_and_class_permutation_stay_explicit():
    e=np.zeros((3,30,4));e[1,:,1:3]=1;e[2,:,3]=2
    p=link_probabilities(e,np.ones(30)/30,6.,diagnostic=True)
    assert p[0,5]==1 and p[1,4]==1 and p[2,3]>p[2,0]
    order=[3,2,1,0]
    q=link_probabilities(e[:,:,order],np.ones(30)/30,6.,diagnostic=True)
    np.testing.assert_allclose(q[:,:4],p[:,order]);np.testing.assert_array_equal(q[:,4:],p[:,4:])
