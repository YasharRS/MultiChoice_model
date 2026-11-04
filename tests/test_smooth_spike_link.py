import numpy as np
from scipy.optimize._numdiff import approx_derivative
from behavioral.research.smooth_spike_link import evidence,loss_gradient


def fixture():
    rng=np.random.default_rng(317)
    x=rng.normal(size=(4,3,5));w=rng.normal(size=(5,4));c=rng.random((4,4));c/=c.sum();dt=np.array([.0333,.0334,.0333])
    return x,w,c,dt


def test_analytic_gradient_matches_independent_finite_differences():
    x,w,c,dt=fixture();prior=w*.7
    fun=lambda z:loss_gradient(z,x,c,prior,.01,dt)[0]
    _,g=loss_gradient(w,x,c,prior,.01,dt)
    numeric=approx_derivative(fun,w.ravel(),method='3-point').reshape(w.shape)
    np.testing.assert_allclose(g,numeric,rtol=2e-6,atol=1e-9)


def test_zero_input_and_causality():
    x,w,c,dt=fixture()
    assert np.array_equal(evidence(np.zeros_like(x),w),np.zeros((4,3,4)))
    changed=x.copy();changed[:,2]+=20
    np.testing.assert_array_equal(evidence(x,w)[:,:2],evidence(changed,w)[:,:2])


def test_not_an_image_specific_constant_total_or_probability():
    x,w,c,dt=fixture();z=evidence(x,w);other=evidence(x*3,w)
    assert np.all(z>=0) and np.all(np.isfinite(z))
    assert not np.allclose(z.sum(-1),1)
    assert not np.allclose(z.sum(-1),other.sum(-1))


def test_zero_mass_held_rows_cannot_change_training_objective():
    x,w,c,dt=fixture();c[-1]=0;c/=c.sum();prior=w*.7
    a=loss_gradient(w,x,c,prior,.01,dt)
    changed=x.copy();changed[-1]*=13
    b=loss_gradient(w,changed,c,prior,.01,dt)
    np.testing.assert_allclose(a[0],b[0],atol=0,rtol=0)
    np.testing.assert_allclose(a[1],b[1],atol=1e-14,rtol=0)
