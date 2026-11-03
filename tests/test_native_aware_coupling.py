import numpy as np
import pytest
from scipy.optimize import check_grad
from behavioral.research.native_aware_coupling import objective, mixing, input_rates


@pytest.mark.parametrize('k', (3, 4))
def test_native_aware_composed_head_gradient_and_zero_anchor(k):
    rng = np.random.default_rng(70+k)
    x = rng.uniform(.1, 1.5, size=(4, 30, k))
    q = rng.dirichlet(np.ones(k), size=4)
    helper = dict(status='converged', theta=rng.normal(0, .2, size=48), rms=np.ones(48))
    args = (x, q, np.full(4, .25), helper, (0., 0.), 8., 1.13, .25, 1.)
    theta = rng.normal(0, .01, size=k*(k-1))
    error = check_grad(lambda a: objective(a, *args)[0], lambda a: objective(a, *args)[1], theta)
    assert error < 1e-6
    assert np.array_equal(np.diag(mixing(theta, k)), np.ones(k))
    assert (input_rates(np.zeros_like(x), theta, 8., 1.13, .25) == 0).all()
    before = input_rates(x, theta, 8., 1.13, .25)
    changed = x.copy(); changed[:, 20:] = 0.
    np.testing.assert_array_equal(before[:, :20], input_rates(changed, theta, 8., 1.13, .25)[:, :20])
    with pytest.raises(ValueError):
        input_rates(x, theta, 1e9, 1.13, .25)


def test_independent_scalar_coupling_loss_and_gradient_with_rectification():
    from tools.review_native_aware_coupling import replay
    rng=np.random.default_rng(79)
    x=rng.normal(size=(4,30,4));q=rng.dirichlet(np.ones(4),size=4)
    helper=dict(status='converged',theta=rng.normal(0,.2,size=48),rms=rng.uniform(.5,2,size=48))
    theta=rng.normal(0,.01,size=12)
    value,gradient=objective(theta,x,q,np.full(4,.25),helper,(0.,0.),8.,1.13,1.,.1)
    other,different,_=replay(theta,x,q,np.array(['a','b','c','d']),np.arange(4),helper,8.,1.13,.1)
    np.testing.assert_allclose(value,other,rtol=0,atol=1e-12)
    np.testing.assert_allclose(gradient,different,rtol=0,atol=1e-12)
