import numpy as np
import pytest
from tools.screen_goal34_strength_contrast import objective


@pytest.mark.parametrize('k',[3,4])
def test_fractional_choice_gradient_matches_independent_finite_difference(k):
    rng=np.random.default_rng(0);v=rng.uniform(1,120,(17,k));h=rng.dirichlet(np.ones(k),17)
    t=np.array([-3.,1.2]);median=float(np.median(v.mean(axis=1)));eps=1e-6
    _,analytic=objective(t,v,h,median,'strength')
    numerical=[]
    for j in range(2):
        d=np.eye(2)[j]*eps
        numerical.append((objective(t+d,v,h,median,'strength')[0]-objective(t-d,v,h,median,'strength')[0])/(2*eps))
    np.testing.assert_allclose(analytic,numerical,rtol=1e-6,atol=1e-8)
    np.testing.assert_allclose(objective([t[0],0.],v,h,median,'strength')[0],
                               objective([t[0]],v,h,median,'constant')[0],rtol=0,atol=1e-12)


def test_zero_evidence_has_no_proxy_gradient_or_information():
    v=np.zeros((5,3));h=np.tile([.8,.1,.1],(5,1))
    value,gradient=objective([-3.,1.],v,h,1.,'strength')
    np.testing.assert_allclose(value,np.log(3),atol=1e-12,rtol=0)
    np.testing.assert_array_equal(gradient,[0.,0.])
