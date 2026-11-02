import numpy as np
from behavioral.research.onpolicy_native_link import design,objective,projected_gradient,fit,nll


def arrays():
    rng=np.random.default_rng(0);e=rng.dirichlet(np.ones(4),80)-.25;f=rng.dirichlet(np.ones(4),80)-.25
    a=rng.uniform(0,3,80);y=rng.integers(0,4,80);w=rng.uniform(.1,1,80);return e,f,a,y,w


def test_convex_surrogate_analytic_gradient_matches_finite_difference():
    e,f,a,y,w=arrays();x=design(e,f,a,'drive_time');b=np.array([2.,3.,1.]);_,g=objective(b,x,y,w);numeric=[]
    for j in range(3):
        d=np.zeros(3);d[j]=1e-5;numeric.append((objective(b+d,x,y,w)[0]-objective(b-d,x,y,w)[0])/2e-5)
    np.testing.assert_allclose(g,numeric,rtol=0,atol=1e-8)


def test_class_permutation_does_not_change_loss_or_gradient():
    e,f,a,y,w=arrays();order=np.array([2,0,3,1]);inverse=np.argsort(order);b=np.array([2.,3.,1.])
    v,g=objective(b,design(e,f,a,'drive_time'),y,w);v2,g2=objective(b,design(e[:,order],f[:,order],a,'drive_time'),inverse[y],w)
    np.testing.assert_allclose(v,v2,rtol=0,atol=1e-12);np.testing.assert_allclose(g,g2,rtol=0,atol=1e-12)


def test_bound_KKT_projection_requires_correct_gradient_direction():
    assert projected_gradient([0.,128.,30.],[1.,-1.,0.])==0
    assert projected_gradient([0.,128.,30.],[-1.,1.,0.])==1


def test_zero_sensory_features_never_fabricate_a_class_signal():
    x=design(np.zeros((5,4)),np.zeros((5,4)),np.zeros(5),'drive_time')
    logits=np.einsum('npk,p->nk',x,[1.,2.,3.]);np.testing.assert_array_equal(logits,np.zeros((5,4)))


def test_nested_training_fit_converges_without_regressing():
    e,f,a,y,w=arrays();base=fit(e,f,a,y,w,'full');enhanced=fit(e,f,a,y,w,'drive_time',baseline=base)
    assert base['status']=='converged' and enhanced['status']=='converged'
    assert enhanced['objective']<=enhanced['initial_objective']+1e-12
    assert np.isfinite(nll(enhanced,e,f,a,y,w))
