import numpy as np
import pytest
from bridge.class_mix_step_capsule import step_matrix,compress
from tools.build_class_mix_step_jobs import initial_points


def test_global_native_step_preserves_zero_activity_total_and_causality():
    m=np.eye(4)*.9+np.ones((4,4))*.025
    matrix=step_matrix(m,3.)
    rng=np.random.default_rng(4);e=rng.random((2,30,4))
    out=compress(e@matrix,.25)
    np.testing.assert_allclose(out.sum(2),e.sum(2),rtol=1e-12,atol=1e-12)
    np.testing.assert_array_equal(compress(np.zeros_like(e)@matrix,.25),np.zeros_like(e))
    later=e.copy();later[:,20:]*=100
    np.testing.assert_array_equal(compress(later@matrix,.25)[:,:20],out[:,:20])
    assert np.all(out>=0)
    with pytest.raises(ValueError):step_matrix(m,4.)
    with pytest.raises(ValueError):compress(e,0.)


def test_initial_points_are_three_declared_outcome_independent_Sobol_points():
    a=initial_points();assert a==initial_points() and len(a)==3
    assert [p['point_index'] for p in a]==[0,1,2]
    assert len({(p['strength'],p['contrast']) for p in a})==3
    assert all(1<=p['strength']<=3.5 and .0625<=p['contrast']<=.5 for p in a)
