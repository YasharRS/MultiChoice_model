import numpy as np
from tools.benchmark_human_image_relations import rho,centered


def test_numerical_jitter_cannot_create_a_confidence_time_relationship():
    x=np.array([1.,1.+1e-15,1.-1e-15,1.+2e-15])
    assert rho(x,np.arange(4)) is None
    assert rho([1.,1.1,1.2,1.3],np.arange(4))==1.


def test_within_condition_diagnostics_remove_group_offsets_without_reordering_images():
    groups=np.array([0,1,0,1]);values=np.array([10.,100.,12.,104.])
    np.testing.assert_equal(centered(values,groups),[-1.,-2.,1.,2.])
    np.testing.assert_equal(values,[10.,100.,12.,104.])
