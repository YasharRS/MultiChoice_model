import numpy as np
import pytest
from bridge.cumulative_kernel import CumulativeKernelEvidenceModel
from tools.prepare_kernel_capsule import independent_transform


@pytest.mark.parametrize('representation',['global_sum','regional_sum'])
def test_independent_schedule_matches_mapper_is_zero_anchored_and_causal(representation):
    rng=np.random.default_rng(7);f=400 if representation=='global_sum' else 3600
    x=np.zeros((3,30,f))
    x[:,[1,5,15],:6]=rng.integers(0,2,(3,3,6))
    array=x if f==400 else x.reshape(3,30,400,3,3)
    model=CumulativeKernelEvidenceModel(('cow','dog','horse'),representation,
        rng.uniform(.1,1.,f),rng.normal(0,.1,(256,3)),.1,1.,{},seed=0)
    value=independent_transform(model,array)
    np.testing.assert_allclose(value,model.transform(array),rtol=1e-12,atol=1e-12)
    np.testing.assert_array_equal(independent_transform(model,np.zeros_like(array)),np.zeros((3,30,3)))
    future=array.copy();future[:,20:]=1
    np.testing.assert_array_equal(independent_transform(model,future)[:,:20],value[:,:20])
