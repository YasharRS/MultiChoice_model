from types import SimpleNamespace
import numpy as np
from tools.prepare_balanced_memory_capsule import independent_transform


def test_regional_temporal_memory_uses_signed_evidence_before_rectification_and_is_causal():
    w=np.zeros((30,3,3600));w[:,0,0]=1;w[:,0,1]=-1;w[:,1,2]=1
    model=SimpleNamespace(temporal=True,representation='regional_sum',classes=('cow','dog','horse'),weights=w,
        rms=np.ones((30,3600)),gains=np.array([2,1,.5]),fit_manifest={'drive_mode':'signed_integrated','time_power':1.})
    x=np.zeros((1,30,400,3,3));flat=x.reshape(1,30,3600);flat[0,0,0]=2;flat[0,1,1]=3;flat[0,2,0]=2
    y=independent_transform(model,x)
    np.testing.assert_allclose(y[0,:3,0],[4/30,0,6/30])
    changed=x.copy();changed[:,20:]=1000
    np.testing.assert_array_equal(y[:,:20],independent_transform(model,changed)[:,:20])
    np.testing.assert_array_equal(independent_transform(model,np.zeros_like(x)),0)
