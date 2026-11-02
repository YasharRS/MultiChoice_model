import numpy as np
import pytest
from tools.audit_human_head_timing import integrals


def test_physical_grid_and_future_bins_do_not_enter_prefix_integral():
    x=np.arange(120).reshape(30,4)/100.;full,prefix=integrals(x,.3)
    changed=x.copy();changed[9:]*=3;new_full,new_prefix=integrals(changed,.3)
    np.testing.assert_allclose(prefix,new_prefix,atol=1e-12);assert not np.array_equal(full,new_full)
    np.testing.assert_allclose(integrals(x,1.)[0],integrals(x,1.)[1],atol=1e-12)
    assert not integrals(x,0.)[1].any() and not integrals(np.zeros_like(x),.3)[0].any()
    with pytest.raises(ValueError):integrals(x-2,.3)
