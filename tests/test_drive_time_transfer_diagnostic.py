"""Temporal truncation is diagnostic only; it never creates a native response."""
import numpy as np
import pytest
from tools.diagnose_drive_time_native_transfer import geometry,conditional_probabilities,paired_jsd


def widths():
    return np.diff(np.rint(np.linspace(0,10000,31))).astype(float)*.0001


def test_future_rates_cannot_change_the_predecision_integral():
    rate=np.ones((2,30,3))*40
    before=geometry(rate,widths(),[.1,.2])
    rate[:,10:]*=100
    after=geometry(rate,widths(),[.1,.2])
    for a,b in zip(before,after):
        np.testing.assert_array_equal(a,b)
    assert geometry(rate,widths())[3][0]>before[3][0]
    np.testing.assert_allclose(before[3],[12.,24.],rtol=0,atol=1e-12)


def test_after_input_completion_truncation_equals_full_and_zero_is_zero():
    rate=np.arange(180,dtype=float).reshape(2,30,3)
    full=geometry(rate,widths());past=geometry(rate,widths(),[1.,3.])
    for a,b in zip(full,past):
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
    for value in geometry(np.zeros_like(rate),widths()):
        assert not value.any()
    with pytest.raises(ValueError,match='clock'):
        geometry(rate,widths()/2)


def test_conditional_predictor_js_is_bounded_and_not_a_native_outcome():
    f=np.array([[.5,-.25,-.25],[-.25,.5,-.25]])
    e=f[:,::-1];a=np.array([1.,2.])
    p=conditional_probabilities(f,e,a,[2.,1.,1.])
    q=conditional_probabilities(f,e,a,[1.])
    np.testing.assert_allclose(p.sum(axis=1),1.)
    assert (p>0).all() and paired_jsd(p,p,[1.,1.])==0
    assert 0<=paired_jsd(p,q,[1.,2.])<=1
