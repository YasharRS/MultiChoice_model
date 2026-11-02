import numpy as np
import pytest
from tools.diagnose_K4_evidence_native import fractions


def test_no_evidence_is_explicit_omission_without_fake_class_response():
    p=fractions(np.zeros((2,30,4)))
    np.testing.assert_array_equal(p[:,:5],0)
    np.testing.assert_array_equal(p[:,-1],1)


def test_future_evidence_cannot_change_earlier_prefix_and_common_scale_cancels():
    x=np.arange(2*30*4,dtype=float).reshape(2,30,4)+1
    expected=fractions(x,8)
    y=x.copy();y[:,8:]=1e7
    np.testing.assert_array_equal(fractions(y,8),expected)
    np.testing.assert_allclose(fractions(x*3.5,8),expected,rtol=1e-14,atol=0)


def test_independent_width_weighted_sum_matches_fixed_clock():
    x=np.arange(30*4,dtype=float).reshape(1,30,4)
    edges=[round((50+1000*i/30)*10)/10 for i in range(31)]
    totals=[sum(float(x[0,t,c])*(edges[t+1]-edges[t]) for t in range(30)) for c in range(4)]
    expected=np.array(totals)/sum(totals)
    np.testing.assert_allclose(fractions(x)[0,:4],expected,rtol=1e-14,atol=0)


@pytest.mark.parametrize('bad',[-1.,float('nan')])
def test_invalid_native_evidence_is_never_clipped(bad):
    x=np.ones((1,30,4));x[0,0,0]=bad
    with pytest.raises(ValueError,match='Actual finite'):fractions(x)
