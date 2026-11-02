import numpy as np
import pytest
from tools.extract_current_decision_features import exposure,vector_at_clock


def test_physical_bin_exposure_respects_zero_partial_and_all_thirty_bins():
    e=np.arange(90,dtype=float).reshape(30,3);p,early=exposure(e,0.)
    np.testing.assert_array_equal(early,np.zeros(3))
    q,full=exposure(e,1.);np.testing.assert_array_equal(q,p);np.testing.assert_array_equal(full,p[-1])
    n=np.zeros_like(e);a,b=exposure(n,.3);assert not a.any() and not b.any()


def test_future_evidence_cannot_change_consumed_input_before_decision():
    e=np.ones((30,4));_,a=exposure(e,.2);e[10:]*=100;_,b=exposure(e,.2)
    np.testing.assert_array_equal(a,b)


def test_population_vector_uses_physical_end_dwell_tick_not_sensory_relative_L():
    rates=np.array([[0.,2.,4.],[1.,3.,5.],[2.,4.,6.]]);clock=np.array([50.,100.,150.])
    np.testing.assert_array_equal(vector_at_clock(rates,clock,100.),rates[:,1])
    with pytest.raises(ValueError):vector_at_clock(rates,clock,75.)
