import numpy as np
import pytest
from tools.audit_input_human_relationships import measures


def test_zero_or_tied_evidence_has_no_artificial_class_and_future_bins_do_not_change_a_prefix():
    e=np.zeros((3,30,3));e[1,:,0]=2;e[1,:,1]=2;e[2,:5,1]=3
    first=measures(e,prefix=5)
    assert first['choice'].tolist()==[-1,-1,1] and first['gap_hz'].tolist()==[0,0,3]
    e[:,5:,:]=100
    again=measures(e,prefix=5)
    for key in first:np.testing.assert_array_equal(first[key],again[key])


def test_changing_gain_preserves_ranked_class_information_and_does_not_normalize_images():
    e=np.zeros((2,30,3));e[0,:,0]=1;e[1,:,0]=4
    a=measures(e);b=measures(e*8)
    np.testing.assert_array_equal(a['choice'],b['choice'])
    np.testing.assert_allclose(b['gap_hz'],a['gap_hz']*8)
    assert a['rate_sum_hz'][1]==4*a['rate_sum_hz'][0]
    with pytest.raises(ValueError):measures(-e)
