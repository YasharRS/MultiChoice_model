import numpy as np
from tools.audit_causal_confidence_evidence import integrate_before,unique_choice


def test_incoming_evidence_does_not_see_future_bins_or_create_zero_input_activity():
    rates=np.array([[4.,0.,0.],[0.,8.,0.],[0.,0.,16.]])
    bounds=np.array([0.,.0333,.0667,.1])
    before=integrate_before(rates,bounds,.05)
    changed=rates.copy();changed[2]*=1000
    np.testing.assert_array_equal(before,integrate_before(changed,bounds,.05))
    np.testing.assert_allclose(before,[.1332,.1336,0.])
    np.testing.assert_array_equal(integrate_before(rates,bounds,0.),np.zeros(3))
    np.testing.assert_array_equal(integrate_before(np.zeros_like(rates),bounds,3.),np.zeros(3))
    np.testing.assert_allclose(integrate_before(rates,bounds,3.),np.diff(bounds)@rates)
    assert unique_choice([1.,1.,0.])==3 and unique_choice([0.,0.,0.])==4
