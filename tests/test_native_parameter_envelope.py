"""The relaxed bound must never impersonate a feasible shared model."""
import numpy as np
import pytest
from scipy.spatial.distance import jensenshannon
from behavioral.research.native_parameter_envelope import bounds


def test_single_atom_matches_exact_JS_and_counts_missing_decisions():
    h=np.array([[.6,.4,0.,0.]])
    q=np.array([[[.8,.1,0.,.1]]])
    value=bounds(h,q,[0])
    np.testing.assert_allclose(value['choice_JSD_lower_bound'],jensenshannon(h[0],q[0,0],base=2)**2,rtol=0,atol=1e-14)
    assert value['accuracy_MAE_lower_bound']==pytest.approx(.2)
    assert value['clipped_mass_is_not_a_probability_model']
    assert not value['true_probability_confidence_bound']


def test_box_bound_is_below_every_shared_mixture_without_fitting_weights():
    h=np.array([[.5,.3,.2,0.,0.],[.3,.1,.6,0.,0.]])
    p=np.array([[[.8,.1,.1,0.,0.],[.7,.1,.2,0.,0.]],
                [[.6,.1,.1,0.,.2],[.5,.1,.3,0.,.1]],
                [[.7,.2,.1,0.,0.],[.6,.1,.3,0.,0.]]])
    result=bounds(h,p,[0,2])
    for a in np.linspace(0,1,11):
        for b in np.linspace(0,1-a,11):
            w=np.array([a,b,1-a-b]);q=np.einsum('m,mgr->gr',w,p)
            js=np.mean([jensenshannon(x,y,base=2)**2 for x,y in zip(h,q)])
            acc=np.mean(abs(q[np.arange(2),[0,2]]-h[np.arange(2),[0,2]]))
            assert result['choice_JSD_lower_bound']<=js+1e-14
            assert result['accuracy_MAE_lower_bound']<=acc+1e-14
    assert not result['global_mixture_weights_fitted']


def test_empty_native_bank_or_dropped_timeout_coordinate_is_rejected():
    with pytest.raises(ValueError):bounds([[1,0,0,0]],np.zeros((0,1,4)),[0])
    with pytest.raises(ValueError):bounds([[1,0]],[[[1,0]]],[0])
