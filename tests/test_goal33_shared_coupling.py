import numpy as np
import pytest
from behavioral.research.goal33_shared_coupling import fit_direction,objective,certificate,operator,transform


def test_known_confusion_direction_has_valid_constrained_optimum():
    M=np.eye(3);H=np.array([[.8,.2,0],[.1,.8,.1],[0,.2,.8]])
    f=fit_direction(M,H)
    assert f['objective']<f['identity_objective']
    assert f['certificate']['valid']
    assert not certificate(np.eye(3),objective(np.eye(3),M,H,.01)[1])['valid']


def test_gain_free_identity_preserves_bytes_and_zero_stays_zero():
    e=np.arange(180,dtype=np.float64).reshape(2,30,3);C=np.full((3,3),.1)+np.eye(3)*.7
    assert transform(e,C,1,mix=0,gain=1,temporal_tilt=0).tobytes()==e.tobytes()
    np.testing.assert_array_equal(transform(np.zeros_like(e),C,1,mix=1,gain=1.25,temporal_tilt=.5),0)


def test_connections_preserve_total_mass_without_forcing_image_totals():
    C=np.array([[.8,.2,0],[.1,.8,.1],[0,.2,.8]]);e=np.arange(180,dtype=np.float64).reshape(2,30,3)
    B=operator(C,2,1);np.testing.assert_allclose(B.sum(1),1)
    out=transform(e,C,2,mix=1,gain=1,temporal_tilt=0)
    np.testing.assert_allclose(out.sum(2),e.sum(2))
    np.testing.assert_allclose(transform(e*2,C,2,mix=.7,gain=.8,temporal_tilt=-.4),
        2*transform(e,C,2,mix=.7,gain=.8,temporal_tilt=-.4))


def test_future_bins_do_not_change_earlier_outputs():
    C=np.full((4,4),.05)+np.eye(4)*.8;e=np.ones((2,30,4),dtype=np.float64);future=e.copy();future[:,15:]*=9
    a=transform(e,C,2,mix=.6,gain=.7,temporal_tilt=.4);b=transform(future,C,2,mix=.6,gain=.7,temporal_tilt=.4)
    np.testing.assert_array_equal(a[:,:15],b[:,:15])


def test_invalid_rates_are_rejected_instead_of_clipped():
    with pytest.raises(ValueError):transform(-np.ones((1,30,3)),np.eye(3),0,mix=0,gain=1,temporal_tilt=0)
