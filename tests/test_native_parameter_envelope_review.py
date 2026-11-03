"""Independent scalar checks retain unresolved choices and relaxed mass limits."""
import numpy as np
import pytest
from scipy.spatial.distance import jensenshannon
from tools.review_native_parameter_envelope import scalar_box


def test_single_measured_point_reproduces_full_JSD_with_timeout():
    h = np.array([[.6, .4, 0., 0.]])
    p = np.array([[[.2, .5, 0., .3]]])
    result = scalar_box(h, p, [0])
    assert result['choice_JSD_lower_bound'] == pytest.approx(jensenshannon(h[0], p[0, 0], base=2)**2)
    assert result['accuracy_MAE_lower_bound'] == pytest.approx(.4)
    with pytest.raises((ValueError, AssertionError)):
        scalar_box(h[:, :2], p[:, :, :2], [0])


def test_box_mass_is_optimistic_and_can_be_unnormalized():
    h = np.array([[.2, .3, .5, 0., 0.]])
    p = np.array([[[.5, .5, 0., 0., 0.]], [[.5, 0., .5, 0., 0.]]])
    result = scalar_box(h, p, [0])
    assert sum(result['relaxed_clipped_mass'][0]) == pytest.approx(1.3)
    for weight in np.linspace(0., 1., 101):
        candidate = weight*p[0, 0]+(1.-weight)*p[1, 0]
        assert result['choice_JSD_lower_bound'] <= jensenshannon(h[0], candidate, base=2)**2+1e-12
    assert result['accuracy_MAE_lower_bound'] == pytest.approx(.3)
