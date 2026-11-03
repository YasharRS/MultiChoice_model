import numpy as np
from tools.propose_native_critic_wang import interpolation_pool, choice_fields
from scipy.spatial.distance import jensenshannon


def test_parameter_pool_is_deterministic_and_in_measured_hull():
    points = np.vstack((np.zeros(4), np.eye(4)))
    pool, w = interpolation_pool(points, points[0], power=5)
    repeated, _ = interpolation_pool(points, points[0], power=5)
    np.testing.assert_array_equal(pool, repeated)
    np.testing.assert_allclose(w.sum(axis=1), 1.)
    np.testing.assert_allclose(pool[16:], (w@points)[16:])
    np.testing.assert_allclose(pool[:16], .25*(w@points)[:16])
    assert (pool >= 0).all() and (pool.sum(axis=1) <= 1.+1e-12).all()


def test_forecast_score_keeps_unresolved_responses_and_matches_SciPy():
    h = np.array([[.6, .3, .1, 0., 0.], [.2, .5, .3, 0., 0.]])
    p = np.array([[.5, .3, .1, .1, 0.], [.1, .4, .2, 0., .3]])
    value = choice_fields(h, p, np.array([0, 1]), 3)[0]
    expected = np.mean([jensenshannon(a, b, base=2)**2 for a, b in zip(h, p)])
    assert abs(value[0]-expected) < 1e-12
    np.testing.assert_allclose(value[1:], [.1, .1, .05, .15])
