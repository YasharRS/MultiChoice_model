import numpy as np
from scipy.optimize import check_grad
from behavioral.research.native_conditional_critic import features, objective, assignment


def test_conditional_class_permutation_equivariance_and_unresolved_heads():
    rng = np.random.default_rng(7)
    rates = rng.exponential(size=(4, 30, 4))
    circuit = rng.normal(size=(4, 4))
    permutation = [2, 0, 3, 1]
    for model in ('temperature', 'conditional'):
        before = features(rates, circuit, model)
        after = features(rates[:, :, permutation], circuit, model)
        np.testing.assert_allclose(after[:, :4], before[:, permutation], rtol=0, atol=1e-14)
        np.testing.assert_allclose(after[:, 4:], before[:, 4:], rtol=0, atol=1e-14)


def test_conditional_fractional_native_gradient():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(8, 5, 7))
    q = rng.dirichlet(np.ones(5), size=8)
    w = np.ones(8)/8
    theta = rng.normal(size=7)
    error = check_grad(lambda t:objective(t, x, q, w, .01)[0],
                       lambda t:objective(t, x, q, w, .01)[1], theta)
    assert error < 1e-6


def test_native_validation_groups_keep_sources_and_points_indivisible():
    sources = np.tile(np.repeat(['a', 'b', 'c', 'd'], 5), 3)
    labels = np.tile(np.repeat([0, 0, 1, 1], 5), 3)
    points = np.repeat(['p0', 'p1', 'p2'], 20)
    source_fold = assignment(sources, labels, points, 'source', 2)
    point_fold = assignment(sources, labels, points, 'point', 3)
    assert all(len(set(source_fold[sources == source])) == 1 for source in sources)
    assert all(len(set(point_fold[points == point])) == 1 for point in points)
