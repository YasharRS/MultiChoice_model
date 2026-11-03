import numpy as np
import pytest
from behavioral.research.native_conditional_critic import features as old_features
from behavioral.research.native_physical_critic import features, rate_logit_vjp


@pytest.mark.parametrize('k', (3, 4))
def test_physical_metadata_invariance_and_class_permutation(k):
    rng = np.random.default_rng(31+k)
    rates, pars = rng.exponential(100., size=(3, 30, k)), rng.normal(size=(3, 4))
    original = features(rates, pars)
    changed = pars.copy()
    changed[:, :2] += rng.normal(0, 20, size=(3, 2))
    np.testing.assert_array_equal(features(rates, changed), original)
    permutation = np.arange(k)[::-1]
    after = features(rates[:, :, permutation], pars)
    np.testing.assert_allclose(after[:, :k], original[:, permutation], rtol=0, atol=1e-14)
    np.testing.assert_allclose(after[:, k:], original[:, k:], rtol=0, atol=1e-14)
    columns = list(range(12))+[12+j*4+p for j in range(12) for p in (2, 3)]
    columns += [60+j for j in (0, 1, 2, 3, 6, 7)]+[68+j for j in (0, 1, 2, 3, 6, 7)]
    np.testing.assert_array_equal(original, old_features(rates, pars, 'conditional')[:, :, columns])


@pytest.mark.parametrize('k', (3, 4))
def test_physical_rate_gradient_against_directional_difference(k):
    rng = np.random.default_rng(45+k)
    rates, pars = rng.exponential(100., size=(2, 30, k)), rng.normal(size=(2, 4))
    record = dict(status='converged', theta=rng.normal(size=48), rms=rng.uniform(.4, 2, size=48))
    adjoint, direction = rng.normal(size=(2, k+2)), rng.normal(size=rates.shape)
    value = lambda r: float(np.sum((features(r, pars)@(record['theta']/record['rms']))*adjoint))
    epsilon = 1e-4
    difference = (value(rates+epsilon*direction)-value(rates-epsilon*direction))/(2*epsilon)
    derivative = float(np.sum(rate_logit_vjp(rates, pars, record, adjoint)*direction))
    np.testing.assert_allclose(derivative, difference, rtol=1e-6, atol=1e-8)
    with pytest.raises(ValueError):
        rate_logit_vjp(rates, pars, dict(record, status='invalid_convergence'), adjoint)


def test_physical_domain_and_zero_rate_guard():
    rates, pars = np.zeros((2, 30, 3)), np.zeros((2, 4))
    design = features(rates, pars)
    assert (design[:, :3] == 0).all()  # no fictitious selective input feature
    assert design[:, 3, 36].tolist() == [1., 1.]  # background tie intercept is technical
    with pytest.raises(ValueError):
        features(rates-1, pars)


def test_independent_scalar_reviewer_reconstructs_physical_features():
    from tools.review_native_physical_critic import matrices
    rng = np.random.default_rng(49)
    data = dict(rates=rng.exponential(200., size=(3, 30, 4)), parameters=rng.normal(size=(3, 4)))
    replay = matrices(data)
    for kind in ('temperature', 'conditional', 'physical'):
        np.testing.assert_allclose(features(data['rates'], data['parameters'], kind), replay[kind], rtol=0, atol=1e-12)
