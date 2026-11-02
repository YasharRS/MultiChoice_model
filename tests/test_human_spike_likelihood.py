import numpy as np
import pytest
from behavioral.research.human_spike_likelihood import loss_gradient, crossentropy, fit
from behavioral.research.human_spike_bridge import evidence


def fixture(k=3):
    rng = np.random.default_rng(31)
    phi = rng.random((18, 5, 6))
    weights = rng.uniform(.1, 1., (6, k))
    prior = rng.uniform(-.2, .3, (6, k))
    counts = rng.random((18, k)); counts /= counts.sum()
    lengths = np.full(5, .2)
    return phi, weights, prior, counts, lengths


@pytest.mark.parametrize('k', [3, 4])
def test_gradient_matches_finite_differences_and_class_permutation(k):
    x, w, prior, counts, dt = fixture(k)
    value, gradient = loss_gradient(w, x, counts, prior, .001, dt)
    for pos in [(0, 0), (3, 1), (5, k-1)]:
        step = np.zeros_like(w); step[pos] = 1e-6
        numeric = (loss_gradient(w+step, x, counts, prior, .001, dt)[0]
            - loss_gradient(w-step, x, counts, prior, .001, dt)[0]) / 2e-6
        assert numeric == pytest.approx(gradient[pos], abs=1e-8)
    perm = np.roll(np.arange(k), 1)
    other, g = loss_gradient(w[:, perm], x, counts[:, perm], prior[:, perm], .001, dt)
    assert other == pytest.approx(value, abs=1e-14)
    np.testing.assert_allclose(g, gradient[:, perm], atol=1e-14, rtol=1e-14)


def test_zero_input_floor_is_only_in_the_loss_not_sensory_activity():
    x, w, prior, counts, dt = fixture()
    x[:] = 0
    value, g = loss_gradient(w, x, counts, prior, .001, dt)
    assert value == pytest.approx(np.log(3)+.001*np.sum((w-prior)**2))
    np.testing.assert_allclose(g, .002*(w-prior), rtol=0, atol=1e-15)
    np.testing.assert_array_equal(evidence(x, w), np.zeros((18, 5, 3)))


def test_fractional_human_choices_fit_without_an_intercept_or_changed_features():
    k = 3
    x = np.repeat(np.eye(k)[np.arange(30) % k, None, :], 5, axis=1)
    prior = np.eye(k)*2
    warm = prior + .1
    target = np.full((30, k), .15); target[np.arange(30), np.arange(30) % k] = .7
    counts = target/30
    old = crossentropy(warm, x, counts, np.full(5, .2))
    original = x.copy()
    result, weights = fit(x, counts, prior, warm, .0001, np.full(5, .2), seconds=3.)
    assert result['status'] == 'converged'
    assert result['loss'] <= result['initial_loss']
    assert crossentropy(weights, x, counts, np.full(5, .2)) < old
    assert result['gradient_inf'] <= 1e-4
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(evidence(np.zeros_like(x), weights), np.zeros((30, 5, k)))


def test_unobserved_rows_do_not_change_weights_and_deadline_is_invalid():
    x, w, prior, counts, dt = fixture()
    counts[9:] = 0
    a, wa = fit(x, counts, prior, w, .01, dt, seconds=3.)
    y = x.copy(); y[9:] = 1000
    b, wb = fit(y, counts, prior, w, .01, dt, seconds=3.)
    # A nonsmooth ReLU example can reach an ftol stop with a large gradient.
    # It must stay invalid; held-row invariance does not imply convergence.
    assert a['status'] == b['status']
    if a['gradient_inf'] > 1e-4:
        assert a['status'] == 'invalid_nonconverged_or_worse'
    np.testing.assert_array_equal(wa, wb)
    timed, absent = fit(x, counts, prior, w, .01, dt, seconds=1e-12)
    assert timed['status'] == 'deadline' and absent is None
