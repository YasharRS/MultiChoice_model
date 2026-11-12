"""Check causality, label symmetry, and the physical dose-matched control."""

import numpy as np

from tools.audit_goal42_causal_challenger_weight import challenger_gain, project, static_gains


def test_identical_current_rates_can_differ_because_of_past_evidence():
    rates = np.array([[[80., 20., 0.], [10., 50., 0.], [1., 2., 9.]],
                      [[20., 80., 0.], [10., 50., 0.], [2., 9., 1.]]])
    widths = np.array([333, 334, 333])
    gains = challenger_gain(rates, widths)
    np.testing.assert_allclose(gains[:, 1], [1. + .5 * 40. / 90., 1.])
    changed = rates.copy()
    changed[:, 2] = 1e4
    np.testing.assert_array_equal(gains[:, :2], challenger_gain(changed, widths)[:, :2])
    np.testing.assert_array_equal(gains, challenger_gain(rates[:, :, [2, 0, 1]], widths))


def test_fixed_control_dose_matches_training_only():
    rng = np.random.default_rng(44)
    rates = rng.integers(0, 80, size=(9, 4, 3)).astype(float)
    widths = np.array([333, 334, 333, 200])
    inner = np.tile([0, 1, 2], 3)
    gains = challenger_gain(rates, widths)
    fixed = static_gains(rates, gains, inner)
    train = inner != 0
    np.testing.assert_allclose((rates[train].sum(axis=2) * gains[train]).sum(axis=0),
                               rates[train].sum(axis=2).sum(axis=0) * fixed[0])
    changed = rates.copy()
    changed[~train] = 0.
    control = static_gains(changed, challenger_gain(changed, widths), inner)
    np.testing.assert_array_equal(control[0], fixed[0])
    zeros = np.zeros_like(rates)
    np.testing.assert_array_equal(project(zeros, gains, widths), np.zeros((len(rates), 3)))

