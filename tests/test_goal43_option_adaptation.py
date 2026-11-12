import numpy as np

from tools.audit_goal43_option_adaptation import adaptation_direction, envelope, MAX_STRENGTH


def test_adaptation_is_causal_and_preserves_mass_and_support():
    rates = np.array([[[80., 0., 30.], [60., 40., 0.], [0., 0., 0.], [80., 12., 0.]]])
    ticks = np.array([500, 833, 1167, 1500, 1833])
    change = adaptation_direction(rates, ticks)
    assert change[0, 1, 0] < 0 < change[0, 1, 1]
    np.testing.assert_array_equal(change[:, 0], 0.)
    np.testing.assert_array_equal(change[:, 2], 0.)
    modified = rates + MAX_STRENGTH*change
    np.testing.assert_array_equal(modified == 0., rates == 0.)
    np.testing.assert_allclose(modified.sum(axis=2), rates.sum(axis=2), atol=1e-12)
    swapped = [2, 0, 1]
    np.testing.assert_allclose(adaptation_direction(rates[:, :, swapped], ticks), change[:, :, swapped], atol=1e-12)
    changed_suffix = rates.copy()
    changed_suffix[:, 2:] += 10.
    np.testing.assert_array_equal(adaptation_direction(changed_suffix, ticks)[:, :2], change[:, :2])


def test_envelope_requires_simultaneous_coverage_and_checks_interiors():
    easy = (np.array([[1., 1.]]), np.array([[0., 0.]]))
    first = (np.array([[-.1, .2]]), np.array([[1., -1.]]))
    second = (np.array([[-.3, .4]]), np.array([[1., -1.]]))
    result = envelope(easy, [first, second], [1, 1], 1.e-9)
    assert result["max_per_direction"] == [1, 1]
    assert result["max_combined"] == 1
    assert result["meets_all_targets"] is None
    result = envelope(easy, [first, first], [1, 1], 1.e-9)
    assert result["meets_all_targets"]["counts"] == [1, 1]
