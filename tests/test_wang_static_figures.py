"""The static trajectory transform must preserve the stated physical meaning."""
import numpy as np

from tools.plot_wang_figures import _trajectory_coordinates
from tools.wang_visual_data import contrast_basis


def test_three_choice_trajectory_keeps_all_absolute_rates():
    rates = np.array([[[1., 2.], [3., 4.], [5., 6.]]])
    coordinates = _trajectory_coordinates(rates, 3)
    np.testing.assert_array_equal(coordinates, [[[1., 3., 5.], [2., 4., 6.]]])


def test_four_choice_contrasts_drop_only_common_activity():
    rates = np.array([[[10., 20.], [30., 40.], [50., 60.], [70., 80.]]])
    coordinates = _trajectory_coordinates(rates, 4)
    shifted = _trajectory_coordinates(rates + 17., 4)
    np.testing.assert_allclose(coordinates, shifted, atol=2e-14, rtol=0)
    centered = np.moveaxis(rates, 1, 2)
    centered = centered - centered.mean(axis=-1, keepdims=True)
    reconstructed = coordinates @ contrast_basis(4).T
    np.testing.assert_allclose(reconstructed, centered, atol=2e-14, rtol=0)
