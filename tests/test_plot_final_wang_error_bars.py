import numpy as np

from tools import plot_final_wang_error_bars as plot


def test_one_repeat_has_no_neural_interval_and_keeps_omissions():
    values = np.array([[[[[100., .2, 60.]], [[0., np.nan, np.nan]]]]])
    point, ci, missing, boot_missing = plot.neural_curves(values, np.array([[[[0], [2]]]]), 1, 40, 7)
    np.testing.assert_allclose(point[0, 0], [50, .2, 60])
    np.testing.assert_allclose(missing, [[0, 50]])
    assert ci is None and boot_missing is None


def test_repeat_resampling_preserves_each_across_every_noise():
    values = np.zeros((2, 1, 1, 2, 3))
    values[0, 0, 0, :, 0] = [25, 50]
    values[1, 0, 0, :, 0] = [75, 100]
    states = np.zeros((2, 1, 1, 2), dtype=int)
    point, boot, _, _ = plot.neural_curves(values, states, 1, 100, 1)
    np.testing.assert_array_equal(point[0, :, 0], [50, 75])
    np.testing.assert_array_equal(boot[:, 0, 1, 0] - boot[:, 0, 0, 0], np.full(100, 25))


def test_human_cluster_resampling_keeps_all_noise_versions_together():
    values = np.zeros((2, 2, 2, 4))
    values[..., 1] = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
    point, boot = plot.human_curves({"subjects": ["00", "01"], "arrays": [values]}, 100, 1)
    np.testing.assert_array_equal(point[0, :, 1], [4, 5])
    np.testing.assert_array_equal(boot[:, 0, 1, 1] - boot[:, 0, 0, 1], np.ones(100))
