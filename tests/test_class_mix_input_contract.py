import unittest
import numpy as np

from bridge.class_mix_capsule import apply_matrix


class InputContract(unittest.TestCase):
    def setUp(self):
        self.matrix = np.array([[.8, .1, .1, 0.], [0., 1., 0., 0.],
                                [.1, 0., .9, 0.], [0., .1, .2, .7]], dtype=np.float64)

    def test_zero_and_future_causality_and_total_activity(self):
        rng = np.random.default_rng(42)
        e = rng.random((3, 30, 4))
        after = apply_matrix(e, self.matrix)
        np.testing.assert_allclose(after.sum(2), e.sum(2), rtol=0, atol=1e-14)
        np.testing.assert_array_equal(apply_matrix(np.zeros_like(e), self.matrix), np.zeros_like(e))
        changed = e.copy(); changed[:, 15:] *= 7
        np.testing.assert_array_equal(apply_matrix(changed, self.matrix)[:, :15], after[:, :15])

    def test_fixed_global_mixing_is_not_per_image_normalization(self):
        e = np.array([[[1., 0., 0., 0.]], [[3., 0., 0., 0.]]])
        a = apply_matrix(e, self.matrix)
        np.testing.assert_array_equal(a[1], 3 * a[0])
        np.testing.assert_array_equal(apply_matrix(e, np.eye(4)), e)

    def test_reject_negative_or_nonconserving_matrix(self):
        e = np.ones((1, 30, 4))
        for invalid in (2 * self.matrix, -self.matrix, np.full((4, 4), np.nan)):
            with self.assertRaises(ValueError):
                apply_matrix(e, invalid)


if __name__ == '__main__':
    unittest.main()
