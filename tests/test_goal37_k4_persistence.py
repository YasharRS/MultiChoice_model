import numpy as np

from tools.probe_goal37_k4_persistence import innovations, image_diagnostics


def test_positive_change_has_zero_anchor_and_preserves_temporal_causality():
    original = np.ones((2, 30, 4), dtype=np.float64)
    output = innovations(original)
    np.testing.assert_array_equal(output[:, 0], 1)
    np.testing.assert_array_equal(output[:, 1:], 0)
    np.testing.assert_array_equal(innovations(np.zeros_like(original)), 0)
    changed = original.copy()
    changed[:, 10:] *= 3
    np.testing.assert_array_equal(innovations(changed)[:, :10], output[:, :10])
    other_replica = innovations(changed)[1].copy()
    changed[0, 10:] *= 3
    np.testing.assert_array_equal(innovations(changed)[1], other_replica)


def test_zero_and_tied_evidence_do_not_produce_an_argmax_choice():
    e = np.ones((3, 30, 4), dtype=np.float64)
    e[0] = 0
    e[2, :, 2] = 2
    result = image_diagnostics(e, np.ones(30) / 30)
    np.testing.assert_array_equal(result["winner"], [-1, -1, 2])
    np.testing.assert_array_equal(result["zero"], [True, False, False])
    np.testing.assert_array_equal(result["ties"], [False, True, False])
