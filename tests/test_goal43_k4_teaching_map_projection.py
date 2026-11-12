import numpy as np

from tools import audit_goal43_k4_teaching_map_projection as assay


def test_projection_removes_uniform_strength_and_keeps_option_order():
    mapping = np.tile(np.arange(4), 100)
    features = np.tile([.1, .2, .3, .4], 100)[None, None, :]
    expected = np.array([[[-.15, -.05, .05, .15]]])
    np.testing.assert_allclose(assay.project(features, mapping), expected, atol=1e-15, rtol=0.)
    np.testing.assert_allclose(assay.project(features + .25, mapping), expected, atol=1e-15, rtol=0.)


def test_zero_cue_reproduces_protected_predictions_with_unscaled_kernel():
    rng = np.random.default_rng(7)
    groups = np.tile(np.arange(3), 8)
    labels = np.repeat(np.arange(4), 6)
    cells = labels.copy()
    x = rng.random((24, 6))
    target = rng.dirichlet(np.ones(4), size=(2, 24))
    zeros = np.zeros((24, 4))
    predictions = assay.predictions(x, {"potential": zeros, "spike": zeros}, target, labels, cells, groups)
    for name in ("potential", "spike"):
        np.testing.assert_allclose(predictions[name], predictions["W0"], atol=1e-14, rtol=0.)
    assert np.any(predictions["class_noise"] != predictions["W0"])
