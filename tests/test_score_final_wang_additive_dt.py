import numpy as np
import pytest

from tools import score_final_wang_additive_dt as additive


def native(latencies):
    return additive.make_native([
        dict(noise_level=.68, label=i, source_id=f"image/{i}", choice=i,
             tie=False, timeout=False, gap_hz=1.+i, L_s=latency)
        for i, latency in enumerate(latencies)
    ], 3)


CALIBRATION = {"DT": {"scale": 2.}, "C": {"theta": [.5, .3, .2]}}


def test_offset_is_median_of_class_noise_residuals_at_unit_slope():
    result = additive.fit_offset(native([.2, .3, .4]), [.6, .5, 1.])
    assert result["latency_coefficient"] == 1.
    assert np.isclose(result["offset_s"], .4)
    assert result["method"] == "median of equally weighted cell residuals"


def test_prediction_preserves_exact_confidence_uses_actual_raw_latency():
    observed = native([0., .42, .52])
    projected, invalid = additive.additive_means(observed, CALIBRATION, .2)
    np.testing.assert_allclose(projected["DT"], [.2, .62, .72])
    np.testing.assert_array_equal(projected["C"], additive.fixed.means(observed, CALIBRATION)["C"])
    assert invalid == 0


def test_nonpositive_prediction_is_invalid_and_preserves_confidence():
    observed = native([.2, .4, .6])
    projected, invalid = additive.additive_means(observed, CALIBRATION, -.3)
    assert invalid == 1
    assert np.isnan(projected["DT"]).all()
    np.testing.assert_array_equal(projected["C"], additive.fixed.means(observed, CALIBRATION)["C"])
    with pytest.raises(ValueError, match="finite positive DT"):
        additive.fit_offset(observed, [.01, .02, .03])
