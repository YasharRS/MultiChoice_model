"""The diagnostic repair tolerates representation-scale excitatory voltage only."""

import numpy as np
import pytest

from tools.repair_goal38_pool_common_precision import comparison
from tools.repair_goal38_pool_common_voltage import compare_voltage


def test_voltage_guard_admits_only_the_registered_local_roundoff():
    reference = np.array([[-60., -50.]], dtype=np.float64)
    step = np.spacing(np.abs(reference))
    actual = reference + step
    result = compare_voltage(reference, actual)
    assert result == dict(nonidentical=2, max_abs_mV=step.max(), max_local_ULP=1.)
    compare_voltage(reference, reference + 4. * step)
    with pytest.raises(ValueError, match="four local float64 ULP"):
        compare_voltage(reference, reference + 5. * step)


@pytest.mark.parametrize("invalid", [np.array([np.nan]), np.array([0.], dtype=np.float32), np.zeros((1, 1))])
def test_voltage_guard_requires_the_original_finite_float64_geometry(invalid):
    with pytest.raises(ValueError, match="Invalid float64 excitatory voltage"):
        compare_voltage(np.array([0.]), invalid)


def test_unaffected_inhibitory_voltage_and_counts_keep_exact_guard():
    current = np.array([-60.])
    with pytest.raises(ValueError, match="other state changed: i_state_V_mV"):
        comparison({"i_state_V_mV": current}, {"i_state_V_mV": np.nextafter(current, 0.)}, False)
    with pytest.raises(ValueError, match="other state changed: pool_counts"):
        comparison({"pool_counts": np.array([0], dtype=np.int32)},
                   {"pool_counts": np.array([1], dtype=np.int32)}, False)
