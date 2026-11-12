import sys

import numpy as np
import pytest

from tools.verify_goal43_t11_recurrence_arguments import verify_geometry, verify_source


def test_repair_changes_only_runtime_argument_composition():
    old, corrected = verify_source()
    assert old["sha256"] != corrected["sha256"]


@pytest.mark.parametrize("batch_size", [1, 20])
def test_real_brian_argument_identity_and_transport(batch_size):
    pytest.importorskip("brian2")
    if sys.platform == "win32" and np.lib.NumpyVersion(np.__version__) < "2.0.0":
        pytest.skip("Brian2 linked indices need NumPy 2 on this Windows runtime; run with the Wang runtime")
    proof = verify_geometry(batch_size)
    assert set(proof["original_failures"]) == {"ON", "OFF"}
    for arm in proof["corrected"].values():
        assert arm["inherited_key_identity_and_order"]
        assert arm["sensory_TimedArray"]["sent_to_executable"] is (batch_size == 20)
