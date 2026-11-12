from copy import deepcopy
import json

import pytest

from tools.finalize_goal43_t11_recurrence import verify_on
from tools.protected_kinetic_api import bind


@pytest.fixture
def receipts(tmp_path):
    source = [dict(index=i, slot=i % 20, label=i % 3, noise=.92,
                   batch=5 + i // 20, fixed=i % 3, accumulated=(i + 1) % 3)
              for i in range(420)]
    lock = tmp_path / "archived_lock.json"
    inventory = {"sha256": "original"}
    scoring = {"sha256": "scoring"}
    lock.write_text(json.dumps(dict(status="locked_before_protected_ON_decode", human_outcomes_allowed=False,
                                    held_outcomes_allowed=False, original_inventory=inventory,
                                    scoring_registration=scoring)), encoding="utf-8")
    original = dict(status="verified_all_archived_ON_readouts", owned_rows=420,
                    human_outcomes_opened=False, held_outcomes_opened=False,
                    original_inventory=inventory, registration=bind(lock),
                    original_blank_boundary=4.1, rows=source)
    paired = dict(status="verified_exact_paired_t11_bank", paths=420,
                  native_nominal_gates_passed=True, human_targets_opened=False, held_outcomes_opened=False,
                  original_inventory=deepcopy(original["original_inventory"]),
                  scoring_registration=deepcopy(scoring),
                  nominal=[dict(device=i, nominal={"ON": {"boundary": 4.1}}) for i in (0, 1)],
                  rows=[dict(index=r["index"], slot=r["slot"], label=r["label"], noise=r["noise"],
                             original_batch=r["batch"], fixed_ON=r["fixed"], accumulated_ON=r["accumulated"])
                        for r in reversed(source)])
    return original, paired


def test_archived_ON_parity_joins_by_index(receipts):
    verify_on(*receipts)


@pytest.mark.parametrize("field", ["slot", "original_batch", "fixed_ON", "accumulated_ON"])
def test_archived_ON_parity_rejects_wrong_image_rows(receipts, field):
    original, paired = receipts
    paired["rows"][0][field] += 1
    with pytest.raises(ValueError, match="physical identity or readout differs"):
        verify_on(original, paired)


def test_archived_ON_parity_rejects_a_duplicate_image(receipts):
    original, paired = receipts
    paired["rows"][0]["index"] = paired["rows"][1]["index"]
    with pytest.raises(ValueError, match="coverage differs"):
        verify_on(original, paired)


def test_archived_ON_parity_rejects_changed_blank_boundary(receipts):
    original, paired = receipts
    paired["nominal"][1]["nominal"]["ON"]["boundary"] += .001
    with pytest.raises(ValueError, match="nominal boundary differs"):
        verify_on(original, paired)


def test_archived_ON_parity_rejects_a_different_scoring_lock(receipts):
    original, paired = receipts
    paired["scoring_registration"]["sha256"] = "different"
    with pytest.raises(ValueError, match="scoring registration identity differs"):
        verify_on(original, paired)
