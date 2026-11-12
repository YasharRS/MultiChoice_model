"""Check that reciprocal scorer rejects altered GPU argument identity and focal misses."""
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from decision.config import WangConfig
from decision.goal40_reciprocal_nmda import DEFAULT_PAIR, fraction_vector
from tools.score_goal40_k4_reciprocal_nmda import (
    ARMS, FRACTION_VAR, TIMED_VAR, focal_report, fraction_receipt,
)


class Inventory:
    def __init__(self, root):
        self.root = root

    def get(self, path):
        return self.root / path

    def json(self, path):
        return json.loads(self.get(path).read_text(encoding="utf-8"))


def receipt_fixture(tmp_path):
    cfg = WangConfig(4, batch_size=2)
    rates = np.arange(32, dtype=np.float64).reshape(4, 2, 4)
    fractions = [0., .25]
    _, value = fraction_vector(cfg, DEFAULT_PAIR, fractions)
    packed = np.concatenate((rates, np.zeros((4, 2, 1))), axis=-1).reshape(4, 10)
    payload = tmp_path / "arg.readback.npz"
    np.savez(payload, **{FRACTION_VAR: value})
    rows = [{"variable": key, "kind": kind, "shape": list(array.shape), "sha256": sha256(array.tobytes()).hexdigest()}
            for key, kind, array in ((FRACTION_VAR, "VariableView", value), (TIMED_VAR, "TimedArray", packed))]
    meta = dict(status="device_run_completed_readback_verified", original_variable_names_preserved=True,
                no_physical_parameter_or_equation_change=True, argument_order_preserved=True,
                arrays=rows, parameter_readback=[dict(variable=FRACTION_VAR, passed=True, elements=value.size)],
                readback_payload=dict(file_name=payload.name, bytes=payload.stat().st_size,
                                      sha256=sha256(payload.read_bytes()).hexdigest()))
    return cfg, rates, fractions, meta


def test_fraction_receipt_attests_physical_slots_and_rates(tmp_path):
    cfg, rates, fractions, meta = receipt_fixture(tmp_path)
    path = tmp_path / "arg.json"
    path.write_text(json.dumps(meta), encoding="utf-8")
    inv = Inventory(tmp_path)
    assert fraction_receipt(inv, path.name, rates, cfg, fractions)["path"] == str(path)
    with pytest.raises(ValueError, match="Wrong actual device reciprocal fraction"):
        fraction_receipt(inv, path.name, rates, cfg, fractions[::-1])
    with pytest.raises(ValueError, match="Actual argument differs"):
        fraction_receipt(inv, path.name, rates[:, ::-1, :], cfg, fractions)
    meta["arrays"].pop()
    path.write_text(json.dumps(meta), encoding="utf-8")
    assert fraction_receipt(inv, path.name, None, cfg, fractions)["path"] == str(path)


def test_two_reciprocal_directions_need_real_moves_toward_human():
    target = SimpleNamespace(k=4, groups=[(.92, 2), (.92, 3)], matrix=np.array([
        [0., 0., .75, .25, 0., 0.], [0., 0., .25, .75, 0., 0.],
    ]))
    model = {arm: [] for arm in ARMS}
    for label in (2, 3):
        for i in range(4):
            base = dict(noise_level=.92, label=label, source_id=f"{label}/{i}",
                        tie=False, timeout=False, L_s=.6, gap_hz=20.)
            model["reference"].append(dict(base, choice=label))
            model["candidate"].append(dict(base, choice=5-label if i == 0 else label))
    assert all(row["passed"] for row in focal_report(target, model).values())
    model["candidate"][0]["choice"] = 2
    assert not focal_report(target, model)["cup_to_pear"]["passed"]
    model["candidate"][0]["choice"] = 3
    model["candidate"][1]["choice"] = 3
    assert not focal_report(target, model)["cup_to_pear"]["passed"]
