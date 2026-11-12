import json

import numpy as np
import pytest

from tools import build_goal43_t11_recurrence as builder


def portable_fixture():
    program = np.zeros((29, 20, 30, 3), dtype=np.float64)
    batches = [dict(original_batch=i, phase=phase, items=[{} for _ in range(20)])
               for i, phase in zip((3, 4), builder.NOMINAL, strict=True)]
    index = 0
    for original in range(5, 32):
        active = 15 if original < 17 else 16
        items = [dict(index=i, repeat=0, expected_slot=slot, split="test_noisy")
                 for slot, i in enumerate(range(index, index + active))]
        batches.append(dict(original_batch=original, phase=builder.IMAGE_PHASE, items=items+[None]*(20-active)))
        index += active
    assert index == 420
    plan = dict(schema=builder.PLAN_SCHEMA, setting={}, batches=batches)
    plan["plan_sha256"] = builder.fingerprint(plan)
    anchors = {f"{key}_{number}": None for key in builder.ANCHOR_FIELDS for number in builder.ANCHORS}
    return plan, program, anchors


def test_exact_anchor_padding_scope():
    plan, program, anchors = portable_fixture()
    program[2, 19, 0, 0] = 5.
    builder.verify_portable_inputs(plan, program, anchors)
    program[3, 19, 0, 0] = 5.
    with pytest.raises(ValueError, match="Unowned non-anchor"):
        builder.verify_portable_inputs(plan, program, anchors)


def test_portable_image_rows_reject_labels_and_unregistered_identities():
    plan, program, anchors = portable_fixture()
    image = plan["batches"][2]["items"][0]
    for change in ({"label": 0}, {"index": 540}):
        edited = dict(image, **change)
        plan["batches"][2]["items"][0] = edited
        del plan["plan_sha256"]
        plan["plan_sha256"] = builder.fingerprint(plan)
        with pytest.raises(ValueError, match="Unexpected portable identity"):
            builder.verify_portable_inputs(plan, program, anchors)


def test_slot_zero_raster_is_canonical_and_reconstructs_counts():
    pools = np.zeros((20, 3, 30000), dtype=np.uint32)
    pools[0, 0, 2] = 1
    pools[0, 1, 1] = 1
    data = dict(pool_counts=pools, raster_indices=np.array([3, 241, 722], dtype=np.int32),
                raster_times_ms=np.array([.2, .1, .7]),
                raster_trial_ids=np.array([0, 0, 0], dtype=np.int32),
                raster_pool_ids=np.array([0, 1, 3], dtype=np.int32))
    original = builder.canonical_raster(data, "raster")
    for key in [key for key in data if key.startswith("raster_")]:
        data[key] = data[key][[2, 0, 1]]
    assert builder.canonical_raster(data, "raster") == original
    pools[0, 0, 3] = 1
    with pytest.raises(ValueError, match="does not reconstruct"):
        builder.canonical_raster(data, "raster")


def test_notebook_keeps_scientific_stop_distinct_from_technical_failure(tmp_path):
    seed = """JOB={}
import behavioral.research.goal38_k3_image_oracle_gpu as worker
marker='pinned_cuda_environment.json'
result=worker.run_stage(JOB,'/kaggle/input',output,time.monotonic()+43200,code/'validation_evidence/protected_kinetics')
if result['status']!='complete':raise RuntimeError('Preserved incomplete native stage')
"""
    path = tmp_path / "prior.ipynb"
    path.write_text(json.dumps(dict(cells=[dict(cell_type="code", source=seed)])), encoding="utf-8")
    result = builder.build_notebook(dict(directory=tmp_path), dict(code_file=path.name), dict(wall_seconds=100))
    code = result["cells"][1]["source"]
    assert "if result['status'] not in ('complete','nominal_gate_failed'):" in code
    assert "worker.run_stage(JOB,code/'t11_attribution'" in code
