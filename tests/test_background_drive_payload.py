"""The parameter-effect check must compare the same numeric spike schema.

Brian's collect() returns nested raster dictionaries; recorded NPZs are flat.
The previous executor passed the nested form to the flat-array comparator.
"""
import ast
from pathlib import Path

import numpy as np
import pytest

from behavioral.research.dual_gpu import native_equal
from decision.runner import _array_payload
from tools.background_drive_source import PARENTS, derive


def native_output():
    raster = dict(indices=np.array([4, 2]), times_ms=np.array([.1, .1]),
                  trial_ids=np.array([0, 0]), pool_ids=np.array([1, 0]))
    return dict(pool_counts=np.zeros((20, 3, 30000), dtype=np.uint16),
                time_ms=np.arange(30000) * .1,
                raster=raster, raster_i={k: v.copy() for k, v in raster.items()},
                metadata=dict(precision="float64"))


def test_real_collect_container_requires_the_existing_numeric_serializer():
    raw = native_output()
    saved = {key: value.copy() for key, value in _array_payload(raw).items()}
    with pytest.raises(KeyError, match="raster_indices"):
        native_equal(saved, raw)
    assert native_equal(saved, _array_payload(raw))["passed"]
    raw["pool_counts"][0, 0, 1] = 1
    comparison = native_equal(saved, _array_payload(raw))
    assert not comparison["passed"]
    assert not comparison["checks"]["pool_counts"]
    assert comparison["checks"]["time_ms"]


def test_serialization_retains_inhibitory_raster_and_atomic_order_check():
    raw = native_output()
    saved = {key: value.copy() for key, value in _array_payload(raw).items()}
    for key in raw["raster"]:
        raw["raster"][key] = raw["raster"][key][::-1]
    assert native_equal(saved, _array_payload(raw))["passed"]
    raw["raster_i"]["indices"][0] += 1
    assert not native_equal(saved, _array_payload(raw))["checks"]["raster_i"]


def test_repaired_executor_is_the_exact_parent_derivation_and_calls_serializer():
    root = Path(__file__).resolve().parents[1]
    parent = (root / PARENTS["gpu"][0]).read_bytes()
    code = (root / "behavioral/research/background_drive_gpu.py").read_bytes()
    assert code == derive(parent, "gpu")
    tree = ast.parse(code)
    save = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "save_batch")
    calls = [n for n in ast.walk(save) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "native_equal"]
    assert len(calls) == 1
    assert ast.unparse(calls[0].args[1]) == "_array_payload(raw)"
