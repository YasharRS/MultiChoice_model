"""Portable tests. Run with python -m pytest publication/r10/test_release.py."""
from pathlib import Path
import json
import hashlib
import subprocess
import sys

import numpy as np
import pytest


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_verify_without_external_assets():
    subprocess.run([sys.executable, "-B", str(HERE / "replay.py")], check=True)


@pytest.mark.parametrize("k,defined", [(3, 418), (4, 558)])
def test_reference(k, defined):
    task = str(k) + "class"
    pins = read(HERE / "artifact_sha256.json")
    protocol = read(HERE / task / "protocol.json")
    rows = read(HERE / task / "extraction.json")["rows"]
    split = read(HERE / task / "split.json")
    assert len(rows) == k * 180 and len({x["image_sha256"] for x in rows}) == k * 180
    assert not set(split["training_sources"]) & set(split["validation_sources"])
    assert not set(x["source_id"] for x in rows) & set(split["training_sources"] + split["validation_sources"])
    assert len([p for p in pins if p.startswith(task + "/raw/r")]) == (50 if k == 3 else 60)
    if k == 3:
        assert pins[task + "/input_capsule.npz"] == protocol["candidate"]["capsule_sha256"]
        assert len(read(HERE / "selection/starts3.json")["moves"]) == 132
    else:
        for name, digest in protocol["locks"]["reference_sha256"].items():
            assert hashlib.sha256((HERE / "reference" / name).read_bytes()).hexdigest() == digest
        assert len(read(HERE / "selection/starts4.json")) == 6
    with np.load(HERE / "reference/aggregate_reference.npz", allow_pickle=False) as ref:
        assert ref[task + "__confidence_C1_mask"].sum() == defined
        np.testing.assert_array_equal(ref[task + "__source_id"], [x["source_id"] for x in rows])
        np.testing.assert_array_equal(ref[task + "__noise"], [x["noise"] for x in rows])
        np.testing.assert_array_equal(ref[task + "__labels"], [x["label"] for x in rows])
    with np.load(HERE / task / "expected.npz", allow_pickle=False) as arrays:
        assert len(arrays["choice"]) == k * 1800
        repeat = arrays["repeat" if k == 3 else "repeat_ids"]
        for r in range(10):
            np.testing.assert_array_equal(np.sort(arrays["image_indices_0"][repeat == r]), np.arange(k * 180))
