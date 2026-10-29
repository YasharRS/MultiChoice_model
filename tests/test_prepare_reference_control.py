"""Offline guards against submitting the broad experiment for a clean control."""
import ast
import hashlib
import json

import nbformat
import pytest

from tools import prepare_reference_control as builder
from tools.kaggle_parallel_vision import prepare_job


@pytest.mark.parametrize("embed_wheel", [False, True])
@pytest.mark.parametrize("task_id", ["3class", "4class"])
def test_single_private_fresh_control_and_exact_notebook_identity(tmp_path, monkeypatch, embed_wheel, task_id):
    source = tmp_path / "source"
    (source / "tools").mkdir(parents=True)
    (source / "tools/vision_reference_control.py").write_text("# restricted runner\n")
    monkeypatch.setattr(builder, "ROOT", source)
    monkeypatch.setattr(builder, "source_bundle", lambda *a: (b"source", {"files": {}}))
    monkeypatch.setattr(builder, "vendor_bundle", lambda *a: (b"vendor", {"files": {}}))
    monkeypatch.setattr(builder, "verify_wheel", lambda *a: (b"wheel", {
        "filename": "reviewed.whl", "sha256": hashlib.sha256(b"wheel").hexdigest()}))
    path = builder.prepare(tmp_path / "prepared", "20261029t000000z", embed_wheel=embed_wheel, task_id=task_id)
    manifest = json.loads(path.read_text())
    assert len(manifest["jobs"]) == 1
    job = manifest["jobs"][0]
    assert job["account"] == job["profile"] == "yasharrs"
    assert job["tasks"] == [task_id] and job["profiles"] == ["v31_reference"]
    counts = {"train_clean": 1496, "test_clean": 144} if task_id == "4class" else {"train_clean": 1122, "test_clean": 108}
    assert job["expected_counts"] == {task_id: counts}
    assert job["expected_checkpoint_sha256"] == {task_id: builder.EXPECTED_CHECKPOINTS[task_id]}
    assert all(job["execution"][x] is False for x in ("snn_training", "wang_fitting", "noisy_images", "svm", "temporal_prefixes"))
    metadata, _, _ = prepare_job(job)
    assert metadata["is_private"] and metadata["enable_gpu"] and metadata["enable_internet"] is not embed_wheel
    assert metadata["machine_shape"] == "NvidiaTeslaT4" and not metadata["kernel_sources"]
    notebook = nbformat.read(job["directory"] + "/vision_job.ipynb", as_version=4)
    assert ("OFFLINE_WHEEL_BASE64" in notebook.cells[3].source) is embed_wheel
    assert "task_id=JOB" in notebook.cells[-1].source
    assert ("97.2222%" in notebook.cells[0].source) is (task_id == "4class")
    execute = ast.parse(notebook.cells[-1].source)
    calls = [node for node in ast.walk(execute) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
    assert sum(node.func.id == "run_control" for node in calls) == 1
    assert not any(node.func.id in {"run_experiments", "run_cached_evaluation", "train_layer"} for node in calls)
    with pytest.raises(FileExistsError):
        builder.prepare(tmp_path / "prepared", "20261029t000000z")
    notebook_path = path.parent / job["job"] / "vision_job.ipynb"
    notebook_path.write_text(notebook_path.read_text() + " ")
    with pytest.raises(RuntimeError, match="hash changed"):
        prepare_job(job)


@pytest.mark.parametrize("value", ["old", "20261029/000000z", "20261029t00000z", "../../escape"])
def test_run_id_cannot_create_unexpected_paths(tmp_path, value):
    with pytest.raises(ValueError):
        builder.prepare(tmp_path / "unused", value)
    assert not (tmp_path / "unused").exists()
