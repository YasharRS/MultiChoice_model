"""Local notebook/source preparation guards; no accounts, GPU or API calls."""
import ast
import hashlib
import io
import json
from pathlib import Path
import sys
import types
from datetime import datetime, timezone
import zipfile

import nbformat
import pytest

from tools import build_fast_vision_jobs as builder
from tools.kaggle_parallel_vision import prepare_job


@pytest.fixture
def sources(tmp_path, monkeypatch):
    source = tmp_path / "source"
    required = ["vision/__init__.py", "vision/config.py", "vision/workflow.py", "vision/model.py",
                "vision/preprocessing.py", "vision/data.py", "vision/checkpoints.py", "vision/evaluation.py",
                "vision/cache_runner.py", "vision/fit_backend.py", "vision/fit_worker.py", "vision/fit_transforms.py",
                "tools/run_cached_vision_evaluation.py", "vision/kernel_probe.py", "tools/vision_linear_kernel_cv.py",
                "tools/vision_fit_benchmark_core.py", "vision/telemetry.py"]
    for name in required:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('"""Test source only, never executed."""\n', encoding="utf-8")
    (source / "dist").mkdir()
    (source / "dist/vision_kaggle_bundle.zip").write_bytes(b"historical bundle evidence")
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("vendor_manifest.json", json.dumps(dict(files={}, commit_id="test")))
    monkeypatch.setattr(builder, "vendor_bundle", lambda root: (stream.getvalue(), dict(files={}, commit_id="test")))
    return source


def build_extract(tmp_path, sources):
    destination = builder.build(stage="extract", run_id="fast-test", output_root=tmp_path / "extract", source_root=sources)
    manifest = json.loads((destination / "jobs_manifest.json").read_text())
    return destination, manifest


def deployment(tmp_path, manifest):
    state = dict(schema="parallel_vision_deployment_v1", run_id=manifest["run_id"], jobs={})
    for job in manifest["jobs"]:
        state["jobs"][job["job"]] = dict(ref=job["kernel_slug"], version_number=3, kernel_id=123,
                                           account=job["account"], status="COMPLETE")
    path = tmp_path / "extraction_deployment.json"
    path.write_text(json.dumps(state))
    return path, state


def test_extract_uses_three_private_t4_jobs_full_conditions_and_new_bundle(sources, tmp_path):
    destination, manifest = build_extract(tmp_path, sources)
    assert manifest["stage"] == "extract" and manifest["submission_status"] == "not_submitted"
    assert len(manifest["jobs"]) == 3
    assert sum(len(job["profiles"]) for job in manifest["jobs"]) == 4
    assert Path(manifest["bundle_path"]).name == "vision_fast_bundle_fast-test.zip"
    assert (sources / "dist/vision_kaggle_bundle.zip").read_bytes() == b"historical bundle evidence"
    for job in manifest["jobs"]:
        metadata, text, fingerprint = prepare_job(job)
        assert metadata["is_private"] and metadata["enable_gpu"]
        assert metadata["machine_shape"] == "NvidiaTeslaT4"
        assert not metadata["kernel_sources"]
        assert job["expected_input_versions"]["multi-choice"]["version"] == 21
        assert job["expected_input_versions"]["eth-animal"]["version"] == 32
        notebook = nbformat.read(Path(job["directory"]) / "vision_job.ipynb", as_version=4)
        assert "evaluate=False" in notebook.cells[-1].source
        assert "VISION_STAGE extraction COMPLETE" in notebook.cells[-1].source
        assert "fast_feature_manifest.json" in notebook.cells[-1].source
        assert notebook.cells[1].source.startswith("import os")
        assert "OPENBLAS_NUM_THREADS" in notebook.cells[1].source
        assert not job["execution"]["snn_training"] and not job["execution"]["wang_fitting"]
    with zipfile.ZipFile(manifest["bundle_path"]) as archive:
        source_manifest = json.loads(archive.read("bundle_manifest.json"))
        assert not source_manifest["contains_weights"]
        for name, digest in source_manifest["files"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest


def test_cpu_jobs_pin_completed_same_account_source_version_and_avoid_torch(sources, tmp_path):
    directory, extraction = build_extract(tmp_path, sources)
    state_path, _ = deployment(tmp_path, extraction)
    (sources / "vision/evaluation.py").write_text("# Later edits must never enter this CPU run silently.\n")
    destination = builder.build(stage="evaluate", run_id="cpu-test", output_root=tmp_path / "cpu", source_root=sources,
        extraction_manifest=directory / "jobs_manifest.json", extraction_state=state_path)
    manifest = json.loads((destination / "jobs_manifest.json").read_text())
    assert manifest["bundle_sha256"] == extraction["bundle_sha256"]
    assert Path(manifest["bundle_path"]).read_bytes() == Path(extraction["bundle_path"]).read_bytes()
    assert Path(manifest["vendor_path"]).read_bytes() == Path(extraction["vendor_path"]).read_bytes()
    for job in manifest["jobs"]:
        metadata, *_ = prepare_job(job)
        assert not metadata["enable_gpu"] and "machine_shape" not in metadata
        assert metadata["kernel_sources"] == [job["extraction_source"]["ref"] + "/3"]
        assert job["extraction_source"]["account"] == job["account"]
        assert job["bundle_sha256"] == job["extraction_source"]["bundle_sha256"]
        assert job["evaluation_options"]["prefixes"] == [5, 10, 15, 20, 25, 30]
        assert job["evaluation_options"]["fit_backend"] == "subprocess"
        assert job["evaluation_options"]["fit_options"]["native_threads"] == 1
        notebook = nbformat.read(Path(job["directory"]) / "vision_job.ipynb", as_version=4)
        imports = []
        for cell in notebook.cells:
            if cell.cell_type != "code": continue
            for node in ast.walk(ast.parse(cell.source)):
                if isinstance(node, ast.Import): imports.extend(alias.name for alias in node.names)
                if isinstance(node, ast.ImportFrom): imports.append(node.module)
        assert "torch" not in imports and "vision.workflow" not in imports
        assert "run_cached_evaluation(JOB" in notebook.cells[-1].source


@pytest.mark.parametrize("bad", ["status", "version", "account", "run", "ref"])
def test_cpu_source_binding_rejects_incomplete_or_wrong_runs(sources, tmp_path, bad):
    directory, extraction = build_extract(tmp_path, sources)
    state_path, state = deployment(tmp_path, extraction)
    saved = state["jobs"]["3class-both"]
    if bad == "status": saved["status"] = "RUNNING"
    if bad == "version": saved["version_number"] = True
    if bad == "account": saved["account"] = "other"
    if bad == "run": state["run_id"] = "another"
    if bad == "ref": saved["ref"] = "other/job"
    state_path.write_text(json.dumps(state))
    with pytest.raises(ValueError):
        builder.build(stage="evaluate", run_id="cpu-test", output_root=tmp_path / "bad", source_root=sources,
            extraction_manifest=directory / "jobs_manifest.json", extraction_state=state_path)
    assert not (tmp_path / "bad").exists()


def test_preparation_is_immutable_and_requires_cpu_sources(sources, tmp_path):
    build_extract(tmp_path, sources)
    with pytest.raises(FileExistsError): build_extract(tmp_path, sources)
    with pytest.raises(ValueError):
        builder.build(stage="evaluate", output_root=tmp_path / "no-source", source_root=sources)


def test_cpu_bundle_requires_worker_and_cache_runner(sources):
    (sources / "vision/fit_worker.py").unlink()
    with pytest.raises(ValueError, match="fit_worker"):
        builder.source_bundle(sources, "test", "evaluate")


def test_cpu_rejects_changed_extraction_bundle_instead_of_rebuilding(sources, tmp_path):
    directory, extraction = build_extract(tmp_path, sources)
    state_path, _ = deployment(tmp_path, extraction)
    Path(extraction["bundle_path"]).write_bytes(b"modified frozen ZIP")
    with pytest.raises(ValueError, match="ZIP hash differs"):
        builder.build(stage="evaluate", run_id="cpu-test", output_root=tmp_path / "bad", source_root=sources,
            extraction_manifest=directory / "jobs_manifest.json", extraction_state=state_path)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("valid", [True, False])
def test_cpu_runtime_preserves_summary_status_and_archives_small_nested_evidence(tmp_path, monkeypatch, valid):
    output = tmp_path / "vision_outputs"
    files = {"condition/run_manifest.json": "{}", "condition/gray_control.json": "{}",
             "condition/cache/complete.json": "{}", "condition/cache/large.npy": "huge-cache",
             "condition/reports/readout/report.json": "{}", "condition/reports/readout/curve.png": "image",
             "condition/reports/readout/predictions_test_clean.npz": "predictions",
             "condition/reports/readout/model.joblib": "separately backed up model",
             "condition/reports/readout/_fit_cache/train_x.npy": "huge worker data",
             "condition/reports/readout/_fit_cache/result.json": "worker metadata",
             "condition/reports/readout/_fit/train_x.npy": "optional probe worker data"}
    for name, data in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)
    summary = [dict(probe="legacy_lr", status="validated" if valid else "failed")]
    errors = [] if valid else ["A bounded reference fit was invalid"]
    module = types.ModuleType("tools.run_cached_vision_evaluation")
    module.run_cached_evaluation = lambda *args, **kwargs: dict(
        status="complete" if valid else "complete_with_invalid_fits", summary=summary,
        validation_errors=errors, source={"ref": "account/extraction"})
    monkeypatch.setitem(sys.modules, "tools.run_cached_vision_evaluation", module)
    job_manifest = {}
    manifest_path = tmp_path / "remote_job_manifest.json"
    def save(): manifest_path.write_text(json.dumps(job_manifest))
    values = dict(WORKING=tmp_path, OUTPUT_ROOT=output, JOB_MANIFEST=manifest_path,
                  JOB=dict(job="job", extraction_source={"ref": "account/extraction"}),
                  job_manifest=job_manifest, save_job_manifest=save,
                  Path=Path, zipfile=zipfile, datetime=datetime, timezone=timezone)
    exec(builder.EVALUATE, values)
    assert job_manifest["summary"] == summary
    assert job_manifest["validation_errors"] == errors
    assert job_manifest["status"] == ("complete" if valid else "complete_with_invalid_fits")
    assert not job_manifest["execution"]["snn_training"] and job_manifest["execution"]["evaluate"]
    with zipfile.ZipFile(tmp_path / "vision_reports.zip") as archive:
        members = set(archive.namelist())
        assert "remote_job_manifest.json" in members
        assert "vision_outputs/condition/cache/complete.json" in members
        assert "vision_outputs/condition/reports/readout/report.json" in members
        assert not any("_fit" in name or name.endswith((".npy", ".joblib")) for name in members)
