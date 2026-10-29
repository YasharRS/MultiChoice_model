"""GPU-only deployment scope and source/evidence integrity, without accounts."""
import ast
import hashlib
import io
import json
import zipfile
from pathlib import Path

import nbformat
import pytest

from tools import build_wang_jobs as builder
from tools.kaggle_parallel_vision import prepare_job


def test_two_private_gpu_jobs_no_datasets_or_vision(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "source_bundle", lambda path, **kwargs: (b"frozen-decision-bundle", {"files": {}}))
    path = builder.build(tmp_path / "evidence", "20261029t000000z", tmp_path / "prepared")
    result = json.loads(path.read_text())
    assert len(result["jobs"]) == 2
    assert {(j["account"], j["profile"], j["n_choices"]) for j in result["jobs"]} == {
        ("yasharrs", "yasharrs", 3), ("yasharrshahir", "personal", 4)}
    for job in result["jobs"]:
        metadata, _, _ = prepare_job(job)
        assert metadata["is_private"] and metadata["enable_gpu"] and not metadata["enable_tpu"]
        assert metadata["machine_shape"] == "NvidiaTeslaP100"
        assert metadata["dataset_sources"] == metadata["kernel_sources"] == []
        assert job["batch_size"] == 20 and job["wall_seconds"] == 3600
        assert job["conditions_expected"] == 2+2*job["n_choices"]
        assert not job["execution"]["vision_connected"] and not job["execution"]["human_fitting"]
        assert job["expected_input_versions"] == {}
        notebook = nbformat.read(Path(job["directory"]) / "wang_pilot.ipynb", as_version=4)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                ast.parse(cell.source)
        assert "reference_dir" in notebook.cells[-1].source
        assert 'folder = WORKING / "gpu_telemetry"' in notebook.cells[-1].source
        assert "DEADLINE-295" in notebook.cells[-1].source
    with pytest.raises(FileExistsError):
        builder.build(tmp_path / "evidence", "20261029t000000z", tmp_path / "prepared")


def fake_reference(tmp_path, monkeypatch):
    source = tmp_path / "source"
    names = ["__init__.py", "config.py", "model.py", "readout.py", "runner.py", "validation.py", "source_oracle.py"]
    for name in names:
        p = source / "decision" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# Test fixture only; not a scientific model.\n")
    original = builder.ROOT / "decision/reference/wang-2002.py"
    target = source / "decision/reference/wang-2002.py"
    target.parent.mkdir()
    target.write_bytes(original.read_bytes())
    monkeypatch.setattr(builder, "ROOT", source)
    evidence = tmp_path / "evidence"
    replay = evidence / "replay_reference"
    replay.mkdir(parents=True)
    hashes = {name: builder.digest((source / "decision" / name).read_bytes()) for name in names}
    hashes["reference/wang-2002.py"] = builder.REFERENCE_SHA256
    report = dict(status="passed", passed=True, source_hashes=hashes,
        cases={str(k): {"passed": True} for k in (2, 3, 4)})
    report["cases"]["2"]["supplied_script_vs_dense"] = {"passed": True}
    (evidence / "report.json").write_text(json.dumps(report))
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("test.txt", "metadata fixture")
    (replay / "fixture.npz").write_bytes(data.getvalue())
    ref = dict(local_validation_passed=True, source_hashes=hashes,
        local_report_sha256=builder.digest((evidence / "report.json").read_bytes()),
        cases={str(k): {"files": {"fixture": {"path": "fixture.npz", "sha256":builder.digest(data.getvalue())}}} for k in (2, 3, 4)})
    (replay / "reference_manifest.json").write_text(json.dumps(ref))
    return source, evidence


def test_bundle_checks_all_replay_and_source_bytes(tmp_path, monkeypatch):
    source, evidence = fake_reference(tmp_path, monkeypatch)
    raw, manifest = builder.source_bundle(evidence)
    assert not manifest["contains_human_data"] and not manifest["contains_vision_weights"]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name, expected in manifest["files"].items():
            assert hashlib.sha256(z.read(name)).hexdigest() == expected
    (source / "decision/model.py").write_text("# Changed after numerical validation\n")
    with pytest.raises(ValueError, match="different source"):
        builder.source_bundle(evidence)


def test_failed_source_oracle_or_damaged_replay_never_bundled(tmp_path, monkeypatch):
    _, evidence = fake_reference(tmp_path, monkeypatch)
    report = json.loads((evidence / "report.json").read_text())
    report["cases"]["2"]["supplied_script_vs_dense"]["passed"] = False
    (evidence / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="literal-source"):
        builder.source_bundle(evidence)


@pytest.mark.parametrize("k", [3, 4])
def test_scoped_transport_preserves_shared_code_and_exact_required_fixtures(tmp_path, monkeypatch, k):
    _, evidence = fake_reference(tmp_path, monkeypatch)
    manifest_path = evidence / "replay_reference/reference_manifest.json"
    reference = json.loads(manifest_path.read_text())
    fixture = reference["cases"]["2"]["files"]["fixture"]
    for case in reference["cases"].values():
        case["files"] = {name: dict(fixture) for name in
                         ("replay.npz", "reference.npz", "other_replay.npz", "batch2_reference.npz")}
    manifest_path.write_text(json.dumps(reference))
    raw, manifest = builder.source_bundle(evidence, n_choices=k)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        scoped = json.loads(archive.read("validation_evidence/replay_reference/reference_manifest.json"))
        assert set(scoped["cases"]) == {"2", str(k)}
        assert set(scoped["cases"]["2"]["files"]) == {"replay.npz", "reference.npz"}
        assert len(scoped["cases"][str(k)]["files"]) == 4
        assert archive.read("validation_evidence/report.json") == (evidence / "report.json").read_bytes()
        for name, expected in manifest["files"].items():
            assert builder.digest(archive.read(name)) == expected
