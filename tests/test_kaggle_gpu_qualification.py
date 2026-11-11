"""Persisted hardware gates bind source, account, version and artifact hashes."""
import json
from unittest.mock import Mock

import pytest

from tools import kaggle_parallel_vision as launcher
from tools import kaggle_gpu_qualification as qualification


@pytest.fixture
def probe(tmp_path):
    folder = tmp_path / "notebook"
    folder.mkdir()
    source = dict(cells=[dict(cell_type="code", source="print('fixture')", outputs=[])],
                  metadata=dict(kernelspec=dict(name="python3")))
    launcher.write_json(folder / "probe.ipynb", source)
    job = dict(job="probe", account="owner", profile="personal", kernel_slug="owner/probe",
               directory=str(folder), stage="gpu_account_qualification",
               notebook_sha256=launcher.digest((folder / "probe.ipynb").read_bytes()))
    launcher.write_json(folder / "kernel-metadata.json", dict(id="owner/probe", title="Probe", code_file="probe.ipynb", is_private=True))
    _, _, fingerprint = launcher.prepare_job(job)
    manifest = dict(schema="parallel_vision_jobs_v1", run_id="probe", stage="gpu_account_qualification", jobs=[job])
    saved = dict(account="owner", profile="personal", ref="owner/probe", version_number=1,
                 source_fingerprint=fingerprint, status="COMPLETE", submitted_at="2026-11-11T15:00:00+00:00")
    report = dict(account="owner", ref="owner/probe", version=1, status="passed",
                  devices=[dict(device=0, float64_passed=True)])
    sample = dict(schema="wang_gpu_telemetry_v1", source="notebook_nvidia_smi", ref="owner/probe",
                  version_number=1, measured_at="2026-11-11T15:01:00+00:00",
                  gpus=[dict(index=0, name="Tesla T4", utilization_percent=100)])
    output = tmp_path / "outputs/probe"
    output.mkdir(parents=True)
    files = []
    for name, value in (("gpu_access_report.json", report), ("gpu_samples.jsonl", sample)):
        launcher.write_json(output / name, value) if name.endswith(".json") else (output / name).write_text(json.dumps(value) + "\n")
        path = output / name
        files.append(dict(name=name, path=str(path), sha256=launcher.digest(path.read_bytes())))
    rows = [dict(account="owner", ref="owner/probe", version=1, status="COMPLETE", files=files)]
    paths = [tmp_path / name for name in ("jobs.json", "deployment.json", "results.json")]
    for p, value in zip(paths, (manifest, dict(run_id="probe", jobs=dict(probe=saved)), dict(all_collected=True, accounts=rows))):
        launcher.write_json(p, value)
    return dict(paths=paths, job=job, saved=saved, report=report, output=output, registry=tmp_path / "registry.json")


def test_record_preserves_verified_evidence_and_marks_passed(probe):
    registry = qualification.record(*probe["paths"], probe["registry"])
    entry = registry["accounts"]["owner"]
    assert entry["status"] == "passed" and entry["devices"] == 1
    assert entry["profile"] == "personal" and entry["telemetry_sha256"]
    job = dict(probe["job"], stage="science")
    assert qualification.check_gpu_qualification(job, {}, probe["registry"]) == "previously_passed"


def test_standard_download_state_can_be_recorded_without_external_collection(probe):
    jp, sp, rp = probe["paths"]
    state, results = json.loads(sp.read_text()), json.loads(rp.read_text())
    state["jobs"]["probe"].update(download_status="downloaded", downloads=results["accounts"][0]["files"])
    launcher.write_json(sp, state)
    value = qualification.record(jp, sp, registry_path=probe["registry"])
    assert value["accounts"]["owner"]["status"] == "passed"


def test_new_successful_probe_reenables_a_previously_failed_account(probe):
    launcher.write_json(probe["registry"], dict(schema=qualification.SCHEMA, accounts=dict(owner=dict(
        profile="personal", status="failed", submitted_at="2026-11-11T14:00:00+00:00"))))
    qualification.record(*probe["paths"], probe["registry"])
    assert qualification.check_gpu_qualification(dict(probe["job"], stage="science"), {}, probe["registry"]) == "previously_passed"


def test_tampered_artifact_does_not_update_registry(probe):
    (probe["output"] / "gpu_access_report.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        qualification.record(*probe["paths"], probe["registry"])
    assert not probe["registry"].exists()


def test_failed_remote_probe_is_recorded_without_inventing_devices(probe):
    jp, sp, rp = probe["paths"]
    state, results = json.loads(sp.read_text()), json.loads(rp.read_text())
    state["jobs"]["probe"]["status"] = results["accounts"][0]["status"] = "ERROR"
    report = dict(account="owner", ref="owner/probe", version=1, status="failed",
                  error="NVIDIA driver unavailable", cpu_fallback=False)
    path = probe["output"] / "gpu_access_report.json"
    launcher.write_json(path, report)
    results["accounts"][0]["files"] = [dict(name=path.name, path=str(path), sha256=launcher.digest(path.read_bytes()))]
    launcher.write_json(sp, state)
    launcher.write_json(rp, results)
    value = qualification.record(jp, sp, rp, probe["registry"])
    assert value["accounts"]["owner"]["status"] == "failed"
    assert value["accounts"]["owner"]["devices"] == 0


@pytest.mark.parametrize("kind", ["partial", "wrong_version", "wrong_source", "wrong_ref", "missing_telemetry"])
def test_incomplete_or_mismatched_evidence_is_rejected(probe, kind):
    jp, sp, rp = probe["paths"]
    state, results = json.loads(sp.read_text()), json.loads(rp.read_text())
    if kind == "partial":results["all_collected"] = False
    if kind == "wrong_version":state["jobs"]["probe"]["version_number"] = 2
    if kind == "wrong_source":state["jobs"]["probe"]["source_fingerprint"] = "wrong"
    if kind == "wrong_ref":results["accounts"][0]["ref"] = "other/probe"
    if kind == "missing_telemetry":results["accounts"][0]["files"] = results["accounts"][0]["files"][:1]
    launcher.write_json(sp, state)
    launcher.write_json(rp, results)
    with pytest.raises(ValueError):
        qualification.record(jp, sp, rp, probe["registry"])
    assert not probe["registry"].exists()


def test_failed_probe_blocks_preflight_and_submit_before_auth_but_allows_requalification(probe, monkeypatch):
    launcher.write_json(probe["registry"], dict(schema=qualification.SCHEMA, accounts=dict(owner=dict(profile="personal", status="failed"))))
    monkeypatch.setattr(qualification, "REGISTRY", probe["registry"])
    auth = Mock(side_effect=AssertionError("must not authenticate"))
    monkeypatch.setattr(launcher, "account_client", auth)
    job = dict(probe["job"], stage="science")
    for operation in (launcher.preflight_one, launcher.submit_one):
        with pytest.raises(RuntimeError, match="failed its last real CUDA"):
            operation(job, {}, probe["paths"][1])
    auth.assert_not_called()
    assert qualification.check_gpu_qualification(probe["job"], {}) == "qualification_probe"
    assert qualification.check_gpu_qualification(job, dict(enable_gpu=False)) == "not_requested"
    with pytest.raises(RuntimeError, match="failed its last real CUDA"):
        qualification.check_gpu_qualification(dict(job, account="OWNER", profile="another-alias"), {})


def test_older_pass_does_not_erase_a_newer_failure(probe):
    launcher.write_json(probe["registry"], dict(schema=qualification.SCHEMA, accounts=dict(owner=dict(
        profile="personal", status="failed", submitted_at="2026-11-11T16:00:00+00:00"))))
    value = qualification.record(*probe["paths"], probe["registry"])
    assert value["accounts"]["owner"]["status"] == "failed"


def test_missing_evidence_stays_unverified(probe):
    assert qualification.check_gpu_qualification(dict(probe["job"], stage="science"), {}, probe["registry"]) == "unverified"
