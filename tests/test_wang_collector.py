"""Independent artifact/semantic checks without Kaggle, Brian or a GPU."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from decision.config import WangConfig
from decision.readout import causal_rates, pilot_conditions, summarize_readout, threshold_readout
from tools import collect_kaggle_wang_results as collector


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class CaseInventory:
    def __init__(self, root):
        self.root = root

    def get(self, name):
        path = self.root / name
        if not path.exists():
            raise collector.MissingArtifact(name)
        return path

    def bound(self, name, evidence):
        path = self.get(name)
        assert collector.sha256(path) == evidence["sha256"]
        assert path.stat().st_size == evidence["bytes"]
        return path


def make_case(root):
    config = replace(WangConfig(3), duration_ms=100)
    case = pilot_conditions(3)[0]
    directory = root / "wang_outputs/cases/background_only"
    directory.mkdir(parents=True)
    counts = np.zeros((20, 3, 1000), dtype=np.int32)
    counts[:8, 0, 500:900] = 1
    counts[8:14, 1, 500:900] = 1
    counts[14:16, :2, 500:900] = 1
    times = np.arange(1000) * .1
    rates = causal_rates(counts)
    view = threshold_readout(rates, times)
    summary = summarize_readout(view, 3)
    summary.update(condition=case, config=config.to_dict(), threshold_hz=25.,
        metadata={**config.to_dict(), "backend": "cuda_standalone", "implementation": "population_exact"},
        replica_count_traces_all_identical=False,
        sensitivity={str(bound): summarize_readout(threshold_readout(rates, times, threshold_hz=bound), 3)
                     for bound in (15, 20, 25, 30)})
    np.savez_compressed(directory / "activity.npz", pool_counts=counts, time_ms=times, causal_rates_hz=rates)
    np.savez_compressed(directory / "readout.npz", **view)
    (directory / "population_activity.png").write_bytes(b"test plot")
    summary["artifacts"] = {p.name: dict(bytes=p.stat().st_size, sha256=collector.sha256(p)) for p in directory.iterdir()}
    return CaseInventory(root), config, case, summary


def test_recomputes_all_twenty_disjoint_outcomes_and_causal_statistics(tmp_path):
    inventory, config, case, summary = make_case(tmp_path)
    result = collector._case(inventory, config, case, summary)
    assert result["verified"] is True
    assert result["summary"]["choice_counts"] == [8, 6, 0]
    assert result["summary"]["ties"] == 2
    assert result["summary"]["timeouts"] == 4
    assert result["confidence_rate_gap_hz_quantiles"] is not None


@pytest.mark.parametrize("change", ["readout", "rates", "summary", "sensitivity", "nineteen"])
def test_semantic_tampering_rejected_even_if_outer_artifact_hash_is_updated(tmp_path, change):
    inventory, config, case, summary = make_case(tmp_path)
    directory = tmp_path / "wang_outputs/cases/background_only"
    if change in ("readout", "rates", "nineteen"):
        filename = "readout.npz" if change == "readout" else "activity.npz"
        path = directory / filename
        with np.load(path, allow_pickle=False) as data:
            values = {key: data[key].copy() for key in data.files}
        if change == "readout":
            values["neural_latency_ms"][0] += .1
        elif change == "rates":
            values["causal_rates_hz"][0, 0, 600] += .1
        else:
            values["pool_counts"] = values["pool_counts"][:19]
        np.savez_compressed(path, **values)
        summary["artifacts"][filename] = dict(bytes=path.stat().st_size, sha256=collector.sha256(path))
    elif change == "summary":
        summary["choice_counts"][0] -= 1
    else:
        summary["sensitivity"]["15"]["timeouts"] += 1
    with pytest.raises(ValueError):
        collector._case(inventory, config, case, summary)


def inventory_fixture(root):
    job = dict(job="wang-3choice-gpu", account="yasharrs", kernel_slug="yasharrs/fixture")
    deployment = dict(version_number=1)
    identity = hashlib.sha256(job["kernel_slug"].encode()).hexdigest()[:12]
    directory = root / "artifact_backups" / job["job"] / identity / "v1"
    directory.mkdir(parents=True)
    path = directory / "report-short.json"
    path.write_bytes(b"{}")
    value = dict(schema="vision_artifact_inventory_v1", job=job["job"], account=job["account"],
        ref=job["kernel_slug"], version_number=1, local_directory=str(directory),
        files=[dict(name="wang_outputs/report.json", backup_status="downloaded", local_path=str(path),
                    downloaded_bytes=2, sha256=collector.sha256(path))])
    invpath = root / "artifact_inventory" / (job["job"] + ".json")
    write_json(invpath, value)
    return job, deployment, invpath, value, path


def test_inventory_requires_sha_and_exact_account_version_and_confined_paths(tmp_path):
    job, deployment, invpath, value, path = inventory_fixture(tmp_path)
    assert len(collector.Inventory(invpath, job, deployment, tmp_path).verified) == 1
    path.write_bytes(b"[]")
    with pytest.raises(ValueError, match="SHA256"):
        collector.Inventory(invpath, job, deployment, tmp_path)
    path.write_bytes(b"{}")
    value["version_number"] = 2
    write_json(invpath, value)
    with pytest.raises(ValueError, match="identity"):
        collector.Inventory(invpath, job, deployment, tmp_path)
    value["version_number"] = 1
    value["files"][0]["local_path"] = str(tmp_path / "elsewhere.json")
    write_json(invpath, value)
    with pytest.raises(ValueError, match="escaped"):
        collector.Inventory(invpath, job, deployment, tmp_path)


def job_fixture(monkeypatch, tmp_path, *, complete=False):
    config = WangConfig(3)
    cases = pilot_conditions(3)
    status = "complete" if complete else "failed"
    summaries = [dict(condition=case, marker=True) for case in (cases if complete else cases[:1])]
    report = dict(schema="wang_gpu_pilot_v1", config=config.to_dict(), backend="cuda_standalone", cpu_fallback=False,
        vision_connected=False, human_fitting=False, snn_training=False,
        provenance=dict(run_id="run", ref="yasharrs/fixture", version=1, bundle_sha256="bundle", source_reference_sha256="source"),
        gpu_validation={"passed": True}, status=status, conditions=summaries, condition_total=8)
    pilot = dict(backend="cuda_standalone", condition_total=8, status=status, conditions=deepcopy(summaries), error="fixture error" if not complete else None)
    data = {"wang_outputs/report.json": report, "wang_outputs/pilot_result.json": pilot}

    class FakeInventory:
        def __init__(self, *args):
            self.path = tmp_path / "inventory.json"
            write_json(self.path, {})
            self.verified, self.unavailable = {}, []
            self.value = dict(backup_complete=True, session_status="COMPLETE" if complete else "ERROR")
        def json(self, name):
            return data[name]

    monkeypatch.setattr(collector, "Inventory", FakeInventory)
    monkeypatch.setattr(collector, "_source_and_identity", lambda *args: (dict(status=status), "prefix/"))
    monkeypatch.setattr(collector, "_gpu_gate", lambda *args: ({"passed": True}, {"2": {"passed": True}}))
    monkeypatch.setattr(collector, "_case", lambda inventory, cfg, case, summary: dict(condition=case, verified=True))
    job = dict(job="wang-3choice-gpu", account="yasharrs", kernel_slug="yasharrs/fixture", n_choices=3, seed=1729,
               expected_version_number=1, conditions_expected=8, bundle_sha256="bundle", original_reference_sha256="source")
    deployment = dict(ref=job["kernel_slug"], account="yasharrs", version_number=1)
    return job, dict(run_id="run"), deployment, data


def test_failed_execution_with_valid_saved_case_is_partial_not_complete(monkeypatch, tmp_path):
    job, manifest, deployment, data = job_fixture(monkeypatch, tmp_path)
    result = collector.collect_job(job, manifest, deployment, tmp_path)
    assert result["verification_status"] == "verified"
    assert result["scientific_status"] == "partial"
    assert result["conditions_verified"] == 1 and len(result["missing_conditions"]) == 7
    assert result["execution_status"] == "failed"


def test_complete_requires_every_prescribed_condition_in_both_reports(monkeypatch, tmp_path):
    job, manifest, deployment, data = job_fixture(monkeypatch, tmp_path, complete=True)
    assert collector.collect_job(job, manifest, deployment, tmp_path)["scientific_status"] == "complete"
    data["wang_outputs/report.json"]["conditions"].pop()
    result = collector.collect_job(job, manifest, deployment, tmp_path)
    assert result["scientific_status"] == "invalid"
    assert "Complete execution claim" in result["errors"][0]


def test_wrong_exact_version_is_rejected_before_inventory_access(monkeypatch, tmp_path):
    job, manifest, deployment, _ = job_fixture(monkeypatch, tmp_path)
    deployment["version_number"] = 2
    result = collector.collect_job(job, manifest, deployment, tmp_path)
    assert result["verification_status"] == "invalid" and not result["cases"]


def test_missing_inventory_is_unavailable_and_never_counts_as_complete(tmp_path):
    job = dict(job="wang-3choice-gpu", account="yasharrs", kernel_slug="yasharrs/fixture", n_choices=3)
    result = collector.collect_job(job, {"run_id": "run"}, dict(account="yasharrs", ref="yasharrs/fixture", version_number=1), tmp_path)
    assert result["verification_status"] == "unavailable" and result["scientific_status"] == "unavailable"
    assert result["warnings"]


def test_cli_artifacts_preserve_partial_status_and_refuse_overwriting(monkeypatch, tmp_path):
    manifest = dict(stage="wang_gpu_pilot", run_id="run", shared_code_sha256="shared",
                    jobs=[dict(job="three", account="yasharrs", n_choices=3),
                          dict(job="four", account="yasharrshahir", n_choices=4)])
    state = dict(run_id="run", jobs={})
    jobs_path, state_path = tmp_path / "jobs.json", tmp_path / "deployment.json"
    write_json(jobs_path, manifest)
    write_json(state_path, state)
    monkeypatch.setattr(collector, "collect_job", lambda job, *args: dict(**job, ref="owner/notebook", version=1,
        verification_status="unavailable", scientific_status="unavailable", cases=[], errors=[], warnings=[]))
    output = tmp_path / "comparison"
    result = collector.collect(jobs_path, state_path, output)
    assert result["status"] == "unavailable"
    assert {p.name for p in output.iterdir()} == {"comparison.json", "comparison.csv", "report.md"}
    assert "Scientific status: **unavailable**" in (output / "report.md").read_text()
    assert "not human reaction time" in result["interpretation_note"]
    with pytest.raises(ValueError, match="Never overwrite"):
        collector.collect(jobs_path, state_path, output)
