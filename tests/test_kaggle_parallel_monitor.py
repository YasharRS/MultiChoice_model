"""Latest-batch discovery, actual seven-account reads, and live sample provenance."""
from datetime import datetime, timedelta, timezone
import json
from threading import Barrier

import pytest

from tools import kaggle_parallel_monitor as monitor
from tools import kaggle_research_portal as portal
from tools import watch_research
from tools.kaggle_parallel_vision import write_json


@pytest.fixture(autouse=True)
def isolated_official_sources(monkeypatch):
    class OfflineSources:
        def snapshot(self, *args):return dict(inventory={}, status={}, quota={}, version={}, pending=0)
        def close(self):pass
    monkeypatch.setattr(monitor, "OfficialSources", OfflineSources)


def batch(root, run, accounts, when, status="RUNNING"):
    jp = root / "dist/kaggle_parallel_vision" / run / "jobs_manifest.json"
    sp = root.parent / "work/kaggle_parallel_vision" / run / "deployment.json"
    jobs = [dict(job="job-" + a, account=a, profile=a, kernel_slug=a + "/" + run, family="fixture") for a in accounts]
    write_json(jp, dict(schema="parallel_vision_jobs_v1", run_id=run, jobs=jobs))
    write_json(sp, dict(run_id=run, jobs={j["job"]: dict(account=j["account"], ref=j["kernel_slug"],
        version_number=1, status=status, submitted_at=when) for j in jobs}))
    return jp, sp


def test_latest_batch_keeps_older_active_work_but_drops_verified_terminal_jobs(tmp_path):
    root = tmp_path / "repo"
    batch(root, "older", ["first"], "2026-11-11T10:00:00+00:00")
    batch(root, "newer", ["second"], "2026-11-11T11:00:00+00:00", "COMPLETE")
    latest, rows = monitor.entries(root)
    assert latest["run_id"] == "newer"
    assert {e["job"]["account"] for e in rows} == {"first", "second"}
    _, rows = monitor.entries(root, {("first/older", 1)})
    assert [e["job"]["account"] for e in rows] == ["second"]


@pytest.mark.parametrize("status,age,foreign,live", [
    ("RUNNING", 0, False, True), ("COMPLETE", 0, False, False),
    ("RUNNING", 100, False, False), ("RUNNING", 0, True, False),
])
def test_seven_accounts_are_read_together_and_only_current_matching_gpu_is_live(tmp_path, monkeypatch, status, age, foreign, live):
    root = tmp_path / "repo"
    accounts = [f"account{i}" for i in range(7)]
    batch(root, "current", accounts, "2026-11-11T12:00:00+00:00")
    monkeypatch.setattr(monitor, "registered_profiles", lambda: {a: dict(name=a, role="compute") for a in accounts})
    monkeypatch.setattr(monitor, "quota_snapshot", lambda *a, **kw: {})
    barrier = Barrier(7, timeout=5)
    sample_time = (datetime.now(timezone.utc) - timedelta(seconds=age)).isoformat()

    def poll(job, saved, lines):
        barrier.wait()
        return dict(job=job["job"], account=job["account"], job_spec=job, version=1,
                    status=status, url="https://www.kaggle.com/code/" + job["kernel_slug"], all_lines=[])

    def enrich(row, entry, stamp):
        row.update(stage_line="Measured worker batch", progress=dict(batches_done=3, batches_total=10),
                   gpu=dict(ref="other/run" if foreign else entry["job"]["kernel_slug"], version_number=1,
                            measured_at=sample_time, source="notebook_nvidia_smi",
                            gpus=[dict(index=0, name="Tesla T4", utilization_percent=75)]))

    monkeypatch.setattr(monitor, "poll_one", poll)
    monkeypatch.setattr(watch_research, "enrich", enrich)
    result = monitor.ParallelReader(root, tmp_path / "cache.json")()
    jobs = [j for a in result["accounts"] for j in a["jobs"]]
    assert result["batch"]["run_id"] == "current" and len(jobs) == 7
    assert all(j["gpu"]["fresh"] is live for j in jobs)
    if foreign:assert all(not j["gpu"]["devices"] for j in jobs)


def test_uncertain_submission_is_never_reported_as_not_submitted_or_resubmitted(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    jp, sp = batch(root, "current", ["first", "second"], "2026-11-11T12:00:00+00:00")
    state = json.loads(sp.read_text())
    state["jobs"]["job-second"].update(version_number=None, last_error=dict(action="submit", message="timeout"))
    write_json(sp, state)
    monkeypatch.setattr(monitor, "registered_profiles", lambda: {a: dict(name=a, role="compute") for a in ("first", "second")})
    monkeypatch.setattr(monitor, "quota_snapshot", lambda *a, **kw: {})
    calls = []
    def poll(job, saved, lines):
        calls.append(job["account"])
        return dict(job=job["job"], account=job["account"], job_spec=job, version=1, status="COMPLETE")
    monkeypatch.setattr(monitor, "poll_one", poll)
    result = monitor.ParallelReader(root, tmp_path / "cache.json")()
    assert calls == ["first"]
    assert result["accounts"][1]["jobs"][0]["status"] == "SUBMISSION_UNCONFIRMED"


def test_new_batch_with_no_confirmed_versions_still_surfaces_submission_uncertainty(tmp_path):
    root=tmp_path/"repo"
    batch(root,"older",["first"],"2026-11-11T12:00:00+00:00","COMPLETE")
    jp,sp=batch(root,"uncertain",["second"],"2026-11-11T13:00:00+00:00")
    state=json.loads(sp.read_text())
    state["jobs"]["job-second"].update(version_number=None,last_error=dict(action="submit",at="2026-11-11T13:00:01+00:00"))
    write_json(sp,state)
    latest,rows=monitor.entries(root)
    assert latest["run_id"]=="uncertain" and len(rows)==1


@pytest.mark.parametrize("family,stage",[("kaggle_reference_control",None),("kaggle_fast_vision","extract"),("kaggle_fast_vision","evaluate")])
def test_older_active_reference_and_fast_jobs_remain_visible(tmp_path,family,stage):
    root=tmp_path/"repo"
    jp,sp=batch(root,"older",["first"],"2026-11-11T12:00:00+00:00")
    target_jobs=root/"dist"/family/"older"
    target_state=root.parent/"work"/family/"older"
    if stage:target_jobs/=stage;target_state/=stage
    manifest=json.loads(jp.read_text());state=json.loads(sp.read_text())
    if stage:manifest["stage"]=stage;state["stage"]=stage
    write_json(target_jobs/"jobs_manifest.json",manifest);write_json(target_state/"deployment.json",state)
    jp.unlink();sp.unlink()
    batch(root,"newer",["second"],"2026-11-11T13:00:00+00:00","COMPLETE")
    latest,rows=monitor.entries(root)
    assert latest["run_id"]=="newer" and {e["job"]["account"] for e in rows}=={"first","second"}


def test_adopted_portal_policy_selects_parallel_reader_instead_of_old_goal_oracle(tmp_path):
    root = tmp_path / "repo"
    write_json(root / "research/GOAL38_EXECUTION_20261111.json", dict(primary_GPU_account_plan=dict(mode="isolated_registered_profiles")))
    reader = portal.SnapshotReader(root, "old-round", tmp_path / "cache.json")
    expected = dict(accounts=[], stage="current batch", batch=dict(run_id="newer"))
    reader.parallel = lambda: dict(expected)
    result = reader()
    assert result["stage"] == "current batch" and result["batch"]["run_id"] == "newer"


def test_active_cli_notebook_is_discovered_without_a_local_job_manifest(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    batch(root, "bound", ["first"], "2026-11-11T12:00:00+00:00", "COMPLETE")
    monkeypatch.setattr(monitor, "registered_profiles", lambda: dict(first=dict(name="first", role="compute")))
    monkeypatch.setattr(monitor, "quota_snapshot", lambda *a, **kw: {})
    def poll(job, saved, lines):
        return dict(job=job["job"], account=job["account"], job_spec=job, version=saved["version_number"],
                    status="RUNNING" if job["kernel_slug"]=="first/external" else "COMPLETE",
                    checked_at=datetime.now(timezone.utc).isoformat())
    monkeypatch.setattr(monitor, "poll_one", poll)
    reader = monitor.ParallelReader(root, tmp_path / "cache.json")
    reader.official.snapshot = lambda *args: dict(
        version={"first/external": dict(status="available", version_number=3)},
        status={"first/external": dict(status="available", latest_status="RUNNING", checked_at="2026-11-11T12:00:00+00:00")})
    result = reader()
    external = next(j for a in result["accounts"] for j in a["jobs"] if j["ref"]=="first/external")
    assert external["version"] == 3 and external["status"] == "RUNNING"
    assert external["cli"]["scope"] == "latest"


def test_new_cli_version_is_discovered_after_exact_completion_without_deployment_updates(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    _, state_path = batch(root, "bound", ["first"], "2026-11-11T12:00:00+00:00", "RUNNING")
    deployment = state_path.read_bytes()
    ref = "first/bound"
    monkeypatch.setattr(monitor, "registered_profiles", lambda: dict(first=dict(name="first", role="compute")))
    monkeypatch.setattr(monitor, "quota_snapshot", lambda *a, **kw: {})
    versions_polled, discovery_allowed = [], []

    def poll(job, saved, lines):
        versions_polled.append(saved["version_number"])
        return dict(job=job["job"], account=job["account"], job_spec=job, version=saved["version_number"],
                    status="COMPLETE" if saved["version_number"] == 1 else "RUNNING",
                    checked_at=datetime.now(timezone.utc).isoformat(), all_lines=[])

    def official(assignments, jobs):
        discovery_allowed.append(jobs[0]["allow_new_version"])
        # During resolution the old metadata may still be cached. It must not
        # resurrect v1; only independently resolved v2 can create a new row.
        resolved_version = 2 if len(discovery_allowed) >= 3 else 1
        return dict(version={ref: dict(status="available", version_number=resolved_version)},
                    status={ref: dict(status="available", latest_status="RUNNING")})

    monkeypatch.setattr(monitor, "poll_one", poll)
    reader = monitor.ParallelReader(root, tmp_path / "cache.json")
    reader.official.snapshot = official
    reader()
    assert (ref, 1) in reader.terminal and not reader.remote
    waiting = reader()
    assert not reader.remote
    assert [j["version"] for a in waiting["accounts"] for j in a["jobs"]] == [1]
    result = reader()
    jobs = [j for a in result["accounts"] for j in a["jobs"]]
    assert discovery_allowed == [False, True, True]
    assert {(j["ref"], j["version"], j["status"]) for j in jobs} == {
        (ref, 1, "COMPLETE"), (ref, 2, "RUNNING")}
    assert versions_polled == [1, 1, 1, 2]
    assert state_path.read_bytes() == deployment


@pytest.mark.parametrize("change", ["none", "wrong_version", "wrong_ref", "wrong_schema", "stale", "still_running"])
def test_preservation_progress_is_bound_to_exact_inventory_and_terminal_state(tmp_path, change):
    entry = dict(job=dict(job="test", kernel_slug="owner/test"), state_path=tmp_path / "deployment.json")
    row = dict(version=2, status="COMPLETE")
    inventory = dict(schema="vision_artifact_inventory_v1", ref="owner/test", version_number=2,
                     session_status="COMPLETE", backup_complete=True, downloaded_files=2,
                     available_files=2, downloaded_bytes=120, files=[dict(backup_status="verified"), dict(backup_status="downloaded")])
    if change == "wrong_version": inventory["version_number"] = 1
    if change == "wrong_ref": inventory["ref"] = "owner/other"
    if change == "wrong_schema": inventory["schema"] = "other"
    if change == "stale": inventory["listing_stale"] = True
    if change == "still_running": row["status"] = "RUNNING"
    write_json(tmp_path / "artifact_inventory/test.json", inventory)
    result = monitor.artifact_progress(entry, row)
    if change.startswith("wrong_"):
        assert result == {}
    else:
        assert result["verified_files"] == 1 and result["downloaded_files"] == 2
        assert result["backup_complete"] is (change == "none")
