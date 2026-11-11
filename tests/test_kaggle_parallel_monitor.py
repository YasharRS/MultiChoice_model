"""Latest-batch discovery, actual seven-account reads, and live sample provenance."""
from datetime import datetime, timedelta, timezone
import json
from threading import Barrier

import pytest

from tools import kaggle_parallel_monitor as monitor
from tools import kaggle_research_portal as portal
from tools import watch_research
from tools.kaggle_parallel_vision import write_json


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


def test_adopted_portal_policy_selects_parallel_reader_instead_of_old_goal_oracle(tmp_path):
    root = tmp_path / "repo"
    write_json(root / "research/GOAL38_EXECUTION_20261111.json", dict(primary_GPU_account_plan=dict(mode="isolated_registered_profiles")))
    reader = portal.SnapshotReader(root, "old-round", tmp_path / "cache.json")
    expected = dict(accounts=[], stage="current batch", batch=dict(run_id="newer"))
    reader.parallel = lambda: dict(expected)
    result = reader()
    assert result["stage"] == "current batch" and result["batch"]["run_id"] == "newer"
