"""Probe views distinguish queue, device evidence, and isolated read errors."""
import json
from unittest.mock import Mock

import pytest

from tools import watch_kaggle_account_probes as viewer
from tools import watch_kaggle_vision as watcher
from tools.kaggle_parallel_vision import write_json


@pytest.fixture
def batch(tmp_path):
    jobs = [dict(job=f"probe-{i}", account=f"account{i}", profile=f"account{i}",
                 kernel_slug=f"account{i}/probe") for i in range(7)]
    state = dict(run_id="probe", jobs={j["job"]: dict(ref=j["kernel_slug"], version_number=1) for j in jobs})
    jp, sp = tmp_path / "jobs.json", tmp_path / "deployment.json"
    write_json(jp, dict(schema="parallel_vision_jobs_v1", stage="gpu_account_qualification", run_id="probe", jobs=jobs))
    write_json(sp, state)
    return jp, sp


def test_seven_rows_survive_one_account_read_failure_and_ignore_foreign_reports(batch, monkeypatch):
    def poll(job, saved, lines):
        i = int(job["account"][-1])
        if i == 0:
            raise TimeoutError("temporary status read failure")
        report = dict(ref=job["kernel_slug"], version=1, status="passed")
        if i == 2:report["ref"] = "other/probe"
        if i == 3:report = []
        return dict(status="QUEUED" if i == 1 else "COMPLETE", url="https://www.kaggle.com/code/" + job["kernel_slug"],
                    all_lines=["GPU_ACCOUNT_PROBE_FINISHED " + json.dumps(report)])
    monkeypatch.setattr(viewer, "poll_one", poll)
    rows = viewer.snapshot(*batch)["rows"]
    assert len(rows) == 7
    assert rows[0]["status"] == "READ_ERROR"
    assert rows[1]["stage"] == "Waiting in Kaggle queue"
    assert rows[2]["report"] is rows[3]["report"] is None
    assert all(r["stage"] == "CUDA + float64 PASSED" for r in rows[4:])


def test_view_rejects_changed_notebook_before_reading_any_account(batch, monkeypatch):
    jp, sp = batch
    state = json.loads(sp.read_text())
    state["jobs"]["probe-0"]["ref"] = "account0/changed"
    write_json(sp, state)
    poll = Mock()
    monkeypatch.setattr(viewer, "poll_one", poll)
    with pytest.raises(ValueError, match="assignment differs"):
        viewer.snapshot(jp, sp)
    poll.assert_not_called()


def test_finished_cuda_report_is_not_truncated_like_plain_log_chatter():
    report = dict(ref="account/probe", version=1, status="passed", scope="x" * 500)
    lines = watcher.parse_persisted_log(json.dumps([dict(data="GPU_ACCOUNT_PROBE_FINISHED " + json.dumps(report))]))
    assert json.loads(lines[0].split(" ", 1)[1]) == report


def test_familiar_watcher_routes_the_explicit_probe_batch_to_probe_view(batch, monkeypatch):
    probe_view = Mock(return_value=0)
    monkeypatch.setattr(viewer, "main", probe_view)
    jp, sp = batch
    assert watcher.main(["--jobs", str(jp), "--state", str(sp), "--once", "--plain", "--interval", "10"]) == 0
    forwarded = probe_view.call_args.args[0]
    assert forwarded[:4] == ["--jobs", str(jp), "--state", str(sp)]
    assert "--once" in forwarded and "--plain" in forwarded
