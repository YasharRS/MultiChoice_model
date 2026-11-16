"""Readable bounded log parsing, without contacting Kaggle."""
import json
import os
from datetime import datetime, timedelta, timezone

from tools.watch_kaggle_vision import (
    latest_submitted, parse_persisted_log, parse_sse_line, poll_one, read_log_response,
    SnapshotMemory, monitor_timezone,
    read_artifact_inventory, _summaries,
    account_roster, display,
)


def test_long_hosted_wang_score_survives_redacted_log_capture():
    from tools.watch_kaggle_vision import WANG_CIRCUIT_FIELDS, _safe_events, hosted_wang_cost

    cost = dict(task='3class', status='scored', parameters={key: 1.2345678912345 for key in WANG_CIRCUIT_FIELDS},
                repeat_ids=[0, 1, 2], J=1.173171810146284)
    line = json.dumps(cost)
    assert len(line) > 260
    data = dict(data=line, stream_name='stdout', time='2026-11-16T20:00:00Z')
    lines, ended = parse_sse_line('data: '+json.dumps(data))
    assert not ended and hosted_wang_cost(lines[0]) == cost
    assert hosted_wang_cost(_safe_events(data)[0]['data']) == cost
    assert hosted_wang_cost(_safe_events(cost)[0]['data']) == cost
    assert hosted_wang_cost(dict(cost, parameters={'api_key': 123456})) is None
    assert hosted_wang_cost(dict(cost, J=None)) is None
    assert hosted_wang_cost(dict(cost, status='native_control_ineligible', J=None)) is not None


def test_sse_stdout_stderr_ansi_and_sentinel():
    event = {"stream_name": "stderr", "data": "\x1b[32mExtracting\x1b[0m\r100/1122\n"}
    lines, ended = parse_sse_line(("data: " + json.dumps(event)).encode())
    assert lines == ["[stderr] Extracting", "[stderr] 100/1122"]
    assert not ended
    assert parse_sse_line(": heartbeat") == ([], False)
    assert parse_sse_line("data: END_OF_LOG") == ([], True)
    assert parse_sse_line("data: plain progress") == (["plain progress"], False)


def test_persisted_array_and_plaintext_are_readable_and_redacted():
    payload = [{"stream_name": "stdout", "data": "Vision started\n"},
               {"stream_name": "stderr", "data": "Bearer very-secret-value\n"}]
    lines = parse_persisted_log(json.dumps(payload))
    assert lines[0] == "Vision started"
    assert "very-secret-value" not in "\n".join(lines)
    assert parse_persisted_log("one\ntwo\n") == ["one", "two"]


def test_stream_tail_is_bounded_and_response_is_closed():
    class Response:
        headers = {"Content-Type": "text/event-stream"}
        closed = False

        def iter_lines(self, **kwargs):
            assert kwargs == {"chunk_size": 64, "decode_unicode": True}
            yield from ["data: first", "data: second", "data: third", "data: END_OF_LOG"]

        def close(self):
            self.closed = True

    response = Response()
    assert read_log_response(response, lines=2) == (["second", "third"], None)
    assert response.closed


def test_latest_run_skips_prepared_but_unsubmitted_batch(tmp_path):
    repo = tmp_path / "repo"
    for name, timestamp, submitted in (("old", 100, True), ("current", 200, True), ("not-submitted", 300, False)):
        jobs = repo / "dist/kaggle_parallel_vision" / name / "jobs_manifest.json"
        jobs.parent.mkdir(parents=True)
        jobs.write_text(json.dumps({"run_id": name}))
        os.utime(jobs, (timestamp, timestamp))
        state = tmp_path / "work/kaggle_parallel_vision" / name / "deployment.json"
        state.parent.mkdir(parents=True)
        state.write_text(json.dumps({"run_id": name, "jobs": {"job": {"version_number": 1}} if submitted else {}}))
    jobs, state = latest_submitted(repo)
    assert jobs.parent.name == state.parent.name == "current"


def test_unsubmitted_job_never_authenticates_or_contacts_remote():
    result = poll_one({"kernel_slug": "owner/assigned", "account": "owner", "job": "test"}, {})
    assert result["status"] == "NOT_SUBMITTED"
    assert result["url"] == "https://www.kaggle.com/code/owner/assigned"


def test_dashboard_retains_history_and_relative_time_separately_from_visible_tail():
    class Response:
        headers = {"Content-Type": "text/event-stream"}
        closed = False

        def iter_lines(self, **kwargs):
            for value in [
                {"time": 1.0, "data": "3class v31_reference train_clean: 100/1122"},
                {"time": 2.0, "data": "Fitting linear diagnostic probes: 3class/v31_reference/temporal_potentials"},
                {"time": 3.0, "stream_name": "stderr", "data": "Bearer private-value"},
            ]:
                yield "data: " + json.dumps(value)
            yield "data: END_OF_LOG"

        def close(self):
            self.closed = True

    details = {}
    response = Response()
    tail, error = read_log_response(response, lines=1, details=details)
    assert error is None and len(tail) == 1
    assert len(details["all_lines"]) == 3
    assert details["events"][0]["time"] == 1.0
    assert "private-value" not in json.dumps(details)
    assert response.closed


def test_replayed_old_prefix_does_not_erase_newer_log_or_reset_observed_clock():
    memory = SnapshotMemory()
    now = datetime(2026, 10, 28, 15, tzinfo=timezone.utc)
    first = {"url": "https://www.kaggle.com/code/a/b", "version": 1, "status": "RUNNING",
             "events": [{"time": 10.0, "data": "latest stage", "stream_name": "stdout"}]}
    one = memory.update("run", [first], now)[0]
    old = dict(first, events=[{"time": 2.0, "data": "old stage", "stream_name": "stdout"}])
    two = memory.update("run", [old], now + timedelta(seconds=30))[0]
    assert two["all_lines"][-1] == "latest stage"
    assert two["last_new_log_observed_at"] == one["last_new_log_observed_at"]


def test_temporary_read_error_preserves_last_known_state_and_history():
    memory = SnapshotMemory()
    now = datetime(2026, 10, 28, 15, tzinfo=timezone.utc)
    good = {"url": "https://www.kaggle.com/code/a/b", "version": 1,
            "status": "RUNNING", "all_lines": ["progress"]}
    memory.update("run", [good], now)
    failed = dict(good, status="READ_ERROR", all_lines=[], error={"message": "timeout"})
    result = memory.update("run", [failed], now + timedelta(seconds=30))[0]
    assert result["status"] == "READ_ERROR"
    assert result["previous_status"] == "RUNNING"
    assert result["all_lines"] == ["progress"]
    replacement = dict(good, url="https://www.kaggle.com/code/a/new", all_lines=[])
    assert memory.update("run", [replacement], now)[0]["all_lines"] == []


def test_dashboard_clock_uses_the_client_timezone():
    instant = datetime(2026, 10, 28, 15, tzinfo=timezone.utc)
    assert instant.astimezone(monitor_timezone("Asia/Tehran")).hour == 18
    assert instant.astimezone(monitor_timezone("Asia/Tehran")).minute == 30


def test_artifact_inventory_is_bound_to_exact_notebook_and_version(tmp_path):
    spec = {"job": "safe-job", "kernel_slug": "owner/current"}
    saved = {"version_number": 1}
    state_path = tmp_path / "deployment.json"
    path = tmp_path / "artifact_inventory/safe-job.json"
    path.parent.mkdir()
    report = {"schema": "vision_artifact_inventory_v1", "ref": "owner/current",
              "version_number": 1, "status": "backed_up", "downloaded_files": 2}
    path.write_text(json.dumps(report))
    assert read_artifact_inventory(spec, saved, state_path)["downloaded_files"] == 2
    assert read_artifact_inventory(spec, {"version_number": 2}, state_path)["status"] == "read_error"
    assert read_artifact_inventory(dict(spec, kernel_slug="owner/previous"), saved, state_path)["status"] == "read_error"
    assert read_artifact_inventory(dict(spec, job="../outside"), saved, state_path)["status"] == "unknown"


def test_summaries_refresh_local_backups_and_telemetry_without_network(tmp_path):
    now = datetime(2026, 10, 28, 18, tzinfo=timezone.utc)
    state = tmp_path / "deployment.json"
    spec = {"job": "safe-job", "account": "owner", "kernel_slug": "owner/current", "tasks": ["3class"]}
    row = {"job": "safe-job", "version": 1, "status": "RUNNING", "job_spec": spec,
           "deployment": {"version_number": 1}, "state_path": str(state)}
    first = _summaries([row], now)[0]
    assert first["artifacts"]["status"] == "unknown"
    assert first["telemetry"]["status"] == "unavailable"
    inventory = tmp_path / "artifact_inventory/safe-job.json"
    inventory.parent.mkdir()
    inventory.write_text(json.dumps({"schema": "vision_artifact_inventory_v1", "ref": "owner/current",
                                    "version_number": 1, "status": "backed_up", "downloaded_files": 3}))
    telemetry = tmp_path / "telemetry/safe-job.json"
    telemetry.parent.mkdir()
    telemetry.write_text(json.dumps({"schema": "vision_gpu_telemetry_v1", "ref": "owner/current",
        "version_number": 1, "source": "notebook_nvidia_smi", "measured_at": now.isoformat(),
        "gpus": [{"index": 0, "name": "Tesla T4", "utilization_percent": 12,
                  "memory_used_bytes": 100, "memory_total_bytes": 1000}]}))
    second = _summaries([row], now)[0]
    assert second["artifacts"]["downloaded_files"] == 3
    assert second["telemetry"]["status"] == "live"
    assert _summaries([row], now + timedelta(seconds=91))[0]["telemetry"]["status"] == "stale"


def test_registered_backup_is_visible_without_reading_credentials_or_remote_jobs():
    results = [dict(job="4class-reference", account="yasharrshahir", status="RUNNING",
                    job_spec={"profile": "personal"})]
    profiles = {"personal": {"name": "personal", "token": "do-not-display"},
                "thisisyrs": {"name": "thisisyrs", "role": "backup", "token": "do-not-display"}}
    roster = account_roster(results, profiles)
    assert len(roster) == 2
    assert roster[0]["account"] == "yasharrshahir" and roster[0]["profile"] == "personal"
    assert roster[1] == {"account": "thisisyrs", "profile": "thisisyrs", "role": "backup",
                         "status": "IDLE", "status_label": "Idle in this run", "assigned_jobs": []}
    assert "do-not-display" not in json.dumps(roster)
    assert all("token" not in entry for entry in roster)


def test_account_registry_failure_preserves_tracked_accounts(monkeypatch):
    import tools.watch_kaggle_vision as watcher
    def unreadable():
        raise OSError("Unavailable")
    monkeypatch.setattr(watcher, "registered_profiles", unreadable)
    roster = watcher.account_roster([dict(job="a", account="owner", status="READ_ERROR",
                                        job_spec={"profile": "alias"})])
    assert roster[0]["account"] == "owner"
    assert roster[0]["status_label"] == "Read unavailable"


def test_account_roster_ignores_malformed_or_token_looking_identifiers():
    profiles = {"[bold]": {}, "../outside": {}, "KGAT_secret": {}, "thisisyrs": {"role": "backup"}}
    assert [row["account"] for row in account_roster([], profiles)] == ["thisisyrs"]


def test_plain_terminal_lists_backup_without_faking_an_assigned_version(capsys):
    results = [dict(job="main", account="owner", status="RUNNING", version=1,
                    url="https://www.kaggle.com/code/owner/main", lines=[],
                    job_spec={"profile": "owner"})]
    results[0]["account_roster"] = account_roster(results, {"owner": {}, "thisisyrs": {"role": "backup"}})
    display("run", results)
    text = capsys.readouterr().out
    assert "thisisyrs | Idle in this run | Backup | No Vision job assigned" in text
    assert "thisisyrs | v1" not in text


def test_independent_benchmarks_do_not_replace_original_job_state_and_latest_retry_wins():
    rows = [dict(job="4class-gray", account="yshahir", status="RUNNING", job_spec={"profile": "yshahir"})]
    diagnostics = [dict(account="thisisyrs", status="ERROR", status_label="Benchmark failed"),
                   dict(account="yshahir", status="RUNNING", status_label="Benchmark running"),
                   dict(account="thisisyrs", status="QUEUED", status_label="Benchmark queued")]
    roster = account_roster(rows, {"yshahir": {}, "thisisyrs": {"role": "backup"}}, diagnostic=diagnostics)
    assert roster[0]["status"] == "RUNNING" and roster[0]["assigned_jobs"] == ["4class-gray"]
    assert roster[0]["external_diagnostic"]["status_label"] == "Benchmark running"
    assert roster[1]["external_diagnostic"]["status_label"] == "Benchmark queued"
    assert rows[0]["status"] == "RUNNING"


def staged_batch(tmp_path, run, stage, submitted_at, *, version=1, modified=100):
    repo = tmp_path / "repo"
    jobs = repo / "dist/kaggle_fast_vision" / run / stage / "jobs_manifest.json"
    jobs.parent.mkdir(parents=True)
    jobs.write_text(json.dumps(dict(run_id=run, stage=stage)))
    os.utime(jobs, (modified, modified))
    state = tmp_path / "work/kaggle_fast_vision" / run / stage / "deployment.json"
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps(dict(run_id=run, stage=stage,
        jobs={"a": dict(version_number=version, submitted_at=submitted_at)})))
    return jobs, state


def test_latest_submitted_uses_exact_staged_state_and_submission_time_not_touched_manifest(tmp_path):
    repo = tmp_path / "repo"
    old_jobs = repo / "dist/kaggle_parallel_vision/old/jobs_manifest.json"
    old_jobs.parent.mkdir(parents=True)
    old_jobs.write_text(json.dumps(dict(run_id="old")))
    os.utime(old_jobs, (9999999999, 9999999999))
    old_state = tmp_path / "work/kaggle_parallel_vision/old/deployment.json"
    old_state.parent.mkdir(parents=True)
    old_state.write_text(json.dumps(dict(run_id="old", jobs={"old": dict(version_number=1,
        submitted_at="2026-10-28T14:50:00Z", status="CANCEL_ACKNOWLEDGED")})))
    extraction = staged_batch(tmp_path, "new-extraction", "extract", "2026-10-29T01:00:00Z", modified=100)
    evaluation = staged_batch(tmp_path, "new-evaluation", "evaluate", "2026-10-29T02:00:00Z", modified=50)
    staged_batch(tmp_path, "not-submitted", "evaluate", "2026-10-29T03:00:00Z", version=None, modified=500)
    assert latest_submitted(repo) == evaluation
    state = json.loads(evaluation[1].read_text())
    state["stage"] = "extract"
    evaluation[1].write_text(json.dumps(state))
    assert latest_submitted(repo) == extraction


def test_cpu_summaries_do_not_read_or_borrow_gpu_usage(tmp_path):
    now = datetime(2026, 10, 29, 1, tzinfo=timezone.utc)
    row = dict(job="cpu", version=1, status="RUNNING", state_path=str(tmp_path / "deployment.json"),
        job_spec=dict(job="cpu", account="owner", kernel_slug="owner/cpu", stage="evaluate", tasks=["3class"]),
        deployment=dict(version_number=1), all_lines=["VISION_FIT heartbeat legacy_lr bins=30 1s/120s class_start class=1 CPU=0.0"])
    summary = _summaries([row], now)[0]
    assert summary["gpu_requested"] is False and summary["telemetry"]["status"] == "not_requested"
    assert summary["worker_cpu"]["percent"] == 0
    assert summary["worker_cpu"]["status"] == "last_logged"


def test_latest_submitted_discovers_single_reference_control(tmp_path):
    repo = tmp_path / "repo"
    staged_batch(tmp_path, "previous", "evaluate", "2026-10-28T22:00:00Z")
    jobs = repo / "dist/kaggle_reference_control/20261029t063000z/jobs_manifest.json"
    jobs.parent.mkdir(parents=True)
    jobs.write_text(json.dumps(dict(run_id="20261029t063000z", stage="reference_control")))
    state = tmp_path / "work/kaggle_reference_control/20261029t063000z/deployment.json"
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps(dict(run_id="20261029t063000z", jobs={"control": dict(
        version_number=1, submitted_at="2026-10-29T06:30:00Z")})))
    assert latest_submitted(repo) == (jobs, state)


def test_single_reference_control_snapshot_accepts_only_clean_control(tmp_path, monkeypatch):
    from tools import watch_kaggle_vision as watcher
    from tools.vision_monitor_signals import summarize_job
    monkeypatch.setattr(watcher, "registered_profiles", lambda: {})
    spec = dict(job="4class-reference-control", account="yasharrs", kernel_slug="yasharrs/control",
        tasks=["4class"], profiles=["v31_reference"], stage="reference_control",
        expected_counts={"4class": dict(train_clean=1496, test_clean=144)})
    jobs, state = tmp_path / "jobs.json", tmp_path / "state.json"
    jobs.write_text(json.dumps(dict(schema="parallel_vision_jobs_v1", stage="reference_control", run_id="test", jobs=[spec])))
    state.write_text(json.dumps(dict(run_id="test", jobs={})))
    run, rows = watcher.snapshot(jobs, state)
    assert run == "test" and len(rows) == 1 and rows[0]["status"] == "NOT_SUBMITTED"
    summary = summarize_job(spec, {}, dict(status="RUNNING", all_lines=[
        "4class v31_reference train_clean: 1496/1496", "4class v31_reference test_clean: 144/144"]),
        datetime(2026, 10, 29, 6, tzinfo=timezone.utc))
    assert summary["extraction_done"] == summary["extraction_total"] == 1640
    assert summary["extraction_complete"] and summary["gpu_requested"] is True
    assert len(summary["splits"]) == 2


def test_staged_fit_detail_does_not_regress_when_sse_replays_old_prefix():
    from tools.vision_monitor_signals import summarize_job
    now = datetime(2026, 10, 29, 1, tzinfo=timezone.utc)
    spec = dict(job="3class-both", account="owner", kernel_slug="owner/cpu", stage="evaluate",
        tasks=["3class"], profiles=["v31_reference"], expected_counts={"3class": dict(train_clean=1122, test_clean=108, test_noisy=540)})
    row = dict(url="https://www.kaggle.com/code/owner/cpu", version=1, status="RUNNING", events=[
        dict(time=10., data="Fitting linear diagnostic probes: 3class/v31_reference/temporal_potentials"),
        dict(time=100., data="VISION_FIT heartbeat svm C=0.3 fold=2 20s/30s class_start class=2 CPU=66.2")])
    memory = SnapshotMemory()
    memory.update("new", [row], now)
    replay = dict(row, events=[dict(time=20., data="VISION_FIT start legacy_lr bins=30 max_iter=2000 wall_cap=120s")])
    current = memory.update("new", [replay], now + timedelta(seconds=30))[0]
    summary = summarize_job(spec, {"version_number": 1}, current, now + timedelta(seconds=30))
    assert summary["fit_short"] == "SVM C=0.3 fold=2 class=2"
    assert summary["worker_cpu"]["percent"] == 66.2


def _wang_dashboard_fixture(tmp_path, monkeypatch):
    from tools import watch_kaggle_vision as watcher
    from tools import watch_kaggle_wang as wang
    repo = tmp_path / "repo"
    for run, submitted, status in (("old", "2026-10-29T08:48:00Z", "ERROR"),
                                    ("corrected", "2026-10-29T09:10:00Z", "RUNNING"),
                                    ("not-submitted", None, "NOT_SUBMITTED")):
        jobs = repo / "dist/kaggle_wang_pilot" / run / "jobs_manifest.json"
        jobs.parent.mkdir(parents=True)
        specs = [dict(job=f"wang-{k}choice-gpu", account=a, profile=p, n_choices=k,
                      kernel_slug=f"{a}/wang-{k}-{run}")
                 for k, a, p in ((3, "yasharrs", "yasharrs"), (4, "yasharrshahir", "personal"))]
        jobs.write_text(json.dumps(dict(stage="wang_gpu_pilot", run_id=run, jobs=specs)))
        state = tmp_path / "work/kaggle_wang_pilot" / run / "deployment.json"
        state.parent.mkdir(parents=True)
        state.write_text(json.dumps(dict(run_id=run, jobs={j["job"]: dict(status=status,
            ref=j["kernel_slug"], version_number=1 if submitted else None, submitted_at=submitted)
            for j in specs})))
    monkeypatch.setattr(watcher, "ROOT", repo)
    monkeypatch.setattr(watcher, "registered_profiles", lambda: {
        "yasharrs": {}, "personal": {}, "yshahir": {}, "thisisyrs": {"role": "backup"}})
    def poll(spec, saved, lines):
        assert "corrected" in spec["kernel_slug"]
        return dict(job=spec["job"], account=spec["account"], version=1, status=saved["status"],
            job_spec=spec, deployment=saved, url="https://www.kaggle.com/code/" + spec["kernel_slug"],
            all_lines=["WANG_PROGRESS " + json.dumps(dict(phase="simulating", completed_conditions=1,
                        condition_total=8 if spec["n_choices"] == 3 else 10, elapsed_seconds=30))])
    monkeypatch.setattr(wang, "poll_one", poll)
    return watcher, repo


def test_familiar_monitor_prefers_corrected_wang_and_preserves_explicit_vision(tmp_path, monkeypatch):
    from types import SimpleNamespace
    watcher, repo = _wang_dashboard_fixture(tmp_path, monkeypatch)
    args = SimpleNamespace(jobs=None, state=None)
    assert watcher._prefer_wang(args)
    current = watcher._load_wang_snapshot(args)
    assert current["run_id"] == "corrected" and len(current["rows"]) == 2
    assert all("corrected" in r["url"] and r["version"] == 1 for r in current["rows"])
    assert {r["account"] for r in current["accounts"]} == {"yasharrs", "yasharrshahir", "yshahir", "thisisyrs"}
    explicit = tmp_path / "vision.json"
    explicit.write_text(json.dumps(dict(stage="reference_control")))
    assert not watcher._prefer_wang(SimpleNamespace(jobs=explicit, state=tmp_path / "state.json"))


def test_combined_plain_display_distinguishes_wang_from_vision_history(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    watcher, repo = _wang_dashboard_fixture(tmp_path, monkeypatch)
    current = watcher._load_wang_snapshot(SimpleNamespace(jobs=None, state=None))
    current["history"] = [dict(job="3class-reference-control", account="yasharrs", version=1,
        status="COMPLETE", url="https://www.kaggle.com/code/yasharrs/vision-control")]
    watcher._display_wang_integrated(current)
    text = capsys.readouterr().out
    assert text.index("WANG GPU") < text.index("VISION HISTORY")
    assert "corrected" in text and "3 choices" in text and "4 choices" in text
    assert "3class-reference-control" in text and "1/8 conditions saved" in text
    assert "Awaiting an authenticated exact-version GPU sample" in text


def test_wang_gpu_utilization_never_calls_stale_samples_live():
    from datetime import datetime, timezone
    from tools.watch_kaggle_vision import _wang_gpu_label
    row = dict(status="RUNNING", version=1, job_spec={"kernel_slug": "owner/run"},
        gpu=dict(fresh=False, ref="owner/run", version_number=1,
                 measured_at="2000-01-01T00:00:00Z",
                 gpus=[dict(name="Tesla T4", utilization_percent=85, memory_used_bytes=1024**2)]))
    assert "last recorded, not live" in _wang_gpu_label(row)
    row["gpu"]["fresh"] = True
    row["gpu"]["measured_at"] = datetime.now(timezone.utc).isoformat()
    assert "live sample" in _wang_gpu_label(row)
