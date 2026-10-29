"""Transient log gaps must not erase the latest exact-version Wang stage."""
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from tools import watch_kaggle_wang as watcher
from tools.watch_kaggle_vision import SnapshotMemory


def test_progress_survives_missing_and_replayed_log_prefixes(tmp_path, monkeypatch):
    specs = [dict(job=f"wang-{k}", account=account, n_choices=k,
                  kernel_slug=f"{account}/wang-{k}")
             for k, account in ((3, "yasharrs"), (4, "yasharrshahir"))]
    jobs, state = tmp_path / "jobs.json", tmp_path / "deployment.json"
    manifest = dict(stage="wang_gpu_pilot", run_id="current", jobs=specs)
    jobs.write_text(json.dumps(manifest))
    state.write_text(json.dumps(dict(run_id="current", jobs={spec["job"]:
        dict(version_number=1, ref=spec["kernel_slug"]) for spec in specs})))
    events = [dict(time=100., data='WANG_PROGRESS {"phase":"simulating","condition":"equal"}')]
    monkeypatch.setattr(watcher, "_LOG_MEMORY", SnapshotMemory())

    def poll(spec, saved, _lines):
        return dict(job=spec["job"], account=spec["account"], version=1, status="RUNNING",
                    url="https://www.kaggle.com/code/" + spec["kernel_slug"], events=list(events))

    monkeypatch.setattr(watcher, "poll_one", poll)
    assert all(row["progress"]["condition"] == "equal" for row in watcher.snapshot(jobs, state)[1])
    events.clear()
    assert all(row["progress"]["condition"] == "equal" for row in watcher.snapshot(jobs, state)[1])
    events.append(dict(time=10., data='WANG_PROGRESS {"phase":"compiling"}'))
    assert all(row["progress"]["condition"] == "equal" for row in watcher.snapshot(jobs, state)[1])
    manifest["run_id"] = "replacement"
    jobs.write_text(json.dumps(manifest))
    saved = json.loads(state.read_text())
    saved["run_id"] = "replacement"
    state.write_text(json.dumps(saved))
    events.clear()
    assert all("progress" not in row for row in watcher.snapshot(jobs, state)[1])
    events.extend([
        dict(time=200., data='WANG_FINISHED {"status":"complete","n_choices":3,"completed_conditions":8}'),
        dict(time=201., data='WANG_NOTEBOOK_FINISHED complete')])
    rows = watcher.snapshot(jobs, state)[1]
    assert rows[0]["progress"]["completed_conditions"] == 8
    assert rows[0]["stage_line"] == "Pilot complete | 8/8 conditions saved"
    assert "completion" not in rows[1]  # A different choice count is not adopted.


def connected_fixture(tmp_path):
    specs = [dict(job=f"connected-{k}", account=account, profile=profile, n_choices=k,
                  kernel_slug=f"{account}/connected-{k}", scientific_preflight=dict(eligible=k == 3, missing_classes=[] if k == 3 else ["cow"]))
             for k, account, profile in ((3, "yasharrs", "yasharrs"), (4, "yasharrshahir", "personal"))]
    jobs = tmp_path / "jobs.json"
    state = tmp_path / "deployment.json"
    jobs.write_text(json.dumps(dict(stage="vision_wang_bridge", run_id="connected", jobs=specs)))
    state.write_text(json.dumps(dict(run_id="connected", jobs={spec["job"]: dict(ref=spec["kernel_slug"],
        status="RUNNING" if spec["n_choices"] == 3 else "BLOCKED_EMPTY_POPULATION",
        version_number=1 if spec["n_choices"] == 3 else None,
        scientific_preflight=spec["scientific_preflight"]) for spec in specs})))
    return jobs, state


def test_connected_progress_and_preflight_stop_never_poll_or_link_blocked_job(tmp_path, monkeypatch):
    from tools import watch_kaggle_vision as vision
    jobs, state = connected_fixture(tmp_path)
    calls = []
    progress = dict(phase="calibrating", condition="sum_g2/batch1", stage_samples_done=20, stage_samples_total=30,
                    batches_done=5, batches_total=59, pooling="sum", gain_multiplier=2., elapsed_seconds=45)
    def poll(spec, saved, lines):
        calls.append(spec["n_choices"])
        assert spec["n_choices"] == 3
        return dict(job=spec["job"], account=spec["account"], version=1, status="RUNNING",
                    job_spec=spec, deployment=saved, url="https://www.kaggle.com/code/" + spec["kernel_slug"],
                    all_lines=["WANG_PROGRESS " + json.dumps(progress)])
    monkeypatch.setattr(watcher, "poll_one", poll)
    monkeypatch.setattr(watcher, "_LOG_MEMORY", SnapshotMemory())
    _, rows = watcher.snapshot(jobs, state)
    assert calls == [3]
    assert rows[0]["kind"] == "connected" and rows[0]["display_title"] == "Vision→Wang"
    assert all(text in rows[0]["stage_line"] for text in ("TRAIN validation", "20/30 images", "5/59 batches", "pooling sum", "gain ×2"))
    stopped = rows[1]
    assert stopped["status"] == "BLOCKED_EMPTY_POPULATION" and stopped["url"] == "" and stopped["version"] is None
    assert stopped["gpu"] is None and "cow-selective" in stopped["stage_line"] and "no notebook submitted" in stopped["stage_line"]
    assert vision._wang_gpu_label(stopped) == "Not started; preflight stop"
    roster = vision.account_roster(rows, {"yasharrs": {}, "personal": {}, "yshahir": {}, "thisisyrs": {"role": "backup"}})
    assert len(roster) == 4
    assert next(r for r in roster if r["account"] == "yasharrshahir")["status_label"] == "Preflight stop"


def test_connected_completion_counts_stages_not_synthetic_conditions(tmp_path, monkeypatch):
    jobs, state = connected_fixture(tmp_path)
    line = "WANG_FINISHED " + json.dumps(dict(kind="connected", status="complete", n_choices=3, completed_conditions=3, stages_total=3))
    monkeypatch.setattr(watcher, "_LOG_MEMORY", SnapshotMemory())
    monkeypatch.setattr(watcher, "poll_one", lambda spec, saved, lines: dict(job=spec["job"], account=spec["account"],
        version=1, status="COMPLETE", url="url", all_lines=[line, "WANG_NOTEBOOK_FINISHED complete"]))
    rows = watcher.snapshot(jobs, state)[1]
    assert rows[0]["stage_line"] == "Baseline complete | 3/3 stages complete"
    assert rows[0]["progress"]["completed_stages"] == 3
    assert "condition_total" not in rows[0]["progress"]


def test_latest_discovers_connected_family_and_ignores_unsubmitted_preparations(tmp_path):
    root = tmp_path / "repo"
    for family, stage, run, stamp in (("kaggle_wang_pilot", "wang_gpu_pilot", "old", "2026-10-29T09:10:00Z"),
                                    ("kaggle_connected_wang", "vision_wang_bridge", "new", "2026-10-29T11:19:00Z"),
                                    ("kaggle_connected_wang", "vision_wang_bridge", "future", None)):
        jobs = root / "dist" / family / run / "jobs_manifest.json"
        jobs.parent.mkdir(parents=True)
        jobs.write_text(json.dumps(dict(stage=stage, run_id=run, jobs=[dict(job="three", kernel_slug="owner/run") ])))
        state = tmp_path / "work" / family / run / "deployment.json"
        state.parent.mkdir(parents=True)
        state.write_text(json.dumps(dict(run_id=run, jobs=dict(three=dict(ref="owner/run", version_number=1 if stamp else None, submitted_at=stamp)))))
    jobs, state = watcher.latest(root)
    assert jobs.parent.name == "new" and "kaggle_connected_wang" in str(jobs)


def test_gpu_freshness_requires_active_exact_ref_version_and_age():
    from tools import watch_kaggle_vision as vision
    now = datetime.now(timezone.utc)
    row = dict(status="RUNNING", version=1, job_spec={"kernel_slug": "owner/run"},
        gpu=dict(ref="owner/run", version_number=1, measured_at=now.isoformat(), fresh=True,
                 gpus=[dict(name="T4", utilization_percent=80, memory_used_bytes=1024**2)]))
    assert watcher.gpu_is_fresh(row, now)
    assert "live sample" in vision._wang_gpu_label(row)
    # A saved snapshot is re-rendered after a refresh error; its old fresh flag
    # must not turn an expired sample into a perpetually live GPU indication.
    row["gpu"]["measured_at"] = (now - timedelta(seconds=91)).isoformat()
    assert not watcher.gpu_is_fresh(row, now)
    assert "last recorded, not live" in vision._wang_gpu_label(row)
    row["gpu"]["measured_at"] = now.isoformat()
    row["gpu"]["version_number"] = 2
    assert not watcher.gpu_is_fresh(row, now)
    row["gpu"]["version_number"] = 1
    row["gpu"]["ref"] = "owner/other"
    assert not watcher.gpu_is_fresh(row, now)
    row["gpu"]["ref"] = "owner/run"
    row["status"] = "READ_ERROR"
    assert not watcher.gpu_is_fresh(row, now)


def test_integrated_connected_display_retains_history_without_nonexistent_link(tmp_path, monkeypatch, capsys):
    from tools import watch_kaggle_vision as vision
    jobs, state = connected_fixture(tmp_path)
    monkeypatch.setattr(watcher, "_LOG_MEMORY", SnapshotMemory())
    monkeypatch.setattr(watcher, "poll_one", lambda spec, saved, lines: dict(job=spec["job"], account=spec["account"],
        version=1, status="QUEUED", url="https://www.kaggle.com/code/" + spec["kernel_slug"], lines=[]))
    rows = watcher.snapshot(jobs, state)[1]
    snapshot = dict(run_id="connected", kind="connected", rows=rows, accounts=[], updated_at=datetime.now(timezone.utc),
                    history=[dict(job="vision-reference", account="yasharrs", version=1, status="COMPLETE", stage="control")])
    vision._display_wang_integrated(snapshot)
    text = capsys.readouterr().out
    assert "Vision→Wang" in text and "VISION HISTORY" in text and "vision-reference" in text
    assert "Preflight stop" in text and "vNone" not in text
    assert "https://www.kaggle.com/code/yasharrshahir/connected-4" not in text
    assert vision._prefer_wang(SimpleNamespace(jobs=jobs, state=state))


def test_human_local_progress_distinguishes_final_cpu_and_stale_records(tmp_path):
    import os,time
    state=tmp_path/'evaluate/deployment.json';path=tmp_path/'final/3class/progress.json';path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(status='running',stage='heldout_evaluation',track='holdout_source',bootstrap_done=20,bootstrap_planned=200,remaining_seconds=100)))
    status=watcher.human_cpu_progress(state,3)
    assert status['progress']['fresh'] and '20/200' in status['line'] and '100s budget left' in status['line']
    os.utime(path,(time.time()-120,time.time()-120))
    status=watcher.human_cpu_progress(state,3)
    assert not status['progress']['fresh'] and '(stale)' in status['line']
    path.write_text(json.dumps(dict(status='complete')))
    assert watcher.human_cpu_progress(state,3) is None


def test_human_workflow_failure_is_visible_without_changing_remote_status(tmp_path,monkeypatch):
    stage=tmp_path/'screen-fixed';stage.mkdir();jobs,state=connected_fixture(stage)
    manifest=json.loads(jobs.read_text())
    for spec in manifest['jobs']:spec['human_pilot']=True
    jobs.write_text(json.dumps(manifest))
    (tmp_path/'workflow.json').write_text(json.dumps(dict(run_id='connected',status='needs_review',phase='stopped_without_retry',error='native bank invalid')))
    monkeypatch.setattr(watcher,'_LOG_MEMORY',SnapshotMemory())
    monkeypatch.setattr(watcher,'poll_one',lambda spec,saved,lines:dict(job=spec['job'],account=spec['account'],version=1,status='COMPLETE',url='url',all_lines=[]))
    row=watcher.snapshot(jobs,state)[1][0]
    assert row['status']=='COMPLETE' and row['workflow']['status']=='needs_review'
    assert 'stopped without retry' in row['stage_line'] and 'native bank invalid' in row['stage_line']
