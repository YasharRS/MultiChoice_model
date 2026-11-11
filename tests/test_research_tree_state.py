"""The research graph advances on observed work and validated review evidence."""
from copy import deepcopy
import json

import pytest

from tools import research_tree_state as tree


def snapshot(status="QUEUED", *, stamp="2026-11-11T10:00:00+00:00", phase=None,
             done=0, total=10, verified=0):
    job = dict(id="job", ref="account/run", version=1, status=status, checked_at=stamp,
               phase=phase, stage="ETA 25 seconds", batches=dict(done=done, total=total),
               artifacts=dict(verified_files=verified), logs=["poll log"],
               gpu=dict(fresh=True, measured_at=stamp, utilization=90),
               url="https://www.kaggle.com/code/account/run")
    return dict(updated_at=stamp, stage="current research", accounts=[dict(account="account", jobs=[job])],
                batch=dict(run_id="batch-one", stage="paired native control"), tree_progress={})


def only_leaf(value):
    assert value["schema"] == "research_tree_state_v1"
    assert value["branches"][0]["id"] == "current-runs"
    return value["branches"][0]["leaves"][0]


def test_poll_timestamps_gpu_raw_stage_logs_and_quota_never_advance_tree(tmp_path):
    tracker = tree.ResearchTreeTracker(tmp_path / "tree.json")
    initial = snapshot("RUNNING", phase="native", done=2)
    first = tracker.update(initial)
    noisy = deepcopy(initial)
    noisy["updated_at"] = "2026-11-11T10:00:15+00:00"
    noisy["accounts"][0]["quota"] = dict(remaining_hours=9)
    job = noisy["accounts"][0]["jobs"][0]
    job.update(checked_at=noisy["updated_at"], logs=["other poll log"], stage="ETA 10 seconds",
               gpu=dict(fresh=False, measured_at=noisy["updated_at"], utilization=1))
    job["batches"].update(percent=100, source="changed provider")
    job["artifacts"]["bytes"] = 123456
    second = tracker.update(noisy)
    assert second["revision"] == first["revision"]
    assert second["changed_at"] == first["changed_at"] == initial["updated_at"]
    assert second["checked_at"] == noisy["updated_at"]
    assert second["recent_steps"] == first["recent_steps"]
    assert only_leaf(second)["id"] == "account/run@1"


@pytest.mark.parametrize("status,expected,next_step", [
    ("QUEUED", "pending", "انتظار برای شروع"),
    ("RUNNING", "running", "ادامهٔ محاسبه"),
    ("COMPILING", "running", "ادامهٔ محاسبه"),
    ("COMPLETE", "pending", "حفظ خروجی و بررسی علمی"),
    ("ERROR", "failed", "بررسی خطای اجرا"),
    ("CANCEL_ACKNOWLEDGED", "failed", "بررسی خطای اجرا"),
])
def test_runtime_status_never_promotes_a_scientific_result(tmp_path, status, expected, next_step):
    tracker = tree.ResearchTreeTracker(tmp_path / "tree.json")
    value = tracker.update(snapshot(status))
    leaf = only_leaf(value)
    assert leaf["status"] == expected and next_step in leaf["note"]
    assert leaf["status"] not in {"best", "promising"}
    assert leaf["url"] == "https://www.kaggle.com/code/account/run"
    assert value["current"]["status"] == expected


@pytest.mark.parametrize("field,value", [("phase", "native_fit"), ("done", 2), ("total", 11), ("verified", 3)])
def test_phase_completed_batch_and_verified_file_changes_create_one_step(tmp_path, field, value):
    tracker = tree.ResearchTreeTracker(tmp_path / "tree.json")
    first = tracker.update(snapshot("RUNNING", phase="compile"))
    change = dict(phase="compile", stamp="2026-11-11T10:01:00+00:00")
    change[field] = value
    second = tracker.update(snapshot("RUNNING", **change))
    assert second["revision"] != first["revision"]
    assert second["changed_at"] == change["stamp"]
    assert len(second["recent_steps"]) == len(first["recent_steps"]) + 1
    assert second["recent_steps"][-1]["at"] == change["stamp"]
    assert tracker.update(snapshot("RUNNING", **change))["recent_steps"] == second["recent_steps"]


def test_preservation_is_a_step_while_complete_still_awaits_independent_review(tmp_path):
    tracker = tree.ResearchTreeTracker(tmp_path / "tree.json")
    first = tracker.update(snapshot("COMPLETE", done=10))
    preserved = snapshot("COMPLETE", done=10, stamp="2026-11-11T10:02:00+00:00")
    preserved["accounts"][0]["jobs"][0]["artifacts"].update(
        downloaded_files=4, available_files=4, backup_complete=True)
    second = tracker.update(preserved)
    leaf = only_leaf(second)
    assert second["revision"] != first["revision"] and leaf["status"] == "pending"
    assert "بررسی مستقل علمی" in leaf["note"] and "4/4" in leaf["note"]
    sparse = deepcopy(preserved)
    sparse["updated_at"] = "2026-11-11T10:02:15+00:00"
    sparse["accounts"][0]["jobs"][0]["artifacts"] = {}
    assert tracker.update(sparse)["revision"] == second["revision"]


def test_only_upstream_validated_reviews_create_scientific_review_events(tmp_path):
    tracker = tree.ResearchTreeTracker(tmp_path / "tree.json")
    first = tracker.update(snapshot("COMPLETE"))
    reviewed = snapshot("COMPLETE", stamp="2026-11-11T10:03:00+00:00")
    reviewed["tree_progress"] = dict(K3=dict(status="failed", note="Verified review: reference retained"))
    second = tracker.update(reviewed)
    assert second["revision"] != first["revision"]
    assert second["recent_steps"][-1]["status"] == "failed"
    assert second["recent_steps"][-1]["note"] == reviewed["tree_progress"]["K3"]["note"]
    assert only_leaf(second)["status"] == "pending"
    reviewed["updated_at"] = "2026-11-11T10:04:00+00:00"
    reviewed["tree_progress"]["K3"].update(status="promising", note="Independent descriptive criteria passed")
    third = tracker.update(reviewed)
    assert third["recent_steps"][-1]["status"] == "promising"
    assert only_leaf(third)["status"] == "pending"
    assert third["revision"] != second["revision"]


def test_restart_restores_revision_changed_time_last_known_jobs_and_journal(tmp_path):
    path = tmp_path / "runtime" / "tree.json"
    value = snapshot("RUNNING", phase="native", done=5)
    first = tree.ResearchTreeTracker(path).update(value)
    value["updated_at"] = "2026-11-11T10:05:00+00:00"
    second = tree.ResearchTreeTracker(path).update(value)
    assert second["revision"] == first["revision"] and second["changed_at"] == first["changed_at"]
    assert second["recent_steps"] == first["recent_steps"]
    assert only_leaf(second)["note"] == only_leaf(first)["note"]
    assert only_leaf(first)["activity"]["state"] == "running"
    assert only_leaf(second)["activity"]["state"] == "unconfirmed"
    assert second["current"]["active_ids"] == []
    assert json.loads(path.read_text(encoding="utf-8"))["checked_at"] == value["updated_at"]


def test_read_errors_missing_jobs_and_sparse_progress_do_not_fake_progress(tmp_path):
    tracker = tree.ResearchTreeTracker(tmp_path / "tree.json")
    first = tracker.update(snapshot("RUNNING", phase="native", done=3, verified=2))
    failed = snapshot("READ_ERROR", phase="untrusted", done=0, verified=0,
                      stamp="2026-11-11T10:06:00+00:00")
    second = tracker.update(failed)
    assert second["revision"] == first["revision"] and second["recent_steps"] == first["recent_steps"]
    assert second["read_errors"] == 1 and only_leaf(second)["status"] == "running"
    missing = dict(updated_at="2026-11-11T10:06:15+00:00", accounts=[], error="offline", tree_progress={})
    third = tracker.update(missing)
    assert third["revision"] == first["revision"] and only_leaf(third)["note"] == only_leaf(first)["note"]
    assert only_leaf(third)["activity"]["state"] == "unconfirmed"
    assert third["current"]["active_count"] == 0
    sparse = snapshot("RUNNING", phase=None, done=None, total=None, verified=None)
    assert tracker.update(sparse)["revision"] == first["revision"]


def test_unknown_failed_read_cannot_create_a_job_or_meaningful_event(tmp_path):
    source = snapshot("READ_ERROR")
    source["batch"] = None
    value = tree.ResearchTreeTracker(tmp_path / "tree.json").update(source)
    assert value["branches"][0]["leaves"] == [] and value["recent_steps"] == []


def test_exact_new_version_is_a_separate_leaf_and_step(tmp_path):
    tracker = tree.ResearchTreeTracker(tmp_path / "tree.json")
    first = tracker.update(snapshot("COMPLETE"))
    next_version = snapshot("QUEUED", stamp="2026-11-11T10:07:00+00:00")
    next_version["accounts"][0]["jobs"][0]["version"] = 2
    second = tracker.update(next_version)
    assert [leaf["id"] for leaf in second["branches"][0]["leaves"]] == ["account/run@1", "account/run@2"]
    assert second["revision"] != first["revision"]


def test_cache_and_event_journal_are_bounded(tmp_path):
    tracker = tree.ResearchTreeTracker(tmp_path / "tree.json")
    value = snapshot("RUNNING")
    prototype = value["accounts"][0]["jobs"][0]
    value["accounts"][0]["jobs"] = [dict(prototype, ref="account/run-" + str(i)) for i in range(150)]
    result = tracker.update(value)
    assert len(result["branches"][0]["leaves"]) == tree._MAX_JOBS
    assert len(result["recent_steps"]) == 20
    assert (tmp_path / "tree.json").stat().st_size <= tree._MAX_CACHE_BYTES
    restored = tree.ResearchTreeTracker(tmp_path / "tree.json").update(dict(updated_at=value["updated_at"], accounts=[]))
    assert restored["revision"] == result["revision"]


def test_atomic_write_failure_preserves_prior_complete_cache(tmp_path, monkeypatch):
    path = tmp_path / "tree.json"
    tracker = tree.ResearchTreeTracker(path)
    first = tracker.update(snapshot("QUEUED"))
    before = path.read_bytes()
    monkeypatch.setattr(tree.os, "replace", lambda *args: (_ for _ in ()).throw(OSError("disk failure")))
    second = tracker.update(snapshot("RUNNING"))
    assert second["persistence_error"] == "OSError" and path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))
    assert tree.ResearchTreeTracker(path)._state["revision"] == first["revision"]


def test_corrupt_cache_recovers_without_inventing_research_events(tmp_path):
    path = tmp_path / "tree.json"
    path.write_text("broken JSON", encoding="utf-8")
    value = tree.ResearchTreeTracker(path).update(dict(updated_at="2026-11-11T10:08:00+00:00", accounts=[]))
    assert value["recent_steps"] == [] and value["branches"][0]["leaves"] == []


def test_historical_leaves_stay_visible_but_current_counts_follow_observed_jobs(tmp_path):
    tracker = tree.ResearchTreeTracker(tmp_path / "tree.json")
    tracker.update(snapshot("RUNNING", done=5))
    new = snapshot("QUEUED")
    new["accounts"][0]["jobs"][0]["ref"] = "account/new-run"
    new["batch"]["run_id"] = "batch-two"
    second = tracker.update(new)
    assert len(second["branches"][0]["leaves"]) == 2
    assert second["current"]["status"] == "pending"
    assert "در حال اجرا: 0" in second["current"]["note"]
    assert "بسته‌های کامل: 0/10" in second["current"]["note"]


def test_new_batch_is_meaningful_before_confirmed_jobs_exist(tmp_path):
    tracker = tree.ResearchTreeTracker(tmp_path / "tree.json")
    first = tracker.update(dict(updated_at="first", accounts=[]))
    new = dict(updated_at="second", accounts=[], batch=dict(run_id="new-batch", stage="prepare"))
    second = tracker.update(new)
    assert second["revision"] != first["revision"] and second["changed_at"] == "second"
    assert "new-batch" in second["recent_steps"][-1]["note"]


def test_friendly_research_labels_and_unknown_status_allowlist(tmp_path):
    tracker = tree.ResearchTreeTracker(tmp_path / "tree.json")
    source = snapshot("RUNNING", phase="parallel_gpu_validation_and_compile")
    source["batch"]["stage"] = "goal38_paired_recurrence_R3"
    source["accounts"][0]["jobs"][0].update(task="3class", repeat=2)
    first = tracker.update(source)
    assert "سه‌کلاسه · تکرار 2 · account" in only_leaf(first)["title"]
    assert "کامپایل و کنترل GPU" in only_leaf(first)["note"]
    assert first["current"]["title"] == "هدف ۳۸ · آزمون جفت‌شدهٔ بازگشت ونگ"
    source["accounts"][0]["jobs"][0]["status"] = "SCIENCE_ACCEPTED_BY_LOG"
    second = tracker.update(source)
    assert second["revision"] == first["revision"] and second["recent_steps"] == first["recent_steps"]
    assert second["current"]["status"] == "running" and second["read_errors"] == 1


def test_digest_matching_malformed_nested_cache_is_discarded_safely(tmp_path):
    path = tmp_path / "tree.json"
    tree.ResearchTreeTracker(path).update(snapshot("RUNNING"))
    cache = json.loads(path.read_text(encoding="utf-8"))
    del cache["semantic"]["jobs"]["account/run@1"]["phase"]
    cache["revision"] = tree._digest(cache["semantic"])
    path.write_text(json.dumps(cache), encoding="utf-8")
    value = tree.ResearchTreeTracker(path).update(dict(updated_at="later", accounts=[]))
    assert value["recent_steps"] == [] and value["branches"][0]["leaves"] == []


@pytest.mark.parametrize("status,age,expected", [("RUNNING", 0, True), ("COMPILING", 90, True),
    ("RUNNING", 91, False), ("RUNNING", -1, False), ("COMPLETE", 0, False), ("QUEUED", 0, False)])
def test_active_location_requires_a_recent_exact_running_observation(tmp_path, status, age, expected):
    from datetime import datetime, timedelta
    value = snapshot(status, phase="parallel_gpu_validation_and_compile")
    job = value["accounts"][0]["jobs"][0]
    job["checked_at"] = (datetime.fromisoformat(value["updated_at"]) - timedelta(seconds=age)).isoformat()
    result = tree.ResearchTreeTracker(tmp_path / "tree.json").update(value)
    assert (only_leaf(result)["activity"]["state"] == "running") is expected
    assert result["current"]["active_count"] == int(expected)
    assert only_leaf(result)["activity"]["phase"] == "کامپایل و کنترل GPU"


def test_parallel_active_locations_follow_each_version_and_clear_after_completion(tmp_path):
    tracker = tree.ResearchTreeTracker(tmp_path / "tree.json")
    value = snapshot("RUNNING", phase="measuring")
    second_job = deepcopy(value["accounts"][0]["jobs"][0])
    second_job.update(ref="account/other", version=2)
    value["accounts"][0]["jobs"].append(second_job)
    first = tracker.update(value)
    assert first["current"]["active_ids"] == ["account/run@1", "account/other@2"]
    value["accounts"][0]["jobs"][0]["status"] = "COMPLETE"
    second = tracker.update(value)
    assert second["current"]["active_ids"] == ["account/other@2"]
    assert only_leaf(second)["activity"]["state"] == "inactive"
