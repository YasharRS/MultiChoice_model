"""Serving cached monitor data must age measurements without fresh remote reads."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone

import pytest

from tools import kaggle_research_portal as portal


NOW = datetime(2026, 11, 11, 12, 0, tzinfo=timezone.utc)


def test_explicit_parallel_service_does_not_depend_on_research_plan_updates(monkeypatch, tmp_path):
    from tools import kaggle_parallel_monitor

    class Parallel:
        def __init__(self, *args):
            pass

        def __call__(self):
            return dict(monitor=dict(service="kaggle_parallel_live"))

    monkeypatch.setattr(kaggle_parallel_monitor, "ParallelReader", Parallel)
    monkeypatch.setattr(portal.dashboard, "read_json", lambda path: {})
    monkeypatch.setattr(portal, "_goal38_tree_progress", lambda *args: {})
    result = portal.SnapshotReader(tmp_path, "unrelated-future-round", tmp_path / "status.json", parallel_only=True)()
    assert result["monitor"]["service"] == "kaggle_parallel_live"


def test_parallel_tree_receives_current_exact_rows_and_adds_automatic_state(monkeypatch, tmp_path):
    from tools import kaggle_parallel_monitor

    class Parallel:
        def __init__(self, *args):
            pass

        def __call__(self):
            return dict(updated_at=NOW.isoformat(), batch=dict(run_id="new-run", stage="research"),
                accounts=[dict(account="owner", jobs=[dict(ref="owner/notebook", version=3,
                    status="RUNNING", phase="measuring", batches=dict(done=2, total=9))])])

    seen = []
    def progress(root, execution, rows):
        seen.extend(rows)
        return dict(K3_oracle=dict(status="running", note="Current exact run"))

    monkeypatch.setattr(kaggle_parallel_monitor, "ParallelReader", Parallel)
    monkeypatch.setattr(portal.dashboard, "read_json", lambda path: {})
    monkeypatch.setattr(portal, "_goal38_tree_progress", progress)
    result = portal.SnapshotReader(tmp_path, "future-round", tmp_path / "status.json", parallel_only=True)()
    assert seen[0]["job_spec"]["kernel_slug"] == "owner/notebook"
    assert seen[0]["version"] == 3 and seen[0]["progress"]["batches_done"] == 2
    assert result["tree_state"]["branches"][0]["leaves"][0]["id"] == "owner/notebook@3"
    assert result["tree_progress"]["K3_oracle"]["status"] == "running"


def cached_value(*, sample_age=0, poll_age=0, status="RUNNING", monitor=None):
    measured = (NOW - timedelta(seconds=sample_age)).isoformat()
    checked = (NOW - timedelta(seconds=poll_age)).isoformat()
    value = dict(updated_at=checked, accounts=[dict(account="yasharrs", jobs=[dict(
        ref="yasharrs/automatic-monitor-test", version=1, status=status, checked_at=checked,
        gpu=dict(fresh=True, age_seconds=0, measured_at=measured,
                 devices=[dict(index=0, utilization_percent=75)]))])])
    if monitor is not None:
        value["monitor"] = monitor
    return value


def serve(monkeypatch, value):
    monkeypatch.setattr(portal, "utcnow", lambda: NOW)
    state = portal.PortalState(lambda: value, interval=15)
    state.refresh_once()
    return state, state.snapshot()


def gpu(value):
    return value["accounts"][0]["jobs"][0]["gpu"]


@pytest.mark.parametrize("sample_age,fresh", [(-1, False), (0, True), (90, True), (90.01, False)])
def test_cached_running_gpu_is_revalidated_at_api_response_time(monkeypatch, sample_age, fresh):
    original = cached_value(sample_age=sample_age)
    before = deepcopy(original)
    state, result = serve(monkeypatch, original)
    assert gpu(result)["fresh"] is fresh
    assert gpu(result)["age_seconds"] == sample_age
    assert original == before and state._value == before
    gpu(result)["devices"].clear()
    assert gpu(state._value)["devices"]


@pytest.mark.parametrize("status", ["QUEUED", "SUBMITTED", "COMPILING", "COMPLETE", "ERROR", "READ_ERROR", "CANCEL_ACKNOWLEDGED"])
def test_cached_nonrunning_job_cannot_claim_live_gpu(monkeypatch, status):
    _, result = serve(monkeypatch, cached_value(status=status))
    assert gpu(result)["fresh"] is False


@pytest.mark.parametrize("measured_at", [None, "invalid", "2026-11-11T12:00:00"])
def test_missing_or_invalid_measurement_time_is_not_live(monkeypatch, measured_at):
    value = cached_value()
    gpu(value)["measured_at"] = measured_at
    _, result = serve(monkeypatch, value)
    assert gpu(result)["fresh"] is False and gpu(result)["age_seconds"] is None


def test_stalled_api_cache_cannot_claim_fresh_gpu_even_with_a_recent_sample(monkeypatch):
    value = cached_value(sample_age=10, poll_age=120)
    _, result = serve(monkeypatch, value)
    assert result["monitor"]["state"] == "stale"
    assert result["monitor"]["poll_age_seconds"] == 120
    assert gpu(result)["age_seconds"] == 10 and gpu(result)["fresh"] is False
    assert gpu(value)["fresh"] is True


def test_refresh_failure_invalidates_live_flag_and_keeps_last_remote_evidence(monkeypatch):
    remote = (NOW - timedelta(seconds=20)).isoformat()
    value = cached_value(monitor=dict(state="healthy", last_remote_success_at=remote,
                                     source="official_kaggle_sdk", diagnostics=dict(status="available")))
    state, _ = serve(monkeypatch, value)

    def fail():
        raise RuntimeError("Remote status read failed")

    state.refresh = fail
    state.refresh_once()
    result = state.snapshot()
    assert result["monitor"]["state"] == "error" and result["error"]
    assert result["monitor"]["last_remote_success_at"] == remote
    assert result["updated_at"] == value["updated_at"]
    assert gpu(result)["fresh"] is False and gpu(state._value)["fresh"] is True


@pytest.mark.parametrize("reader_state", ["healthy", "degraded", "idle", "error", "stale"])
def test_reader_health_and_metadata_are_preserved(monkeypatch, reader_state):
    last_remote = (NOW - timedelta(seconds=80)).isoformat()
    refreshed = (NOW - timedelta(seconds=5)).isoformat()
    value = cached_value(monitor=dict(state=reader_state, last_refresh_at=refreshed,
        last_remote_success_at=last_remote, source="official_kaggle_sdk", diagnostics=dict(failed=1)))
    _, result = serve(monkeypatch, value)
    monitor = result["monitor"]
    assert monitor == dict(value["monitor"], poll_age_seconds=5, target_interval_seconds=15, automatic=True)
    assert gpu(result)["fresh"] is (reader_state not in {"error", "stale"})


@pytest.mark.parametrize("checked_age", [91, -1])
def test_old_or_future_per_job_status_is_not_hidden_by_recent_global_refresh(monkeypatch, checked_age):
    value = cached_value()
    value["accounts"][0]["jobs"][0]["checked_at"] = (NOW - timedelta(seconds=checked_age)).isoformat()
    _, result = serve(monkeypatch, value)
    assert result["monitor"]["state"] == "healthy"
    assert gpu(result)["fresh"] is False


def test_restart_revalidates_cached_sample_before_first_remote_refresh(monkeypatch, tmp_path):
    monkeypatch.setattr(portal, "utcnow", lambda: NOW)
    value = cached_value(poll_age=300, sample_age=300)
    cache = tmp_path / "live.json"
    portal.write_json(cache, value)
    calls = []
    state = portal.PortalState(lambda: calls.append(1), interval=15, cache=cache)
    result = state.snapshot()
    assert not calls and result["monitor"]["state"] == "stale"
    assert gpu(result)["fresh"] is False and gpu(result)["age_seconds"] == 300
    assert state._value == value


def test_automatic_poll_health_does_not_invent_remote_success(monkeypatch):
    _, result = serve(monkeypatch, cached_value())
    assert result["monitor"] == dict(last_refresh_at=NOW.isoformat(), poll_age_seconds=0,
        target_interval_seconds=15, state="healthy", automatic=True)
    assert "last_remote_success_at" not in result["monitor"]


def test_initial_empty_state_is_idle_and_future_cache_is_stale(monkeypatch):
    monkeypatch.setattr(portal, "utcnow", lambda: NOW)
    empty = portal.PortalState(lambda: {}, interval=15).snapshot()
    assert empty["monitor"]["state"] == "idle" and empty["monitor"]["poll_age_seconds"] is None
    _, future = serve(monkeypatch, cached_value(poll_age=-1))
    assert future["monitor"]["state"] == "stale" and gpu(future)["fresh"] is False


def test_cached_execution_location_expires_without_losing_research_history(monkeypatch):
    source = cached_value()
    source["accounts"][0]["jobs"][0]["phase"] = "native_measurement"
    source["tree_state"] = dict(revision="unchanged", changed_at=NOW.isoformat(), current={}, branches=[dict(
        id="current-runs", leaves=[dict(id="yasharrs/automatic-monitor-test@1", status="running",
            activity=dict(state="running", phase="native_measurement", checked_at=NOW.isoformat()))])])
    state, first = serve(monkeypatch, source)
    assert first["tree_state"]["current"]["active_count"] == 1
    monkeypatch.setattr(portal, "utcnow", lambda: NOW + timedelta(seconds=91))
    expired = state.snapshot()["tree_state"]
    assert expired["current"]["active_count"] == 0 and expired["revision"] == "unchanged"
    assert expired["branches"][0]["leaves"][0]["status"] == "running"
    assert expired["branches"][0]["leaves"][0]["activity"]["state"] == "unconfirmed"
    assert state._value["tree_state"]["branches"][0]["leaves"][0]["activity"]["state"] == "running"
