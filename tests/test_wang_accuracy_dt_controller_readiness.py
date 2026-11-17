import json
from unittest.mock import Mock, call

import pytest

from tools import run_wang_accuracy_dt_controller as controller
from tools.run_wang_accuracy_dt_controller import readiness


@pytest.fixture
def cancelled(tmp_path):
    ref = "owner/wang-stage"
    check = "2026-11-17T12:00:00+00:00"
    path = tmp_path / "inventory.json"
    snapshot = dict(status="no_outputs", session_status="CANCEL_ACKNOWLEDGED", version_number=1, ref=ref,
                    listing_source="exact_version_session_outputs", listing_stale=False, errors=[], files=[],
                    currently_published_files=0, terminal_status_checked_at=check)
    state = dict(status="CANCEL_ACKNOWLEDGED", version=1, ref=ref, checked_at=check, backup_complete=False,
                 available_files=0, downloaded_files=0, backup_error=None, inventory_status="no_outputs",
                 published_stage_result=False, inventory=str(path))
    return path, snapshot, state


def test_cancelled_with_fresh_exact_empty_inventory_is_preserved(cancelled):
    path, snapshot, state = cancelled
    path.write_text(json.dumps(snapshot))
    assert readiness(state) == "terminal_failure_preserved"


def test_manual_version_uses_its_fresh_inventory_status(cancelled):
    path, snapshot, state = cancelled
    checked = snapshot.pop("terminal_status_checked_at")
    path.write_text(json.dumps(snapshot | {"version_number": 3, "checked_at": checked}))
    assert readiness(state | {"version": 3}) == "terminal_failure_preserved"


@pytest.mark.parametrize("change", [
    {"version_number": 2},
    {"terminal_status_checked_at": "earlier"},
    {"listing_source": "another_listing"},
    {"listing_stale": True},
    {"errors": [{"http": 429}]},
    {"files": [{"name": "previous-output"}]},
])
def test_inconclusive_cancelled_archive_stays_observing(cancelled, change):
    path, snapshot, state = cancelled
    path.write_text(json.dumps(snapshot | change))
    assert readiness(state) == "observing"


@pytest.mark.parametrize("change", [
    {"status": "RUNNING"},
    {"status": "COMPLETE"},
    {"backup_error": {"http": 429}},
    {"published_stage_result": True},
    {"available_files": 1},
])
def test_other_unbacked_states_stay_observing(cancelled, change):
    path, snapshot, state = cancelled
    path.write_text(json.dumps(snapshot))
    assert readiness(state | change) == "observing"


@pytest.fixture
def queued_episode(tmp_path, monkeypatch):
    pytest.importorskip("requests.exceptions")
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps({"task": "3class", "preflight": {"path": "unused"}}))
    deployment = tmp_path / "exact-private-v1.json"
    deployment.write_text('{"status":"exact_private_v1"}')
    pending = str(tmp_path / "step_04")
    state = dict(state="observing", current=str(deployment), pending_decision=pending,
                 remote="QUEUED", verified=[{"path": "prior-review"}])
    submit = Mock(side_effect=AssertionError("The exact deployment must never be submitted again"))
    monkeypatch.setattr(controller, "submit", submit)
    return reference, deployment, pending, state, submit


def test_read_timeout_keeps_same_exact_queued_stage(queued_episode, tmp_path, monkeypatch):
    from requests.exceptions import ReadTimeout

    reference, deployment, pending, state, submit = queued_episode
    queued = dict(status="QUEUED", gpu_samples=[], inventory="inventory.json")
    observe = Mock(side_effect=[ReadTimeout("Transient status timeout"), queued])
    monkeypatch.setattr(controller, "observe", observe)

    controller.episode(tmp_path / "reference_state.json", reference, tmp_path, state)
    assert state["state"] == "waiting_for_status"
    assert state["error"]["type"] == "ReadTimeout"
    assert state["remote"] == "QUEUED"
    assert state["current"] == str(deployment)
    assert state["pending_decision"] == pending

    controller.episode(tmp_path / "reference_state.json", reference, tmp_path, state)
    assert state["state"] == "observing"
    assert state["remote"] == "QUEUED"
    assert state["error"] is None
    assert state["current"] == str(deployment)
    assert state["pending_decision"] == pending
    assert observe.call_args_list == [call(deployment), call(deployment)]
    submit.assert_not_called()


def test_unexpected_observation_error_reaches_original_guard(queued_episode, tmp_path, monkeypatch):
    reference, _, _, state, submit = queued_episode
    monkeypatch.setattr(controller, "observe", Mock(side_effect=ValueError("Broken archive")))
    before = state.copy()
    with pytest.raises(ValueError, match="Broken archive"):
        controller.episode(tmp_path / "reference_state.json", reference, tmp_path, state)
    assert state == before
    submit.assert_not_called()
