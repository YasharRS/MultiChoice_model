import json

import pytest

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
