"""Exercise the terminal-backup boundary without launching scientific work."""
from copy import deepcopy
import json

import pytest

from tools.finalize_shared_rank_one_wang import pin, terminal_inventory


def documents(tmp_path):
    deployment = tmp_path / "deployment.json"
    deployment.write_text(json.dumps(dict(job=dict(kernel_slug="test/head-study"))), encoding="utf-8")
    inventory = tmp_path / "terminal_inventory.json"
    inventory.write_text(json.dumps(dict(ref="test/head-study", version_number=1, session_status="COMPLETE",
        backup_complete=True, listing_stale=False, status="backed_up", available_files=330, downloaded_files=330)),
        encoding="utf-8")
    state = dict(schema="shared_K3_connector_backup_observer_v1", deployment=pin(deployment),
        ref="test/head-study", version=1, status="terminal_backup_ready_for_independent_review",
        task_status="COMPLETE", backup_complete=True, terminal_inventory=pin(inventory))
    return deployment, inventory, state


def test_running_output_cannot_start_collection(tmp_path):
    deployment, _, state = documents(tmp_path)
    state.update(status="observing", task_status="RUNNING", backup_complete=False)
    assert terminal_inventory(state, deployment) is None


def test_complete_original_inventory_receipt_is_returned(tmp_path):
    deployment, _, state = documents(tmp_path)
    assert terminal_inventory(state, deployment) == state["terminal_inventory"]


@pytest.mark.parametrize("change", [
    dict(ref="test/another-study"), dict(version=True), dict(task_status="ERROR"), dict(backup_complete=False),
])
def test_foreign_or_failed_observer_is_rejected(tmp_path, change):
    deployment, _, state = documents(tmp_path)
    state.update(change)
    with pytest.raises(ValueError):
        terminal_inventory(state, deployment)


@pytest.mark.parametrize("change", [
    dict(version_number=2), dict(listing_stale=True), dict(available_files=331),
    dict(available_files=0, downloaded_files=0), dict(backup_complete=False),
])
def test_incomplete_inventory_cannot_become_scientific_input(tmp_path, change):
    deployment, inventory, state = documents(tmp_path)
    value = json.loads(inventory.read_text(encoding="utf-8"))
    value.update(change)
    inventory.write_text(json.dumps(value), encoding="utf-8")
    state["terminal_inventory"] = pin(inventory)
    with pytest.raises(ValueError):
        terminal_inventory(state, deployment)


def test_changed_inventory_bytes_are_rejected(tmp_path):
    deployment, inventory, state = documents(tmp_path)
    inventory.write_text(inventory.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError):
        terminal_inventory(state, deployment)
