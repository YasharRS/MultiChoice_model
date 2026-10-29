"""Cancellation is exact-version bound and never retries ambiguous mutations."""
import errno
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from tools import cancel_kaggle_vision as cancel


JOB = {"job": "4class-reference", "account": "owner", "profile": "isolated",
       "kernel_slug": "owner/frozen-reference", "notebook_sha256": "a" * 64}
STATE = {"account": "owner", "profile": "isolated", "ref": JOB["kernel_slug"],
         "version_number": 1, "kernel_id": 123, "source_fingerprint": "prepared-fingerprint"}
LINK = "https://www.kaggle.com/code/owner/frozen-reference/edit/run/456"


def remote():
    return NS(metadata=NS(ref=JOB["kernel_slug"], current_version_number=1,
                          id=123, is_private=True), blob=NS(source="reviewed source"))


@pytest.fixture
def connected(monkeypatch, tmp_path):
    latest, exact = remote(), remote()
    api = NS(get_kernel=Mock(return_value=exact),
             cancel_kernel_session=Mock(return_value=NS(error_message="")))
    client = NS(kernels=NS(kernels_api_client=api))
    statuses = Mock(side_effect=[{"status": "RUNNING"}, {"status": "CANCEL_ACKNOWLEDGED"}])
    monkeypatch.setattr(cancel, "status_request", statuses)
    monkeypatch.setattr(cancel, "_request", lambda kind: NS(kind=kind))
    monkeypatch.setattr(cancel, "prepare_job", Mock(return_value=({}, "source", "prepared-fingerprint")))
    monkeypatch.setattr(cancel, "notebook_fingerprint", lambda source:
                        "prepared-fingerprint" if source == "reviewed source" else "wrong-fingerprint")
    monkeypatch.setattr(cancel, "get_existing", Mock(return_value=latest))
    return NS(client=client, api=api, latest=latest, exact=exact, statuses=statuses,
              state=tmp_path / "deployment.json", intent=tmp_path / "cancellation_intents/4class-reference__v1.json")


@pytest.mark.parametrize("url", [LINK,
    "https://kaggle.com/code/owner/frozen-reference?scriptVersionId=456",
    LINK + "?scriptVersionId=456"])
def test_exact_owner_run_and_view_links_are_canonicalized(url):
    assert cancel.parse_session_link(url, JOB["kernel_slug"]) == {"session_id": 456, "session_url": LINK}


@pytest.mark.parametrize("url", [
    "http://www.kaggle.com/code/owner/frozen-reference/edit/run/456",
    "https://evil.example/code/owner/frozen-reference/edit/run/456",
    "https://www.kaggle.com.evil.example/code/owner/frozen-reference/edit/run/456",
    "https://user@www.kaggle.com/code/owner/frozen-reference/edit/run/456",
    "https://www.kaggle.com:443/code/owner/frozen-reference/edit/run/456",
    "https://www.kaggle.com/code/other/frozen-reference/edit/run/456",
    "https://www.kaggle.com/code/owner/other-slug/edit/run/456",
    "https://www.kaggle.com/code/owner/frozen-reference",
    "https://www.kaggle.com/code/owner/frozen-reference?scriptVersionId=456&scriptVersionId=456",
    "https://www.kaggle.com/code/owner/frozen-reference?scriptVersionId=0",
    LINK + "?scriptVersionId=457", LINK + "?token=private", LINK + "#fragment",
    LINK + "\n", "https://www.kaggle.com/code/owner/frozen-reference/edit/run/" + str(2**64),
])
def test_unsafe_ambiguous_or_unbound_links_are_refused(url):
    with pytest.raises(ValueError):
        cancel.parse_session_link(url, JOB["kernel_slug"])


def test_durable_intent_and_all_source_guards_precede_single_cancel(connected):
    def response(request):
        saved = json.loads(connected.intent.read_text())
        assert saved["phase"] == "cancel_attempted"
        assert saved["session_id"] == request.kernel_session_id == 456
        assert saved["source_fingerprint"] == STATE["source_fingerprint"]
        assert connected.api.get_kernel.call_args.args[0].version_label == "v1"
        return NS(error_message="")
    connected.api.cancel_kernel_session.side_effect = response
    result = cancel.cancel_one(JOB, STATE, connected.state, LINK, client=connected.client)
    assert result["phase"] == "terminal" and result["status"] == "CANCEL_ACKNOWLEDGED"
    connected.api.cancel_kernel_session.assert_called_once()


@pytest.mark.parametrize("change", [
    {"version_number": 2}, {"ref": "owner/other-slug"},
    {"account": "another"}, {"profile": "other-profile"},
    {"version_number": True}, {"kernel_id": True}, {"kernel_id": 0},
])
def test_deployment_assignment_mismatch_never_cancels(connected, change):
    with pytest.raises(ValueError):
        cancel.cancel_one(JOB, {**STATE, **change}, connected.state, LINK, client=connected.client)
    connected.api.cancel_kernel_session.assert_not_called()
    connected.statuses.assert_not_called()


def test_notebook_id_is_never_used_as_session_id(connected):
    with pytest.raises(ValueError, match="Notebook ID"):
        cancel.cancel_one(JOB, STATE, connected.state, LINK.replace("456", "123"), client=connected.client)
    connected.api.cancel_kernel_session.assert_not_called()


@pytest.mark.parametrize("change", ["latest_version", "latest_ref", "latest_id", "latest_private",
                                   "exact_id", "exact_source", "latest_source", "exact_version"])
def test_remote_identity_or_source_change_prevents_cancel(connected, change):
    if change == "latest_version": connected.latest.metadata.current_version_number = 2
    if change == "latest_ref": connected.latest.metadata.ref = "owner/other-slug"
    if change == "latest_id": connected.latest.metadata.id = 987
    if change == "latest_private": connected.latest.metadata.is_private = False
    if change == "exact_id": connected.exact.metadata.id = 987
    if change == "exact_source": connected.exact.blob.source = "changed"
    if change == "latest_source": connected.latest.blob.source = "changed"
    if change == "exact_version": connected.exact.metadata.current_version_number = 2
    with pytest.raises((ValueError, RuntimeError)):
        cancel.cancel_one(JOB, STATE, connected.state, LINK, client=connected.client)
    connected.api.cancel_kernel_session.assert_not_called()


def test_local_prepared_hash_validation_failure_prevents_cancel(connected, monkeypatch):
    monkeypatch.setattr(cancel, "prepare_job", Mock(side_effect=RuntimeError("Prepared notebook hash changed")))
    with pytest.raises(RuntimeError, match="hash changed"):
        cancel.cancel_one(JOB, STATE, connected.state, LINK, client=connected.client)
    connected.api.cancel_kernel_session.assert_not_called()


def test_submitted_fingerprint_must_match_reviewed_prepared_source(connected):
    with pytest.raises(ValueError, match="tracked submitted fingerprint"):
        cancel.cancel_one(JOB, {**STATE, "source_fingerprint": "other"}, connected.state, LINK, client=connected.client)
    connected.api.cancel_kernel_session.assert_not_called()


def test_terminal_versions_are_skipped_without_link_or_source_mutation(connected, monkeypatch):
    connected.statuses.side_effect = [{"status": "CANCEL_ACKNOWLEDGED"}]
    monkeypatch.setattr(cancel, "prepare_job", Mock(side_effect=AssertionError("Skip terminal source checks")))
    result = cancel.cancel_one(JOB, STATE, connected.state, client=connected.client)
    assert result["phase"] == "terminal" and result["skipped"] == "already_terminal"
    connected.api.cancel_kernel_session.assert_not_called()


def test_missing_running_link_is_recorded_without_cancel(connected):
    result = cancel.cancel_one(JOB, STATE, connected.state, client=connected.client)
    assert result["phase"] == "link_required"
    connected.api.cancel_kernel_session.assert_not_called()


def test_dry_run_verifies_every_guard_without_cancel(connected):
    result = cancel.cancel_one(JOB, STATE, connected.state, LINK, client=connected.client, dry_run=True)
    assert result["phase"] == "dry_run_validated"
    connected.api.get_kernel.assert_called_once()
    connected.api.cancel_kernel_session.assert_not_called()


def test_timeout_retains_redacted_intent_and_never_retries(connected):
    connected.statuses.side_effect = [{"status": "RUNNING"}] * 4
    connected.api.cancel_kernel_session.side_effect = TimeoutError(
        "Lost response KGAT_privatevalue https://storage.example?signature=secret")
    first = cancel.cancel_one(JOB, STATE, connected.state, LINK, client=connected.client, verify_attempts=1)
    assert first["phase"] == "outcome_unknown"
    assert "privatevalue" not in json.dumps(first) and "storage.example" not in json.dumps(first)
    second = cancel.cancel_one(JOB, STATE, connected.state, LINK, client=connected.client, verify_attempts=1)
    assert second["skipped"] == "prior_attempt_requires_reconciliation"
    assert connected.api.cancel_kernel_session.call_count == 1


def test_server_rejection_is_redacted_and_status_is_still_verified(connected):
    connected.api.cancel_kernel_session.return_value.error_message = "Bearer privatevalue rejected"
    result = cancel.cancel_one(JOB, STATE, connected.state, LINK, client=connected.client, verify_attempts=1)
    assert result["phase"] == "terminal"
    assert "privatevalue" not in json.dumps(result)
    assert result["verification"][0]["status"] == "CANCEL_ACKNOWLEDGED"


def test_atomic_write_retries_a_windows_sharing_conflict(tmp_path, monkeypatch):
    writes = Mock(side_effect=[PermissionError(errno.EACCES, "sharing conflict"), None])
    monkeypatch.setattr(cancel, "write_json", writes)
    sleeps = Mock()
    monkeypatch.setattr(cancel.time, "sleep", sleeps)
    cancel._write(tmp_path / "intent.json", {})
    assert writes.call_count == 2
    sleeps.assert_called_once_with(0.05)
