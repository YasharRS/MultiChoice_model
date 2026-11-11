"""Local mock coverage for the six-owner smoke round."""
from contextlib import contextmanager
import json
import sys
from threading import Barrier
from types import SimpleNamespace

import pytest

from tools import kaggle_oauth_smoke as smoke


ACCOUNTS = tuple(f"operator-{i}" for i in range(6))
MEASURED_AT = "2026-11-11T09:00:00+00:00"
SUMMARY = json.dumps({"status": "passed", "measured_at_utc": MEASURED_AT,
                      "devices": [{"index": 0, "name": "Tesla T4", "checksum": 1240}]}).encode()


def finish(round_):
    round_._worker.join(timeout=8)
    assert not round_._worker.is_alive()
    return round_.snapshot()


@pytest.fixture
def remote(tmp_path, monkeypatch):
    """Emulate only remote IO; the durable state and concurrency are real."""
    data = SimpleNamespace(saves={}, hidden=set(), timeouts=set(), auth_failure=set(), invalid_proof=set(),
                           proofs=[], barrier=Barrier(6))

    def preflight(client, job):
        assert client.owner == job["account"]
        assert job["kernel_slug"].startswith(client.owner + "/")
        return None

    def check_version(client, ref, fingerprint):
        assert ref.startswith(client.owner + "/")
        if ref not in data.saves or client.owner in data.hidden:
            raise LookupError("The version is not visible")
        assert smoke.notebook_fingerprint(data.saves[ref].text) == fingerprint

    def check_status(client, job, version):
        assert job["kernel_slug"].startswith(client.owner + "/")
        assert version == 1
        return {"status": "COMPLETE", "checked_at": MEASURED_AT}

    def proof(client, ref, _fetch):
        assert ref.startswith(client.owner + "/")
        data.proofs.append(ref)
        if client.owner in data.invalid_proof:
            return b'{"status":"passed","devices":[]}'
        return SUMMARY

    def save_request(ref, title, source):
        return SimpleNamespace(ref=ref, title=title, text=source)

    def access(owner):
        if owner in data.auth_failure:
            raise RuntimeError("invalid authorization")
        return "test-secret-for-" + owner

    @contextmanager
    def client(owner, token):
        assert token == access(owner)

        def save(request):
            assert request.ref.startswith(owner + "/")
            run_id = request.ref.split("/")[1]
            state = json.loads((tmp_path / run_id / "round.json").read_text(encoding="utf-8"))
            row = next(row for row in state["runs"] if row["owner"] == owner)
            assert row["status"] == "SAVE_INTENT" and row["attempted_at"]
            assert request.ref not in data.saves
            data.saves[request.ref] = request
            data.barrier.wait(timeout=5)
            if owner in data.timeouts:
                raise TimeoutError("response was lost")
            return SimpleNamespace(ref=request.ref, version_number=1, error="", invalid_dataset_sources=[],
                                   invalid_kernel_sources=[], invalid_competition_sources=[], invalid_model_sources=[])

        yield SimpleNamespace(owner=owner, kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(save_kernel=save)))

    monkeypatch.setattr(smoke, "get_existing", preflight)
    monkeypatch.setattr(smoke, "verify_version", check_version)
    monkeypatch.setattr(smoke, "status_request", check_status)
    monkeypatch.setattr(smoke, "summary_bytes", proof)
    monkeypatch.setattr(smoke, "save_request", save_request)
    data.round = lambda: smoke.OAuthSmoke(tmp_path, ACCOUNTS, access, client=client)
    return data


def test_submits_six_owner_bound_requests_concurrently_and_retains_verified_cuda_outputs(tmp_path, remote):
    round_ = remote.round()
    assert round_.snapshot() is None
    round_.start()
    snapshot = finish(round_)
    assert snapshot["phase"] == "finished"
    assert len(remote.saves) == len(remote.proofs) == 6
    for row in snapshot["runs"]:
        assert row["status"] == "COMPLETE" and row["version"] == 1
        assert row["cuda_verified"] and row["devices"] == ["Tesla T4"]
        artifact = tmp_path / snapshot["id"] / f"{row['owner']}-summary.json"
        assert row["artifact_sha256"] == smoke.digest(artifact.read_bytes())
    ledger = (tmp_path / snapshot["id"] / "round.json").read_text(encoding="utf-8")
    assert "test-secret" not in ledger


def test_failed_preflight_for_one_owner_blocks_all_remote_saves(remote):
    remote.auth_failure.add(ACCOUNTS[2])
    round_ = remote.round()
    round_.start()
    snapshot = finish(round_)
    assert snapshot["phase"] == "preflight_failed"
    assert {row["status"] for row in snapshot["runs"]} == {"NOT_SUBMITTED"}
    assert remote.saves == {}


def test_lost_save_response_reconciles_after_restart_without_resubmitting(remote):
    owner = ACCOUNTS[0]
    remote.timeouts.add(owner)
    remote.hidden.add(owner)
    round_ = remote.round()
    round_.start()
    snapshot = finish(round_)
    assert snapshot["phase"] == "ambiguous"
    assert snapshot["runs"][0]["status"] == "AMBIGUOUS"
    assert snapshot["runs"][0]["version"] is None
    restarted = remote.round()
    with pytest.raises(RuntimeError, match="existing smoke round"):
        restarted.start()
    remote.hidden.clear()
    restarted.refresh()
    recovered = finish(restarted)
    assert recovered["id"] == snapshot["id"] and recovered["phase"] == "finished"
    assert recovered["runs"][0]["cuda_verified"]
    assert len(remote.saves) == 6


def test_complete_status_without_valid_cuda_proof_is_not_a_pass(remote):
    remote.invalid_proof.add(ACCOUNTS[3])
    round_ = remote.round()
    round_.start()
    row = finish(round_)["runs"][3]
    assert row["status"] == "COMPLETE" and row["check_status"] == "proof_invalid"
    assert not row["cuda_verified"] and "artifact_sha256" not in row


def test_unexpected_output_hosts_are_rejected_before_any_network(monkeypatch):
    @contextmanager
    def session():
        yield SimpleNamespace(get=lambda *a, **kw: pytest.fail("No request expected"))

    monkeypatch.setitem(sys.modules, "requests", SimpleNamespace(Session=session))
    for url in ("http://www.kaggle.com/path", "https://local.example/path", "https://www.kaggle.com@local.example/path"):
        with pytest.raises(ValueError, match="artifact URL"):
            smoke.download_summary(url)
