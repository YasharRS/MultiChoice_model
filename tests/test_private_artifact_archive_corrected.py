"""RAM-only control-flow tests: no real API, source payload, upload or deletion."""
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import PurePosixPath
import sys
from types import SimpleNamespace

import pytest

from tools import private_artifact_archive_corrected as corrected


NOW = datetime(2026, 11, 18, tzinfo=timezone.utc)


def recovery():
    value = dict(dataset="yasharrs/closed-neural-example", account="yasharrs", profile="yasharrs",
                 version=1, is_private=True, files=[dict(local_path="/neural.zip", sha256="a"*64, bytes=3)],
                 remote_index=dict(remote_name="archive_index.json", sha256="b"*64, bytes=12))
    old = dict(plan=dict(path="/out/old-plan.json", sha256="c"*64), dataset=value["dataset"],
               is_private=True, creation_requested=True)
    prior_pin = dict(path="/out/old-upload.json", sha256="d"*64)
    proof = dict(schema=corrected.ABSENCE_SCHEMA, dataset=value["dataset"], version_required=1,
                 plan=old["plan"], journal=prior_pin, checked_at=NOW.isoformat(),
                 exact_get=dict(status="unavailable", http_status=403),
                 authenticated_MY_dataset_listing=dict(fully_paginated=True, pages=2, exact_target_matches=[]),
                 remote_mutations=0, payload_uploads=0, local_deletions=0)
    return value, dict(path="/out/new-plan.json", sha256="e"*64), deepcopy(value), old, prior_pin, proof


def test_title_is_deterministic_and_bounded_independent_of_long_plan_filename():
    value = recovery()[0]
    title = corrected.bounded_title(value)
    assert len(title) == 35 and title == corrected.bounded_title(value)
    assert title != corrected.bounded_title(dict(value, dataset="yasharrs/another-neural-example"))
    old_title = "Private neural archive " + "private_closed_neural_archive_01_plan"[-35:]
    assert len(old_title) == 58  # Reproduces the demonstrated rejected request defect.


@pytest.mark.parametrize("dataset", ["", "foreign", "https://server/secret", "A/valid-dataset"])
def test_invalid_dataset_rejected_before_title_creation(dataset):
    with pytest.raises(ValueError):
        corrected.bounded_title(dict(dataset=dataset))


def test_safe_error_keeps_rejection_but_never_credentials_or_signed_urls():
    raw = ('Title too long https://storage.test/x?signature=secret KGAT_' + 'a'*32
           + ' token=private password: hidden api_key="anothersecret"')
    error = corrected.safe_creation_error(raw)
    rendered = json.dumps(error)
    assert "Title too long" in error["message"]
    assert all(x not in rendered for x in ["https://", "signature=secret", "KGAT_", "private", "hidden", "anothersecret"])
    assert error["content_sha256"] == hashlib.sha256(raw.encode()).hexdigest()
    assert error["raw_error_saved"] is False


def test_pinned_absence_proof_allows_only_the_same_payload_in_a_fresh_plan():
    corrected.validate_recovery_record(*recovery(), clock=NOW)


@pytest.mark.parametrize("mutation", [
    lambda a: a[-1].update(schema="unknown"),
    lambda a: a[-1].update(dataset="otherowner/another-dataset"),
    lambda a: a[-1].update(journal=dict(path="wrong", sha256="d"*64)),
    lambda a: a[-1].update(exact_get=dict(status="unavailable", http_status=403), authenticated_MY_dataset_listing={}),
    lambda a: a[-1]["authenticated_MY_dataset_listing"].update(fully_paginated=False),
    lambda a: a[-1]["authenticated_MY_dataset_listing"].update(exact_target_matches=[{"ref": "exists"}]),
    lambda a: a[-1].update(remote_mutations=1),
    lambda a: a[-1].update(checked_at=(NOW-timedelta(seconds=601)).isoformat()),
    lambda a: a[-1].update(checked_at=(NOW+timedelta(seconds=1)).isoformat()),
    lambda a: a[1].update(path=a[3]["plan"]["path"]),
    lambda a: a[2].update(files=[]),
    lambda a: a[2].update(is_private=False),
    lambda a: a[2]["remote_index"].update(sha256="f"*64),
])
def test_ambiguous_or_stale_or_unbound_recovery_fails_closed(mutation):
    args = list(recovery())
    mutation(args)
    with pytest.raises(ValueError):
        corrected.validate_recovery_record(*args, clock=NOW)


def memory_upload(monkeypatch, *, create_error="", present=False, repeat_token=False, prior=None):
    """Run the actual checked frozen upload function against a tiny RAM backend."""
    state, calls = {}, []

    class MemoryPath(PurePosixPath):
        def resolve(self): return self
        def exists(self): return str(self) in state
        def stat(self): return SimpleNamespace(st_mtime=1)

    # Lazy SDK imports in the inherited function are replaced without installing
    # or authenticating anything in the numerical runtime.
    blob_module = SimpleNamespace(ApiStartBlobUploadRequest=SimpleNamespace,
                                  ApiBlobType=SimpleNamespace(DATASET="dataset"))
    enum_module = SimpleNamespace(DatasetSelectionGroup=SimpleNamespace(DATASET_SELECTION_GROUP_MY="my"))
    monkeypatch.setitem(sys.modules, "kagglesdk.blobs.types.blob_api_service", blob_module)
    monkeypatch.setitem(sys.modules, "kagglesdk.datasets.types.dataset_enums", enum_module)
    monkeypatch.setitem(sys.modules, "requests", SimpleNamespace(put=lambda *a, **k: None))
    value = recovery()[0]
    rows = [dict(local_path="/payload", bytes=3, remote_name="payload-test.bin", sha256="a"*64)]
    api = SimpleNamespace()

    def remote_inventory(*args):
        calls.append("inventory")
        if present: return dict(version=1, is_private=True)
        error = RuntimeError("not found")
        error.response = SimpleNamespace(status_code=403)
        raise error

    def listing(query):
        calls.append("owner-list")
        return SimpleNamespace(datasets=[], next_page_token="next" if repeat_token else None)

    def start_blob(request):
        calls.append("blob")
        return SimpleNamespace(create_url="https://storage.test/?token=secret", token="unpersisted-token")

    def create(request):
        calls.append(("create", request))
        return SimpleNamespace(error=create_error)

    api.list_datasets, api.create_dataset = listing, create
    client = SimpleNamespace(datasets=SimpleNamespace(dataset_api_client=api),
                             blobs=SimpleNamespace(blob_api_client=SimpleNamespace(start_blob_upload=start_blob)))
    fn = corrected.upload_callable(dict(test_only=True))
    fn.__globals__.update(Path=MemoryPath, validate_plan=lambda _: (value, rows),
        state_lock=lambda _: nullcontext(), read=lambda p: deepcopy(state[str(p)]),
        write_json=lambda p, v: state.__setitem__(str(p), deepcopy(v)),
        bind=lambda p: dict(path=str(p), sha256="a"*64), sha=lambda _: "a"*64,
        sdk_types=lambda: {"ApiListDatasetsRequest": SimpleNamespace,
                           "ApiDatasetNewFile": SimpleNamespace, "ApiCreateDatasetRequest": SimpleNamespace},
        account_client=lambda _: nullcontext(client), remote_inventory=remote_inventory,
        transfer_resumable_blob=lambda *args, **kw: (calls.append("transfer"), kw["on_progress"](3)))
    if prior is not None: state["/journal.json"] = prior
    return fn, state, calls, value


def test_title_checked_before_any_remote_call_or_transfer(monkeypatch):
    fn, state, calls, _ = memory_upload(monkeypatch)
    fn.__globals__["_bounded_title"] = lambda _: (_ for _ in ()).throw(ValueError("bad title"))
    with pytest.raises(ValueError, match="bad title"): fn("/plan.json", "/journal.json")
    assert calls == [] and state == {}


def test_real_upload_adapter_preserves_private_inventory_and_transfer_contract(monkeypatch):
    fn, state, calls, _ = memory_upload(monkeypatch)
    result = fn("/plan.json", "/journal.json")
    requests = [v[1] for v in calls if isinstance(v, tuple) and v[0] == "create"]
    assert len(requests) == 1
    request = requests[0]
    assert result["status"] == "creation_returned_needs_fresh_verify"
    assert request.is_private is True and request.license_name == "other"
    assert request.title == result["dataset_title"] and len(request.title) == 35
    assert calls[:4] == ["inventory", "owner-list", "blob", "transfer"]
    assert result["creation_requested"] is True
    assert "secret" not in json.dumps(state) and "unpersisted-token" not in json.dumps(state)


def test_explicit_server_rejection_is_safely_preserved_and_does_not_retry(monkeypatch):
    fn, state, calls, _ = memory_upload(monkeypatch, create_error="Title invalid https://x/?token=secret")
    with pytest.raises(ValueError, match="explicitly rejected"): fn("/plan.json", "/journal.json")
    journal = state["/journal.json"]
    assert journal["status"] == "creation_rejected" and journal["creation_rejected"] is True
    assert journal["creation_requested"] is True and journal["creation_result_received"] is True
    assert "Title invalid" in journal["creation_error"]["message"]
    assert "secret" not in json.dumps(journal) and "https://" not in json.dumps(journal)
    assert sum(isinstance(v, tuple) and v[0] == "create" for v in calls) == 1


def test_existing_exact_private_inventory_returns_without_blob_or_creation(monkeypatch):
    fn, state, calls, _ = memory_upload(monkeypatch, present=True)
    result = fn("/plan.json", "/journal.json")
    assert result["status"] == "existing_private_v1_inventory_matches_needs_fresh_verify"
    assert calls == ["inventory"]


def test_repeated_owner_pagination_and_prior_ambiguous_create_never_upload(monkeypatch):
    fn, state, calls, _ = memory_upload(monkeypatch, repeat_token=True)
    with pytest.raises(ValueError, match="Repeated"): fn("/plan.json", "/journal.json")
    assert "blob" not in calls
    old = dict(plan=dict(path="/plan.json", sha256="a"*64), creation_requested=True)
    fn, state, calls, _ = memory_upload(monkeypatch, prior=old)
    with pytest.raises(ValueError, match="Ambiguous"): fn("/plan.json", "/journal.json")
    assert "blob" not in calls


def test_changed_frozen_library_refuses_adapter_before_remote_access(monkeypatch):
    monkeypatch.setattr(corrected.frozen, "sha", lambda _: "0"*64)
    with pytest.raises(ValueError, match="Frozen archive library changed"):
        corrected.upload_callable({})


def memory_wrapper(monkeypatch):
    state, attempts = {}, []

    class MemoryPath(PurePosixPath):
        def resolve(self): return self
        def exists(self): return str(self) in state
        def glob(self, pattern):
            return [MemoryPath(p) for p in state if MemoryPath(p).parent == self and p.endswith(".json")]

    value, new_pin, old_plan, old, prior_pin, proof = recovery()
    proof["checked_at"] = datetime.now(timezone.utc).isoformat()
    state.update({new_pin["path"]: value, old["plan"]["path"]: old_plan,
                  prior_pin["path"]: old, "/out/proof.json": proof,
                  "/out/other-metadata.json": [1, 2]})
    pins = {new_pin["path"]: new_pin, old["plan"]["path"]: old["plan"], prior_pin["path"]: prior_pin}
    monkeypatch.setattr(corrected, "Path", MemoryPath)
    monkeypatch.setattr(corrected.frozen, "state_lock", lambda _: nullcontext())
    monkeypatch.setattr(corrected.frozen, "read", lambda p: deepcopy(state[str(p)]))
    monkeypatch.setattr(corrected.frozen, "bind", lambda p: deepcopy(pins.get(str(p), dict(path=str(p), sha256="f"*64))))
    monkeypatch.setattr(corrected.frozen, "validate_plan", lambda _: (value, []))

    def adapted(context):
        attempts.append(context)
        return lambda *args: dict(status="mock-only-no-remote")

    monkeypatch.setattr(corrected, "upload_callable", adapted)
    return state, attempts


def test_wrapper_refuses_reusing_any_existing_journal_before_remote_work(monkeypatch):
    state, attempts = memory_wrapper(monkeypatch)
    with pytest.raises(ValueError, match="fresh corrective attempt"):
        corrected.upload("/out/new-plan.json", "/out/old-upload.json")
    assert attempts == []


def test_wrapper_never_ignores_an_unreconciled_sibling_creation_intent(monkeypatch):
    state, attempts = memory_wrapper(monkeypatch)
    with pytest.raises(ValueError, match="Every prior creation intent"):
        corrected.upload("/out/new-plan.json", "/out/new-upload.json")
    assert attempts == []


def test_wrapper_binds_fresh_recovery_and_keeps_prior_bytes_unchanged(monkeypatch):
    state, attempts = memory_wrapper(monkeypatch)
    before = deepcopy(state)
    result = corrected.upload("/out/new-plan.json", "/out/new-upload.json",
                              prior_attempts=["/out/old-upload.json"], absence_proofs=["/out/proof.json"])
    assert result["status"] == "mock-only-no-remote" and state == before
    assert len(attempts) == 1
    assert attempts[0]["recoveries"][0]["prior_attempt"]["path"] == "/out/old-upload.json"
    assert attempts[0]["automatic_creation_retry"] is False
