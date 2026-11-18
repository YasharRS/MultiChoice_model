"""Routing-only RAM tests. No credentials, remote calls, packet or model runs."""
from copy import deepcopy
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import compute_profile_filtered_wang_gpu as route
from tools import monitor_compute_profile_filtered_wang as monitor


@pytest.fixture
def registration(monkeypatch):
    body = dict(schema="isolated_verified_compute_account_registration_v1", account=route.OWNER,
        profile=route.OWNER, role="compute", credential_store="os_keychain", verified=True,
        token_recorded=False, shared_credentials_switched=False, plaintext_token_file_written=False,
        existing_accounts_changed=False)
    receipt = dict(path="C:/RAM/registration.json", sha256="a"*64, bytes=123)
    monkeypatch.setattr(route, "checked", lambda pin: body)
    monkeypatch.setattr(route.profiles, "registered_profiles", lambda: {route.OWNER: dict(name=route.OWNER,
        role="compute", credential_store="os_keychain", config_dir=route.OWNER)})
    return body, receipt


@pytest.mark.parametrize("fails", [False, True])
def test_temporary_owner_extension_restores_exact_objects_after_success_or_error(registration, fails):
    _, receipt = registration
    accounts, identity = route.adaptive.ACCOUNTS, route.adaptive.account_identity
    if fails:
        with pytest.raises(RuntimeError, match="fixture"):
            with route.isolated_route(receipt):
                assert route.adaptive.ACCOUNTS[route.OWNER] == route.OWNER
                assert route.adaptive.account_identity(route.OWNER)["credential_store"] == "os_keychain"
                raise RuntimeError("fixture")
    else:
        with route.isolated_route(receipt):
            assert route.adaptive.account_identity(route.OWNER) == dict(account=route.OWNER,
                profile=route.OWNER, credential_store="os_keychain")
            with pytest.raises(ValueError):
                route.adaptive.account_identity("other_owner")
    assert route.adaptive.ACCOUNTS is accounts and route.adaptive.account_identity is identity


@pytest.mark.parametrize("field,value", [("account", "other"), ("profile", "other"), ("role", "backup"),
    ("credential_store", "isolated_account_config"), ("verified", False), ("token_recorded", True),
    ("shared_credentials_switched", True), ("plaintext_token_file_written", True), ("existing_accounts_changed", True)])
def test_registration_is_exact_and_fail_closed(registration, field, value):
    body, receipt = registration
    body[field] = value
    with pytest.raises(ValueError, match="registration required"):
        route.verified_owner(receipt)


def test_current_profile_must_still_be_compute_keychain(registration, monkeypatch):
    _, receipt = registration
    monkeypatch.setattr(route.profiles, "registered_profiles", lambda: {route.OWNER: dict(name=route.OWNER, role="backup")})
    with pytest.raises(ValueError, match="registered compute"):
        route.verified_owner(receipt)


def test_fresh_only_preparation_rejects_foreign_cache_before_work():
    with pytest.raises(ValueError, match="fresh-only"):
        route.prepare(None, None, None, None, None, route.OWNER, account_registration=None,
            input_route=None, parent_banks=["foreign_bank.json"])


@pytest.mark.parametrize("change", ["owner", "privacy", "payload"])
def test_private_input_requires_full_exact_own_readback(monkeypatch, change):
    payload = dict(remote_name="t11_wang_fit_v50_input.bin", bytes=9443221, sha256=route.CAPSULE_SHA256)
    dataset = route.OWNER+"/t11-wang-v50-"+route.CAPSULE_SHA256[:12]
    body = dict(status="verified_private_v1", plan=dict(account=route.OWNER, profile=route.OWNER, task="3class",
        dataset=dataset, credential_store="os_keychain", file=payload), readback=deepcopy(payload),
        remote=dict(dataset=dataset, version=1, is_private=True, pages=1, files=1))
    if change == "owner": body["plan"]["account"] = "foreign"
    if change == "privacy": body["remote"]["is_private"] = False
    if change == "payload": body["readback"]["sha256"] = "0"*64
    monkeypatch.setattr(route, "checked", lambda receipt: body)
    with pytest.raises(ValueError, match="fully read back"):
        route.verified_input(dict(path="RAM", sha256="a"*64, bytes=1))


@pytest.mark.parametrize("fails", [False, True])
def test_monitor_restores_all_sealed_functions_on_return_and_raise(monkeypatch, fails):
    names = ("load_plan", "bindings", "execute", "process_job")
    originals = {n: getattr(monitor.base, n) for n in names}
    def invoke():
        assert monitor.base.load_plan is monitor.load_plan
        assert monitor.base.bindings is monitor.bindings
        assert monitor.base.execute is monitor.execute
        if fails: raise ValueError("mock monitor")
    monkeypatch.setattr(monitor.base, "main", invoke)
    if fails:
        with pytest.raises(ValueError, match="mock monitor"): monitor.main()
    else: monitor.main()
    assert all(getattr(monitor.base, n) is originals[n] for n in names)


def test_only_local_numerical_children_use_existing_shared_slots(monkeypatch):
    calls = []
    @contextmanager
    def slot(factory, root):
        calls.append(("enter", Path(root).name)); yield; calls.append(("leave", Path(root).name))
    monkeypatch.setattr(monitor.core, "numerical_slot", slot)
    monkeypatch.setattr(monitor, "_original_execute", lambda *a, **k: calls.append(("execute", str(a[0][2]))))
    monitor.execute(["python", "-B", "adaptive_filtered_wang_gpu.py"], "cwd", "log", timeout=30)
    assert [x[0] for x in calls] == ["enter", "execute", "leave"]
    calls.clear()
    monitor.execute(["python", "-B", "-m", "tools.deploy_wang_accuracy_dt", "observe"], "cwd", "log", timeout=30)
    assert [x[0] for x in calls] == ["execute"]


def test_frozen_sources_and_existing_worker_collector_are_unchanged():
    route.verify_sources()
    assert route.OWNER not in route.adaptive.ACCOUNTS
    assert route.adaptive.ACCOUNTS["hmohammadi03"] == "hmohammadi03"
    source = monitor.process_job_function()
    assert source.__name__ == "process_job"


def test_exact_valid_private_input_is_accepted_without_remote_or_credential_calls(monkeypatch):
    payload = dict(remote_name="t11_wang_fit_v50_input.bin", bytes=9443221, sha256=route.CAPSULE_SHA256)
    dataset = route.OWNER+"/t11-wang-v50-"+route.CAPSULE_SHA256[:12]
    body = dict(status="verified_private_v1", plan=dict(account=route.OWNER, profile=route.OWNER, task="3class",
        dataset=dataset, credential_store="os_keychain", file=payload), readback=deepcopy(payload),
        remote=dict(dataset=dataset, version=1, is_private=True, pages=1, files=1))
    receipt = dict(path="C:/RAM/input.json", sha256="b"*64, bytes=99)
    monkeypatch.setattr(route, "checked", lambda pin: body)
    assert route.verified_input(receipt) is receipt


def test_routing_preparation_uses_unchanged_native_request_and_seals_monitor_proof(monkeypatch):
    docs, writes = {}, {}
    envelope = dict(task="3class", kind="focused_R1_step", native_request=dict(trials=[dict(repeat_ids=[0])]*2))
    doc = dict(parents=[], job=dict(credential_store="os_keychain", kernel_slug=route.OWNER+"/new"),
        source_fingerprint="s"*64, request_content_sha256="n"*64)
    result = dict(deployment=dict(path="C:/RAM/new/deployment.json", sha256="d"*64),
        execution_binding=dict(cached_data_batches=0))
    docs["C:/RAM/next.json"] = envelope
    docs["C:/RAM/new/deployment.json"] = doc
    monkeypatch.setattr(Path, "read_text", lambda p, **kw: json.dumps(docs[str(p).replace('\\', '/')]))
    monkeypatch.setattr(Path, "exists", lambda p: False)
    monkeypatch.setattr(route, "verified_owner", lambda v: dict(path="registration", sha256="r"*64, bytes=1))
    monkeypatch.setattr(route, "verified_input", lambda v: dict(path="input", sha256="i"*64, bytes=1))
    monkeypatch.setattr(route, "pin", lambda p: dict(path=str(p), sha256="p"*64, bytes=1))
    @contextmanager
    def routed(registration): yield
    monkeypatch.setattr(route, "isolated_route", routed)
    calls = []
    def prepare(*args, **kwargs):
        calls.append((args, kwargs)); return result
    monkeypatch.setattr(route.adaptive, "prepare", prepare)
    monkeypatch.setattr(route.profiles, "write_json", lambda p, d: writes.update({str(p): d}))
    returned = route.prepare("base", "prepared", "C:/RAM/next.json", "history", "out", route.OWNER,
        account_registration="registration", input_route="input")
    assert calls[0][0][2] == "C:/RAM/next.json" and calls[0][1]["parent_banks"] == ()
    assert returned["execution_binding"]["cached_data_batches"] == 0
    proof = next(iter(writes.values()))
    assert proof["request_content_sha256"] == doc["request_content_sha256"]
    assert proof["remote_submissions"] == 0 and proof["foreign_parent_cache_attached"] is False


@pytest.mark.parametrize("change", ["R3", "wrong_task", "wrong_request_hash", "candidate_circuit"])
def test_monitor_intake_rechecks_physical_R1_shape_and_canonical_hash(monkeypatch, change):
    import hashlib
    request = dict(schema="wang_accuracy_dt_native_requests_v1", task="3class", phase="all", trials=[
        dict(id="reference-zero", parameters={"theta": "original"}, repeat_ids=[0], threshold_hz=25., thresholds_hz=[25.]),
        dict(id="candidate", parameters={"theta": "original"}, repeat_ids=[0], threshold_hz=25., thresholds_hz=[25.])])
    if change == "R3":
        for t in request["trials"]: t["repeat_ids"] = [0,1,2]
    if change == "wrong_task": request["task"] = "4class"
    if change == "candidate_circuit": request["trials"][1]["parameters"] = {"theta": "changed"}
    digest = hashlib.sha256(route.adaptive.encoded(request)).hexdigest()
    doc = dict(task="3class", request=request, request_content_sha256=("0"*64 if change=="wrong_request_hash" else digest))
    monkeypatch.setattr(route, "checked", lambda receipt: {})
    with pytest.raises(ValueError, match="fixed-circuit R1 request"):
        route.validate_route(doc, dict(path="C:/RAM/route.json", sha256="a"*64, bytes=1))
