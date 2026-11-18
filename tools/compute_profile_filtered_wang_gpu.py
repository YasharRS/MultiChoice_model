"""Routing-only preparation for the verified new K3 compute owner.

Pass the standard adaptive preparation arguments plus --account-registration and
--input-route. The worker, native collector and numerical request are unchanged.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER = "yasharkhiabanian"
FROZEN = {
    "adaptive_filtered_wang_gpu.py": "5209bdd595d9fc010f698d89a4dcf0734cead8c40299a565c173addaaa41482a",
    "monitor_adaptive_filtered_wang.py": "16108493c8e5c4b5a32100a12bc9919ba8485980b3857753a1d9919a18c8c135",
    "kaggle_parallel_vision.py": "90ef8ed46ca354a4fd9434f85fbc2cc0747fe44e097f6672c0fdccab8cc04435",
    "monitor_intrinsic_filtered_wang.py": "59af8c594b6cf34d826ade9691fa9026e0c69764bc04a2bc97e946ef10223e3c",
}
CAPSULE_SHA256 = "ea1d9ea97b32b33866ea390dacff4f4c0f91a06eaf71982e968cae21e5836b7d"
ROUTE_SCHEMA = "verified_compute_owner_filtered_wang_route_v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pin(path):
    path = Path(path).resolve()
    payload = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload))


def checked(receipt):
    require(pin(receipt["path"]) == receipt, "Compute routing evidence changed")
    return json.loads(Path(receipt["path"]).read_text(encoding="utf-8-sig"))


def verify_sources():
    for name, expected in FROZEN.items():
        require(pin(ROOT/"tools"/name)["sha256"] == expected, "Frozen routing dependency changed: "+name)


def _load(name):
    spec = importlib.util.spec_from_file_location("_compute_owner_"+name.removesuffix(".py"), ROOT/"tools"/name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verify_sources()
adaptive = _load("adaptive_filtered_wang_gpu.py")
profiles = _load("kaggle_parallel_vision.py")  # No shared tools import/auth initialization.


def verified_owner(registration):
    receipt = pin(registration) if isinstance(registration, (str, Path)) else registration
    body = checked(receipt)
    require(body.get("schema") == "isolated_verified_compute_account_registration_v1"
            and body.get("account") == body.get("profile") == OWNER
            and body.get("verified") is True and body.get("role") == "compute"
            and body.get("credential_store") == "os_keychain"
            and all(body.get(k) is False for k in ("token_recorded", "shared_credentials_switched", "plaintext_token_file_written", "existing_accounts_changed")),
            "Exact verified isolated compute-owner registration required")
    current = profiles.registered_profiles().get(OWNER, {})
    require(current.get("name") == OWNER and current.get("role") == "compute"
            and current.get("credential_store") == "os_keychain" and current.get("config_dir") == OWNER,
            "The new owner must remain an isolated registered compute profile")
    return receipt


def verified_input(input_route):
    receipt = pin(input_route) if isinstance(input_route, (str, Path)) else input_route
    body = checked(receipt)
    plan = body.get("plan", {})
    payload = dict(remote_name="t11_wang_fit_v50_input.bin", bytes=9443221, sha256=CAPSULE_SHA256)
    dataset = OWNER+"/t11-wang-v50-"+CAPSULE_SHA256[:12]
    require(body.get("status") == "verified_private_v1" and plan.get("account") == plan.get("profile") == OWNER
            and plan.get("task") == "3class" and plan.get("dataset") == dataset
            and plan.get("credential_store") == "os_keychain" and plan.get("file") == payload
            and body.get("readback") == payload
            and body.get("remote") == dict(dataset=dataset, version=1, is_private=True, pages=1, files=1),
            "The exact same-owner private K3 v50 input must be fully read back first")
    return receipt


@contextmanager
def isolated_route(registration):
    verify_sources()
    verified_owner(registration)
    previous_accounts, previous_identity = adaptive.ACCOUNTS, adaptive.account_identity
    def identity(account):
        require(account == OWNER, "This adapter only authorizes the verified new owner")
        return dict(account=OWNER, profile=OWNER, credential_store="os_keychain")
    try:
        adaptive.ACCOUNTS = dict(previous_accounts, **{OWNER: OWNER})
        adaptive.account_identity = identity
        yield
    finally:
        adaptive.ACCOUNTS, adaptive.account_identity = previous_accounts, previous_identity


def prepare(base_repo, prepared, next_request, history, output, account, *, account_registration,
            input_route, parent_banks=(), active_deployments=()):
    require(account == OWNER and not parent_banks, "New-owner K3 study is fresh-only; no foreign parent/cache attachment")
    registration, input_pin = verified_owner(account_registration), verified_input(input_route)
    envelope = json.loads(Path(next_request).read_text(encoding="utf-8-sig"))
    require(envelope.get("task") == "3class" and envelope.get("kind") == "focused_R1_step"
            and all(t.get("repeat_ids") == [0] for t in envelope["native_request"]["trials"]),
            "Only the standard full K3 class-strength R1 request is authorized")
    with isolated_route(registration):
        result = adaptive.prepare(base_repo, prepared, next_request, history, output, account,
            parent_banks=(), active_deployments=active_deployments)
    path = Path(result["deployment"]["path"]).parent/"compute_owner_route.json"
    require(not path.exists(), "Preserve immutable owner-routing evidence")
    doc = json.loads(Path(result["deployment"]["path"]).read_text())
    require(doc["parents"] == [] and doc["job"]["credential_store"] == "os_keychain"
            and result["execution_binding"]["cached_data_batches"] == 0,
            "Fresh same-owner routing must not restore a foreign cache")
    proof = dict(schema=ROUTE_SCHEMA, account=OWNER, account_registration=registration, input_route=input_pin,
        ref=doc["job"]["kernel_slug"], source_fingerprint=doc["source_fingerprint"],
        request_content_sha256=doc["request_content_sha256"], owner_route_source=pin(__file__),
        dependencies={name: pin(ROOT/"tools"/name) for name in FROZEN},
        monitor_source=pin(ROOT/"tools/monitor_compute_profile_filtered_wang.py"),
        original_native_and_worker_sources_unchanged=True, credential_store="os_keychain",
        private_input_verified=True, foreign_parent_cache_attached=False, remote_submissions=0,
        target_values_uploaded=False, raw_human_uploaded=False, accepted=False)
    profiles.write_json(path, proof)
    return dict(result, compute_owner_route=pin(path))


def validate_route(doc, receipt):
    proof = checked(receipt)
    request = doc.get("request", {})
    trials = request.get("trials", [])
    require(doc.get("task") == request.get("task") == "3class"
            and request.get("schema") == "wang_accuracy_dt_native_requests_v1" and request.get("phase") == "all"
            and len(trials) == 2 and trials[0].get("id") == "reference-zero"
            and len({trial.get("id") for trial in trials}) == 2
            and all(trial.get("repeat_ids") == [0] and trial.get("threshold_hz") == 25.
                    and trial.get("thresholds_hz") == [25.]
                    and trial.get("parameters") == trials[0].get("parameters") for trial in trials)
            and hashlib.sha256(adaptive.encoded(request)).hexdigest() == doc.get("request_content_sha256"),
            "New-owner monitoring requires the exact full K3 two-arm fixed-circuit R1 request")
    require(proof.get("schema") == ROUTE_SCHEMA and proof.get("account") == doc["job"]["account"] == OWNER
            and doc["job"].get("credential_store") == "os_keychain" and doc.get("parents") == []
            and proof.get("ref") == doc["job"]["kernel_slug"]
            and proof.get("source_fingerprint") == doc["source_fingerprint"]
            and proof.get("request_content_sha256") == doc["request_content_sha256"]
            and proof.get("foreign_parent_cache_attached") is False and proof.get("accepted") is False,
            "Submitted deployment differs from its verified new-owner route")
    verified_owner(proof["account_registration"])
    verified_input(proof["input_route"])
    require(proof["owner_route_source"] == pin(__file__)
            and proof["monitor_source"] == pin(ROOT/"tools/monitor_compute_profile_filtered_wang.py")
            and proof["dependencies"] == {name: pin(ROOT/"tools"/name) for name in FROZEN},
            "Exact reviewed owner-route/monitor dependencies required")
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-repo", "prepared", "next-request", "history", "output", "account-registration", "input-route"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--account", choices=(OWNER,), default=OWNER)
    parser.add_argument("--active-deployment", action="append", type=Path, default=[])
    args = parser.parse_args()
    print(json.dumps(prepare(args.base_repo, args.prepared, args.next_request, args.history, args.output,
        args.account, account_registration=args.account_registration, input_route=args.input_route,
        active_deployments=args.active_deployment)))


if __name__ == "__main__":
    main()
