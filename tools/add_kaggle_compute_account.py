"""Add a verified compute owner to OS credentials without changing active auth.

The secret is read without echo (or through an explicit stdin pipe), never argv.
The profile registry contains metadata only. No notebook or dataset is created.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import sys

if __package__:
    from .kaggle_parallel_vision import state_lock, write_json
else:
    from kaggle_parallel_vision import state_lock, write_json


def append_compute_profile(config, owner, timestamp):
    """Pure, fail-closed metadata transformation; existing entries stay identical."""
    if not isinstance(owner, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", owner):
        raise ValueError("Invalid verified account identifier")
    result = deepcopy(config)
    entries = result["accounts"]
    if any(item["name"].lower() == owner.lower() for item in entries.values()):
        raise ValueError("Account already registered; explicit reconciliation required")
    key = str(max((int(k) for k in entries if str(k).isdigit()), default=0)+1)
    entries[key] = dict(name=owner, config_dir=owner, auth_type="token",
                        credential_store="os_keychain", role="compute", verified_at=timestamp)
    return result


def register(token, receipt):
    from kagglesdk import KaggleClient
    import kagglesdk.kaggle_http_client as http_module
    from kagglesdk.security.types.oauth_service import IntrospectTokenRequest
    from kaggle_switch.keychain import store_token, get_token

    if not isinstance(token, str) or re.fullmatch(r"KGAT_[A-Za-z0-9_]{16,240}", token) is None:
        raise ValueError("Expected a Kaggle API token")
    receipt = Path(receipt)
    if receipt.exists():
        raise FileExistsError("Preserve each registration receipt")
    old_resolver = http_module.get_access_token_from_env
    try:
        http_module.get_access_token_from_env = lambda: (None, None)
        with KaggleClient(api_token=token) as client:
            original_send = client.http_client()._session.send
            def bounded_send(*args, **kwargs):
                kwargs.setdefault("timeout", (12, 30))
                return original_send(*args, **kwargs)
            client.http_client()._session.send = bounded_send
            request = IntrospectTokenRequest()
            request.token = token
            identity = client.security.oauth_client.introspect_token(request)
            if not identity.active:
                raise ValueError("Credential is inactive")
            owner = identity.username
    finally:
        http_module.get_access_token_from_env = old_resolver
    now = datetime.now(timezone.utc).isoformat()
    base = Path(os.environ.get("APPDATA", Path.home()/"AppData/Roaming"))
    registry = base/"kagitch/accounts.json"
    with state_lock(registry):
        before_bytes = registry.read_bytes()
        before = json.loads(before_bytes.decode("utf-8-sig"))
        after = append_compute_profile(before, owner, now)
        if not store_token(owner, token) or get_token(owner) != token:
            raise RuntimeError("OS credential storage verification failed")
        write_json(registry, after)
        if json.loads(registry.read_text(encoding="utf-8-sig")) != after:
            raise RuntimeError("Profile metadata readback differs")
    result = dict(schema="isolated_verified_compute_account_registration_v1", verified_at=now,
        account=owner, profile=owner, role="compute", credential_store="os_keychain",
        verified=True, token_recorded=False, shared_credentials_switched=False,
        plaintext_token_file_written=False, existing_accounts_changed=False,
        registry_before_sha256=hashlib.sha256(before_bytes).hexdigest(),
        registry_after_sha256=hashlib.sha256(registry.read_bytes()).hexdigest(),
        registered_profiles=len(after["accounts"]), native_submissions=0)
    write_json(receipt, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token-stdin", action="store_true")
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.token_stdin:
        if sys.stdin.isatty():
            raise ValueError("Use a non-echoing stdin pipe or the default hidden prompt")
        token = sys.stdin.readline().strip()
    else:
        token = getpass.getpass("Kaggle API token (hidden): ").strip()
    try:
        print(json.dumps(register(token, args.receipt)), flush=True)
    finally:
        token = None


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # SDK exceptions can carry request data. Never serialize them or traceback.
        print(json.dumps(dict(status="account_registration_needs_review", error_type=type(exc).__name__,
                              token_recorded=False)), flush=True)
        raise SystemExit(1)
