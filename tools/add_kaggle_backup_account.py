"""Register a verified backup account using hidden input and Windows credentials.

This does not switch the active account, grant dataset access or submit any job.
The token is never written to the profile metadata or a plaintext token file.
"""
from __future__ import annotations

from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import re

if __package__:
    from .kaggle_parallel_vision import state_lock, write_json
else:
    from kaggle_parallel_vision import state_lock, write_json


def main():
    from kagglesdk import KaggleClient
    import kagglesdk.kaggle_http_client as http_module
    from kagglesdk.security.types.oauth_service import IntrospectTokenRequest
    from kaggle_switch.keychain import store_token, get_token

    http_module.get_access_token_from_env = lambda: (None, None)
    token = getpass.getpass("Backup Kaggle API token (hidden): ").strip()
    if not token.startswith("KGAT_"):
        raise ValueError("Expected a Kaggle API token")
    with KaggleClient(api_token=token) as client:
        raw_send = client.http_client()._session.send
        def timed_send(*args, **kwargs):
            kwargs.setdefault("timeout", (20, 60))
            return raw_send(*args, **kwargs)
        client.http_client()._session.send = timed_send
        request = IntrospectTokenRequest()
        request.token = token
        identity = client.security.oauth_client.introspect_token(request)
        if not identity.active:
            raise ValueError("The supplied credential is inactive")
        username = identity.username
        if not isinstance(username, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", username):
            raise ValueError("Unexpected Kaggle account identifier")

    base = Path(os.environ.get("APPDATA", Path.home() / "AppData/Roaming"))
    config_path = base / "kagitch/accounts.json"
    with state_lock(config_path):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        accounts = config["accounts"]
        existing = next((entry for entry in accounts.values()
                         if entry["name"].lower() == username.lower()), None)
        if existing and existing.get("credential_store") != "os_keychain":
            print(f"Credential belongs to the existing account {username}; no profile was changed.")
            return 2
        if not store_token(username, token) or get_token(username) != token:
            raise RuntimeError("OS credential storage could not be verified")
        if not existing:
            key = str(max((int(key) for key in accounts if str(key).isdigit()), default=0) + 1)
            accounts[key] = dict(name=username, config_dir=username, auth_type="token",
                                 credential_store="os_keychain", role="backup",
                                 verified_at=datetime.now(timezone.utc).isoformat())
            (Path.home() / (".kaggle-" + username)).mkdir(exist_ok=True)
            write_json(config_path, config)
    print(json.dumps(dict(account=username, profile=username, verified=True,
                          credential_store="Windows Credential Manager",
                          registered_profiles=len(accounts), backup_only=True)))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        # Introspection errors may carry request details; never display them.
        print("Account registration failed (" + type(exc).__name__ + "). No credential was printed.")
        raise SystemExit(1)
