"""Read-only official CLI supplements for the local research portal.

Kernel status from the installed CLI describes the latest version. Exact-version
SDK status and worker telemetry remain separate dashboard fields.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

from tools.kaggle_parallel_vision import account_client, registered_profiles, safe_message


_IDENTITY_TTL = 120.0
_identity_times = {}
_identity_locks = {}
_cache_lock = threading.Lock()
_ROOT = Path(__file__).resolve().parents[1]

# Configure authentication before importing kaggle, whose package import calls
# authenticate(). Force every SDK client to the assigned credentials and block
# OAuth fallback, including token expiry between validation and the CLI call.
_CLI_BOOTSTRAP = r'''
import os, runpy, sys
import kagglesdk
import kagglesdk.kaggle_env as sdk_env
import kagglesdk.kaggle_http_client as sdk_http
token = os.environ.get("KAGGLE_API_TOKEN")
username, password = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
if not token and not (username and password):
    raise RuntimeError("Assigned CLI credentials are unavailable")
def assigned_token():
    return (token, "portal_explicit_environment") if token else (None, None)
kagglesdk.get_access_token_from_env = assigned_token
sdk_env.get_access_token_from_env = assigned_token
sdk_http.get_access_token_from_env = assigned_token
original_client = kagglesdk.KaggleClient
def assigned_client(*args, **kwargs):
    kwargs.update(api_token=token, username=None if token else username,
                  password=None if token else password)
    return original_client(*args, **kwargs)
kagglesdk.KaggleClient = assigned_client
def refuse_oauth(*args, **kwargs):
    raise RuntimeError("Shared OAuth credentials are disabled for portal reads")
kagglesdk.KaggleCredentials.load = refuse_oauth
sys.argv = ["kaggle", *sys.argv[1:]]
runpy.run_module("kaggle", run_name="__main__")
'''


def _now():
    return datetime.now(timezone.utc).isoformat()


def isolated_environment(account, profile):
    """Return a private child environment. Never log or serialize this mapping."""
    if not isinstance(account, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", account):
        raise ValueError("Invalid account name")
    metadata = registered_profiles().get(profile)
    if metadata is None:
        raise ValueError("Assigned account profile is not registered")
    suffix = metadata.get("config_dir")
    if not isinstance(suffix, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", suffix):
        raise ValueError("An isolated account configuration directory is required")
    directory = Path.home() / (".kaggle-" + suffix)
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError("Assigned configuration directory is unavailable")
    token_path = directory / "access_token"
    token = token_path.read_text(encoding="utf-8").strip() if token_path.is_file() else None
    if not token and metadata.get("credential_store") == "os_keychain":
        from kaggle_switch.keychain import get_token
        token = get_token(profile)
        if not token:
            raise RuntimeError("Assigned account keychain credential is unavailable")
    credentials = {}
    if token:
        credentials["KAGGLE_API_TOKEN"] = token
    else:
        legacy_path = directory / "kaggle.json"
        if not legacy_path.exists() and profile == "personal":
            legacy_path = Path.home() / ".kaggle" / "kaggle.json"
        legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
        if str(legacy.get("username", "")).lower() != account.lower() or not legacy.get("key"):
            raise ValueError("Assigned legacy credential identity differs")
        credentials.update(KAGGLE_USERNAME=legacy["username"], KAGGLE_KEY=legacy["key"])
    signature = hashlib.sha256(json.dumps(credentials, sort_keys=True).encode()).hexdigest()
    cache_key = (account.lower(), profile, str(directory.resolve()), signature)
    with _cache_lock:
        lock = _identity_locks.setdefault(cache_key, threading.Lock())
    with lock:
        checked = _identity_times.get(cache_key)
        if checked is None or not 0 <= time.monotonic() - checked < _IDENTITY_TTL:
            with account_client(dict(account=account, profile=profile), timeout=(5, 10)):
                pass
            _identity_times[cache_key] = time.monotonic()
    environment = {key: value for key, value in os.environ.items() if not key.upper().startswith("KAGGLE_")}
    environment.update(credentials, KAGGLE_CONFIG_DIR=str(directory), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    return environment


def _redact(value, environment):
    message = str(value)
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_KEY"):
        secret = environment.get(name)
        if secret:
            message = message.replace(secret, "[credential omitted]")
    return safe_message(message, max_length=1500)


def _invoke(command, account, profile, ref=None):
    if command == "status":
        if not isinstance(ref, str) or not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", ref):
            raise ValueError("A bare owner/notebook reference is required")
        if ref.split("/", 1)[0].lower() != account.lower():
            raise ValueError("Notebook owner and assigned account differ")
        arguments = ["kernels", "status", ref]
    elif command == "quota" and ref is None:
        arguments = ["quota", "--format", "json"]
    elif command == "inventory" and ref is None:
        arguments = ["kernels", "list", "--mine", "--sort-by", "dateRun", "--page-size", "10", "--csv"]
    else:
        raise ValueError("Only portal status, quota, and bounded inventory reads are allowed")
    environment = isolated_environment(account, profile)
    try:
        completed = subprocess.run(
            [sys.executable, "-B", "-c", _CLI_BOOTSTRAP, *arguments],
            cwd=_ROOT, env=environment, shell=False, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=20,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(_redact(type(exc).__name__, environment)) from None
    if completed.returncode:
        raise RuntimeError(_redact((completed.stderr or completed.stdout)[-6000:], environment))
    if len(completed.stdout) > 65536:
        raise RuntimeError("Official CLI response exceeds the portal read limit")
    return _redact(completed.stdout, environment) if command == "status" else completed.stdout


def read_status(job):
    """Read a submitted ref's latest CLI status, never claim exact-version status."""
    result = dict(account=job.get("account"), profile=job.get("profile"), ref=job.get("kernel_slug"),
                  source="official_kaggle_cli", scope="latest_version_only", version=None)
    try:
        output = _invoke("status", result["account"], result["profile"], result["ref"])
        match = re.search(r'has status "(?:[A-Za-z_]+\.)?([A-Za-z_]+)"', output)
        if match is None:
            raise ValueError("Official CLI status format is unavailable")
        status = match[1].upper()
        if status not in {"QUEUED", "RUNNING", "COMPLETE", "ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"}:
            raise ValueError("Official CLI returned an unrecognized notebook status")
        result.update(status="available", latest_status=status, message=output.strip())
    except Exception as exc:
        result.update(status="unavailable", latest_status=None, error=safe_message(exc))
    return dict(result, checked_at=_now())


def read_inventory(account, profile):
    """Read at most ten owned notebooks, without guessing their version or status.

    The installed CLI emits a pagination notice before CSV and ``Not found`` for
    an empty account. Pagination tokens and unselected metadata stay private.
    ``last_run_time`` is the CLI's notebook metadata, never a live measurement.
    """
    result = dict(account=account, profile=profile, source="official_kaggle_cli_inventory",
                  scope="recent_owned_notebooks", limit=10, sort_by="dateRun", kernels=[])
    try:
        output = _invoke("inventory", account, profile).strip().lstrip("\ufeff")
        while output.startswith(("Warning:", "Next Page Token = ")):
            _, separator, output = output.partition("\n")
            if not separator:
                raise ValueError("Official CLI inventory is missing after its notice")
            output = output.lstrip()
        if output == "Not found":
            return dict(result, status="available", checked_at=_now())
        reader = csv.DictReader(io.StringIO(output, newline=""), strict=True)
        fields = reader.fieldnames
        if not fields or len(set(fields)) != len(fields) or not {"ref", "title", "lastRunTime"} <= set(fields):
            raise ValueError("Official CLI inventory CSV columns are unavailable")
        kernels, seen = [], set()
        for row_number, row in enumerate(reader, start=1):
            if row_number > result["limit"]:
                raise ValueError("Official CLI inventory exceeds the requested row limit")
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Official CLI inventory CSV row is malformed")
            ref = row["ref"].strip()
            stamp = row["lastRunTime"].strip()
            # Kaggle uses this placeholder when it omits a private notebook's reference.
            if not ref and row["title"] == "[Private Notebook]" and stamp == "2010-04-01 00:00:00":
                continue
            if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", ref):
                raise ValueError("Official CLI inventory notebook reference is malformed")
            if ref.split("/", 1)[0].lower() != account.lower():
                raise ValueError("Official CLI inventory notebook owner differs from the assigned account")
            if ref.lower() in seen:
                raise ValueError("Official CLI inventory contains a duplicate notebook")
            seen.add(ref.lower())
            if stamp in {"", "None"}:
                stamp = None
            else:
                if len(stamp) > 100 or not re.match(r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d", stamp):
                    raise ValueError("Official CLI inventory last-run timestamp is malformed")
                datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            title = safe_message(" ".join(row["title"].split()), max_length=300)
            kernels.append(dict(ref=ref, title=title, last_run_time=stamp, version=None))
        result.update(status="available", kernels=kernels)
    except Exception as exc:
        result.update(status="unavailable", kernels=[], error=safe_message(exc))
    return dict(result, checked_at=_now())


def read_quota(account, profile):
    """Read account-wide GPU allowance. CLI hours are rounded to 0.01 h."""
    result = dict(account=account, profile=profile, source="official_kaggle_cli_account_quota",
                  precision_hours=0.01)
    try:
        output = _invoke("quota", account, profile).strip()
        warnings = []
        while output.startswith("Warning:"):
            warning, separator, output = output.partition("\n")
            if not separator:
                raise ValueError("Official CLI quota JSON is missing after its warning")
            warnings.append(safe_message(warning))
            output = output.lstrip()
        rows = json.loads(output)
        if not isinstance(rows, list):
            raise ValueError("Official CLI quota JSON must contain resource rows")
        gpu_rows = [row for row in rows if isinstance(row, dict) and row.get("resource") == "GPU"]
        if len(gpu_rows) != 1:
            raise ValueError("Official CLI GPU quota is unavailable")
        row = gpu_rows[0]
        for source, target in (("used", "used_hours"), ("remaining", "remaining_hours"), ("total", "total_hours")):
            value = row.get(source)
            if not isinstance(value, str) or not re.fullmatch(r"\d+(?:\.\d+)?h", value):
                raise ValueError("Official CLI quota hours are malformed")
            hours = float(value[:-1])
            if not math.isfinite(hours):
                raise ValueError("Official CLI quota hours are nonfinite")
            result[target] = hours
        result.update(status="available", refresh_at=safe_message(row.get("refreshAt", "")),
                      cli_warnings=warnings)
    except Exception as exc:
        result.update(status="unavailable", total_hours=None, used_hours=None, remaining_hours=None,
                      error=safe_message(exc))
    return dict(result, checked_at=_now())
