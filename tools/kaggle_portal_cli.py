"""Read-only official CLI supplements for the local research portal.

Kernel status from the installed CLI describes the latest version. Exact-version
SDK status and worker telemetry remain separate dashboard fields.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

from tools.kaggle_parallel_vision import (
    account_client, http_code, registered_profiles, retry_after_seconds, safe_message,
)


_IDENTITY_TTL = 120.0
_RECENT_NOTEBOOK_LIMIT = 25
_identity_times = {}
_identity_locks = {}
_cache_lock = threading.Lock()
_ROOT = Path(__file__).resolve().parents[1]
_STATUS_RATE_LIMIT_EXIT = 75
_STATUS_RATE_LIMIT_PREFIX = "KAGGLE_PORTAL_STATUS_429="


class _StatusRateLimit(RuntimeError):
    def __init__(self, seconds):
        super().__init__("429 Too Many Requests")
        self.seconds = seconds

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
if sys.argv[1:3] == ["kernels", "status"]:
    from requests.exceptions import HTTPError
    from tools.kaggle_portal_cli import _STATUS_RATE_LIMIT_EXIT, _STATUS_RATE_LIMIT_PREFIX
    from tools.kaggle_parallel_vision import retry_after_seconds

    # Capture the response before the CLI flattens it to an error message.
    original_call = sdk_http.KaggleHttpClient.call
    def status_call(self, *args, **kwargs):
        try:
            return original_call(self, *args, **kwargs)
        except HTTPError as exc:
            if exc.response is None or exc.response.status_code != 429:
                raise
            seconds = retry_after_seconds(exc.response.headers.get("Retry-After"))
            print(_STATUS_RATE_LIMIT_PREFIX + ("" if seconds is None else str(seconds)), file=sys.stderr)
            raise SystemExit(_STATUS_RATE_LIMIT_EXIT) from None
    sdk_http.KaggleHttpClient.call = status_call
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
    elif command == "list" and ref is None:
        arguments = ["kernels", "list", "--mine", "--sort-by", "dateRun",
                     "--page-size", str(_RECENT_NOTEBOOK_LIMIT), "--format", "json"]
    else:
        raise ValueError("Only portal notebook listing, status and quota reads are allowed")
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
    if command == "status" and completed.returncode == _STATUS_RATE_LIMIT_EXIT:
        line = next((line for line in completed.stderr.splitlines()
                     if line.startswith(_STATUS_RATE_LIMIT_PREFIX)), None)
        if line is not None:
            seconds = line.removeprefix(_STATUS_RATE_LIMIT_PREFIX)
            raise _StatusRateLimit(int(seconds) if re.fullmatch(r"[0-9]{1,12}", seconds) else None)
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
    except _StatusRateLimit as exc:
        result.update(status="unavailable", latest_status=None, http=429,
                      retry_after_seconds=exc.seconds, error=str(exc))
    except Exception as exc:
        result.update(status="unavailable", latest_status=None, error=safe_message(exc))
        if http_code(exc) == 429:
            result.update(http=429, retry_after_seconds=retry_after_seconds(exc.response.headers.get("Retry-After")))
    return dict(result, checked_at=_now())


def _json_rows(output, *, notebook_listing=False):
    output = output.strip()
    warnings = []
    while output.startswith("Warning:"):
        warning, separator, output = output.partition("\n")
        if not separator:
            raise ValueError("Official CLI JSON is missing after its warning")
        warnings.append(safe_message(warning))
        output = output.lstrip()
    if notebook_listing and output.startswith("Next Page Token = "):
        _, _, output = output.partition("\n")
        output = output.lstrip()
    if notebook_listing and output == "Not found":
        return [], warnings
    rows = json.loads(output)
    if not isinstance(rows, list):
        raise ValueError("Official CLI JSON must contain a list of rows")
    return rows, warnings


def read_recent_runs(account, profile):
    """Discover recently run owned notebook refs, including private notebooks."""
    result = dict(account=account, profile=profile, source="official_kaggle_cli",
                  scope="recent_owned_notebooks", runs=[])
    try:
        rows, _ = _json_rows(_invoke("list", account, profile), notebook_listing=True)
        owned_ref = re.compile(re.escape(account) + r"/[A-Za-z0-9_-]+", re.IGNORECASE)
        runs = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            ref = row.get("ref")
            if not isinstance(ref, str) or not owned_ref.fullmatch(ref):
                continue
            raw_time = row.get("lastRunTime")
            try:
                last_run = datetime.fromisoformat(raw_time)
            except (ValueError, TypeError):
                continue
            if last_run.tzinfo is None:
                last_run = last_run.replace(tzinfo=timezone.utc)
            slug = ref.split("/", 1)[1]
            ref = account + "/" + slug
            runs.setdefault(ref, dict(ref=ref, title=safe_message(row.get("title") or slug, max_length=160),
                                      last_run_at=last_run.astimezone(timezone.utc).isoformat()))
        result.update(status="available", runs=list(runs.values()))
    except Exception as exc:
        result.update(status="unavailable", error=safe_message(exc))
    return dict(result, checked_at=_now())


def read_quota(account, profile):
    """Read account-wide GPU allowance. CLI hours are rounded to 0.01 h."""
    result = dict(account=account, profile=profile, source="official_kaggle_cli_account_quota",
                  precision_hours=0.01)
    try:
        rows, warnings = _json_rows(_invoke("quota", account, profile))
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
