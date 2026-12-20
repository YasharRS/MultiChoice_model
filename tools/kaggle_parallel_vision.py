"""Submit and collect the prepared, private frozen-vision Kaggle jobs.

Credentials stay in process memory.  This tool deliberately does not use Kagitch's
account-switch command, nor import kaggle's auto-authenticating package.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}
CAPACITY_WORDS = ("capacity", "no available", "unavailable", "not available")


def parallel_workers(count):
    """Size local API concurrency to the batch; Kaggle schedules GPU sessions."""
    return max(1, min(32, count))


def validate_batch(manifest, state, profiles=None):
    """Reject ambiguous assignments before any worker can submit remote work."""
    jobs = manifest.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("A nonempty jobs list is required")
    expected_accounts = {}
    if profiles is not None:
        from tools.kaggle_account_quota import account_profiles
        expected_accounts = {profile: account.lower() for account, profile in account_profiles(profiles).items()}
    names, refs, assignments = set(), set(), {}
    for job in jobs:
        name, account, profile, ref = (job.get(k) for k in ("job", "account", "profile", "kernel_slug"))
        if not all(isinstance(v, str) and v for v in (name, account, profile, ref)):
            raise ValueError("Every job needs a name, account, profile and kernel_slug")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("Job names must be safe unique identifiers")
        if name.lower() in names or ref.lower() in refs:
            raise ValueError("Duplicate job name or notebook ref; no work submitted")
        if ref.count("/") != 1 or ref.split("/", 1)[0].lower() != account.lower():
            raise ValueError("Assigned account and notebook owner differ")
        if profile in assignments and assignments[profile] != account.lower():
            raise ValueError("One profile cannot authenticate two different accounts")
        if profiles is not None and profile not in profiles:
            raise ValueError("Assigned account profile is not registered: " + profile)
        if profile in expected_accounts and expected_accounts[profile] != account.lower():
            raise ValueError("Registered profile belongs to a different account: " + profile)
        previous = state.get("jobs", {}).get(name, {})
        for field, expected in (("account", account), ("profile", profile), ("ref", ref)):
            if field in previous and previous[field] != expected:
                raise ValueError("Saved deployment assignment differs from prepared job")
        names.add(name.lower())
        refs.add(ref.lower())
        assignments[profile] = account.lower()


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        # Windows readers/virus scanners can briefly hold a destination without
        # delete sharing. Keep the same completed temporary file and retry its
        # atomic replacement for at most about one second.
        for retry in range(20):
            try:
                os.replace(name, path)
                break
            except PermissionError:
                if retry == 19:
                    raise
                import time
                time.sleep(.05)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@contextmanager
def state_lock(state_path):
    """A process lock released by the OS even if a launcher process crashes."""
    path = Path(state_path).with_suffix(Path(state_path).suffix + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if path.stat().st_size == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another process is using this deployment state") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if sys.platform == "win32":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def safe_message(message, max_length=700):
    """Retain useful errors without exposing signed URLs or bearer values."""
    message = re.sub(r"https?://[^\s\"'<>]+", "[URL omitted]", str(message))
    message = re.sub(r"\bKGAT_[A-Za-z0-9_]+\b", "[credential omitted]", message)
    message = re.sub(r'''(?i)(["']?(?:bearer|token|password|api[_ -]?key)["']?\s*[:=]\s*)(["'])(.*?)\2''',
                     lambda m: m[1] + m[2] + "[redacted]" + m[2], message)
    message = re.sub(r"(?i)(bearer|token|password|api[_ -]?key)([\s:=]+)[^\s,;]+", r"\1\2[redacted]", message)
    return message[:max_length]


def error_info(exc):
    response = getattr(exc, "response", None)
    result = {"type": type(exc).__name__, "http": getattr(response, "status_code", None), "message": safe_message(exc)}
    if response is not None:
        try:
            payload = response.json()
            detail = payload.get("error", payload) if isinstance(payload, dict) else payload
            if isinstance(detail, dict):
                detail = detail.get("message", detail)
            result["detail"] = safe_message(detail)
        except (ValueError, AttributeError):
            result["detail"] = safe_message(getattr(response, "text", ""))
    return result


def http_code(exc):
    return getattr(getattr(exc, "response", None), "status_code", None)


def notebook_fingerprint(source):
    nb = json.loads(source)
    cells = [(c["cell_type"], "".join(c.get("source", [])) if isinstance(c.get("source"), list) else c.get("source", "")) for c in nb["cells"]]
    return digest(json.dumps(cells, ensure_ascii=False, separators=(",", ":")).encode())


def normalize_kernel_ref(value, expected):
    """SDK responses may use owner/slug, /code/owner/slug or a full URL."""
    value = str(value).strip()
    if "://" in value:
        parsed = urlsplit(value)
        if parsed.scheme != "https" or parsed.netloc.lower() not in {"www.kaggle.com", "kaggle.com"}:
            raise RuntimeError("Unexpected kernel response URL origin")
        value = parsed.path
    value = value.strip("/")
    if value.startswith("code/"):
        value = value[len("code/"):]
    if value.lower() != expected.lower():
        raise RuntimeError("Kernel response ref does not match assigned owner/slug")
    return expected


def safe_output_path(root, name):
    root = Path(root).resolve()
    normalized = str(name).replace("\\", "/")
    relative = PurePosixPath(normalized)
    if relative.is_absolute() or any(p in ("..", "") or ":" in p for p in relative.parts):
        raise ValueError("Unsafe remote output path")
    result = (root / Path(*relative.parts)).resolve()
    if result == root or root not in result.parents:
        raise ValueError("Remote output path escapes download directory")
    return result


def registered_profiles():
    base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) if sys.platform == "win32" else Path.home() / ".config"
    path = base / "kagitch" / "accounts.json"
    # Kagitch versions that rewrite metadata in place can expose a brief empty
    # or partial file. Retry the read, never substitute an unverified account list.
    for attempt in range(5):
        try:
            content = path.read_text(encoding="utf-8-sig")
            if not content.strip():
                raise ValueError("is empty")
            try:
                config = json.loads(content)
            except json.JSONDecodeError:
                raise ValueError("contains invalid JSON") from None
            if not isinstance(config, dict) or not isinstance(config.get("accounts"), dict):
                raise ValueError("must contain an accounts object")
            profiles, names = {}, set()
            for item in config["accounts"].values():
                if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip():
                    raise ValueError("contains an account without a nonempty name")
                name = item["name"]
                if name.lower() in names:
                    raise ValueError("contains duplicate account names")
                names.add(name.lower())
                profiles[name] = item
            return profiles
        except FileNotFoundError:
            reason = "was not found"
        except OSError as exc:
            reason = f"could not be read ({type(exc).__name__})"
        except UnicodeError:
            reason = "is not valid UTF-8"
        except ValueError as exc:
            reason = str(exc)
        if attempt < 4:
            time.sleep(.05)
    raise ValueError(
        f"Kagitch account registry {reason}: {path}. "
        "Restore accounts.json from a valid backup or re-register the accounts with Kagitch."
    ) from None


@contextmanager
def account_client(job, timeout=(20, 120)):
    # Kaggle's SDK otherwise prefers the default ~/.kaggle/access_token even
    # when explicit basic credentials or KAGGLE_CONFIG_DIR were supplied.
    from kagglesdk import KaggleClient
    import kagglesdk.kaggle_http_client as http_module
    from kagglesdk.security.types.oauth_service import IntrospectTokenRequest
    http_module.get_access_token_from_env = lambda: (None, None)
    profile = registered_profiles()[job["profile"]]
    suffix = profile.get("config_dir", "")
    config_dir = Path.home() / (".kaggle-" + suffix if suffix else ".kaggle")
    token_file = config_dir / "access_token"
    token = token_file.read_text().strip() if token_file.exists() else None
    if not token and profile.get("credential_store") == "os_keychain":
        from kaggle_switch.keychain import get_token
        token = get_token(job["profile"])
        if not token:
            raise RuntimeError("The assigned account's OS credential is unavailable")
    if token:
        client = KaggleClient(api_token=token)
    else:
        legacy = config_dir / "kaggle.json"
        if not legacy.exists() and job["profile"] == "personal":
            legacy = Path.home() / ".kaggle" / "kaggle.json"
        credentials = json.loads(legacy.read_text())
        if credentials["username"].lower() != job["account"].lower():
            raise RuntimeError("Legacy credential username does not match assigned account")
        client = KaggleClient(username=credentials["username"], password=credentials["key"])
    with client as connected:
        raw_send = connected.http_client()._session.send
        def timed_send(*args, **kwargs):
            kwargs.setdefault("timeout", timeout)
            return raw_send(*args, **kwargs)
        connected.http_client()._session.send = timed_send
        if token:
            request = IntrospectTokenRequest()
            request.token = token
            identity = connected.security.oauth_client.introspect_token(request)
            if not identity.active or identity.username.lower() != job["account"].lower():
                raise RuntimeError("Token identity does not match assigned account")
        yield connected


def prepare_job(job):
    directory = Path(job["directory"])
    metadata = json.loads((directory / "kernel-metadata.json").read_text())
    if not isinstance(metadata.get('title'),str) or not 1<=len(metadata['title'])<=50:
        raise ValueError('Kaggle notebook title must contain 1 to 50 characters; no submission attempted')
    source_bytes = (directory / metadata["code_file"]).read_bytes()
    if metadata.get('kernel_type')=='notebook' or metadata['code_file'].endswith('.ipynb'):
        notebook=json.loads(source_bytes)
        if not notebook.get('metadata',{}).get('kernelspec',{}).get('name'):
            raise ValueError('Kaggle notebook requires an explicit kernelspec name; no submission attempted')
    if digest(source_bytes) != job["notebook_sha256"]:
        raise RuntimeError("Prepared notebook hash changed")
    if metadata["id"] != job["kernel_slug"] or metadata["id"].split("/")[0] != job["account"]:
        raise RuntimeError("Prepared kernel owner/slug mismatch")
    if metadata.get("is_private") is not True:
        raise RuntimeError("Only private notebooks are allowed")
    notebook = json.loads(source_bytes)
    for cell in notebook["cells"]:
        if isinstance(cell.get("source"), list):
            cell["source"] = "".join(cell["source"])
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    text = json.dumps(notebook, ensure_ascii=False)
    return metadata, text, notebook_fingerprint(text)


def preflight_one(job, _previous, _state_path):
    if job.get("stage") == "vision_wang_bridge" and not job.get("scientific_preflight", {}).get("eligible"):
        raise RuntimeError("Scientific preflight stop: empty class population; remote execution is disabled")
    from tools.kaggle_gpu_qualification import check_gpu_qualification
    metadata, _, _ = prepare_job(job)
    qualification = check_gpu_qualification(job, metadata)
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest, ApiListDatasetFilesRequest
    result = {"job": job["job"], "account": job["account"], "checked_at": now(),
              "datasets": {}, "gpu_qualification": qualification}
    with account_client(job) as client:
        api = client.datasets.dataset_api_client
        for slug, expected in job["expected_input_versions"].items():
            request = ApiGetDatasetRequest()
            request.owner_slug, request.dataset_slug = expected["owner"], slug
            info = api.get_dataset(request)
            if info.current_version_number != expected["version"]:
                raise RuntimeError(f"Dataset {slug} version changed: expected {expected['version']}, found {info.current_version_number}")
            files_request = ApiListDatasetFilesRequest()
            files_request.owner_slug, files_request.dataset_slug = expected["owner"], slug
            files_request.dataset_version_number, files_request.page_size = expected["version"], 1
            api.list_dataset_files(files_request)
            result["datasets"][slug] = {"version": info.current_version_number, "is_private": info.is_private, "access": "ok"}
        metadata, _, _ = prepare_job(job)
        if metadata.get("enable_gpu", True):
            quota = client.kernels.kernels_api_client.get_accelerator_quota_statistics()
            gpu = quota.gpu_quota
            remaining = (gpu.total_time_allowed - (gpu.time_used or timedelta())).total_seconds() / 3600 if gpu and gpu.total_time_allowed else None
            result["gpu_hours_remaining"] = remaining
            if remaining is not None and remaining <= 0:
                raise RuntimeError("No GPU quota remaining")
        else:
            result["gpu_hours_remaining"] = None
        # CPU evaluations must consume the exact completed feature version.
        for source in metadata.get("kernel_sources", []):
            parts = str(source).split("/")
            if len(parts) != 3 or not parts[2].isdigit() or int(parts[2]) < 1:
                raise ValueError("Kernel sources must pin owner/slug/version")
            source_job = dict(job, kernel_slug="/".join(parts[:2]))
            status = status_request(client, source_job, int(parts[2]))
            if status["status"] != "COMPLETE":
                raise RuntimeError("Feature source version is not COMPLETE: " + source)
    result["ok"] = True
    return result


def get_existing(client, job):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiListKernelsRequest
    from kagglesdk.kernels.types.kernels_enums import KernelsListViewType
    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = job["kernel_slug"].split("/", 1)
    try:
        return client.kernels.kernels_api_client.get_kernel(request)
    except Exception as exc:
        if http_code(exc) == 404:
            return None
        if http_code(exc) == 403:
            # Kaggle deliberately also returns permission-denied for nonexistent
            # private slugs. Only an authenticated, fully paginated owner listing
            # can establish absence; a 403 on its own never means "not found".
            listing = ApiListKernelsRequest()
            listing.group, listing.user = KernelsListViewType.PROFILE, job["account"]
            listing.language, listing.kernel_type, listing.output_type = "all", "all", "all"
            listing.page_size = 100
            seen = set()
            while True:
                response = client.kernels.kernels_api_client.list_kernels(listing)
                if any(item.ref.strip("/").removeprefix("code/").lower() == job["kernel_slug"].lower() for item in response.kernels or []):
                    raise RuntimeError("Kernel appears in owner listing but get permission was denied") from exc
                token = response.next_page_token
                if not token:
                    return None
                if token in seen:
                    raise RuntimeError("Repeated owner-list pagination token") from exc
                seen.add(token)
                listing.page_token = token
        raise


def status_request(client, job, version):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest
    request = ApiGetKernelSessionStatusRequest()
    request.user_name, request.kernel_slug = job["kernel_slug"].split("/", 1)
    request.version_label = f"v{int(version)}"
    response = client.kernels.kernels_api_client.get_kernel_session_status(request)
    return {"status": response.status.name, "failure_message": safe_message(response.failure_message), "checked_at": now()}


def adopt_existing(client, job, existing, fingerprint):
    metadata = existing.metadata
    canonical_ref = normalize_kernel_ref(metadata.ref, job["kernel_slug"])
    if not metadata.is_private:
        raise RuntimeError("Existing kernel identity/privacy mismatch; refusing to overwrite")
    if notebook_fingerprint(existing.blob.source) != fingerprint:
        raise RuntimeError("Existing kernel has different code; refusing to overwrite")
    if metadata.current_version_number < 1:
        return None
    result = {"ref": canonical_ref, "url": "https://www.kaggle.com/code/" + canonical_ref, "version_number": metadata.current_version_number,
              "kernel_id": metadata.id, "machine_shape": metadata.machine_shape, "source_fingerprint": fingerprint, "reconciled": True}
    result.update(status_request(client, job, result["version_number"]))
    return result


def submit_one(job, previous, state_path):
    if job.get("stage") == "vision_wang_bridge" and not job.get("scientific_preflight", {}).get("eligible"):
        raise RuntimeError("Scientific preflight stop: empty class population; refusing to submit")
    metadata, source, fingerprint = prepare_job(job)
    enable_gpu = metadata.get("enable_gpu", True)
    if not isinstance(enable_gpu, bool):
        raise ValueError("enable_gpu must be a boolean")
    from tools.kaggle_gpu_qualification import check_gpu_qualification
    check_gpu_qualification(job, metadata)
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    requested_machine = metadata.get("machine_shape", "NvidiaTeslaP100") if enable_gpu else None
    if enable_gpu and requested_machine not in {"NvidiaTeslaP100", "NvidiaTeslaT4"}:
        raise RuntimeError("Prepared notebook must request P100 or T4")
    accelerators = (None,) if not enable_gpu else (("NvidiaTeslaT4",) if requested_machine == "NvidiaTeslaT4" else ("NvidiaTeslaP100", "NvidiaTeslaT4"))
    intent_path = Path(state_path).parent / "submission_intents" / (job["job"] + ".json")
    with account_client(job) as client:
        existing = get_existing(client, job)
        if existing:
            adopted = adopt_existing(client, job, existing, fingerprint)
            if adopted:
                write_json(intent_path, {"job": job["job"], "phase": "resolved", "at": now(), "version_number": adopted["version_number"]})
                return adopted
            raise RuntimeError("An existing draft uses this slug; refusing to overwrite")
        if previous.get("version_number"):
            raise RuntimeError("Previously submitted version disappeared; refusing a duplicate submission")
        if intent_path.exists():
            raise RuntimeError("A prior submission intent exists but no version is visible; reconcile instead of resubmitting")
        for accelerator in accelerators:
            request = ApiSaveKernelRequest()
            request.slug, request.new_title, request.text = metadata["id"], metadata["title"], source
            request.language, request.kernel_type = "python", "notebook"
            request.is_private, request.enable_gpu, request.enable_tpu = True, enable_gpu, False
            request.enable_internet = metadata.get("enable_internet", True)
            request.dataset_data_sources = metadata["dataset_sources"]
            request.kernel_data_sources = metadata.get("kernel_sources", [])
            request.competition_data_sources = metadata.get("competition_sources", [])
            if accelerator is not None:
                request.machine_shape = accelerator
            for option in ("docker_image", "docker_image_pinning_type"):
                if metadata.get(option) is not None:
                    setattr(request, option, metadata[option])
            request_sha = digest(json.dumps(request.to_dict(), sort_keys=True).encode())
            write_json(intent_path, {"job": job["job"], "phase": "save_attempted", "at": now(), "request_sha256": request_sha, "source_fingerprint": fingerprint, "machine_shape": accelerator})
            try:
                response = client.kernels.kernels_api_client.save_kernel(request)
                if (response.error or response.invalid_dataset_sources
                        or getattr(response, "invalid_kernel_sources", [])
                        or getattr(response, "invalid_competition_sources", [])
                        or not response.version_number):
                    raise RuntimeError(response.error or "Kaggle rejected notebook/data sources")
                canonical_ref = normalize_kernel_ref(response.ref, job["kernel_slug"])
                result = {"ref": canonical_ref, "url": "https://www.kaggle.com/code/" + canonical_ref,
                          "version_number": response.version_number, "kernel_id": response.kernel_id,
                          "machine_shape": accelerator, "request_sha256": request_sha,
                          "source_fingerprint": fingerprint, "submitted_at": now(), "status": "SUBMITTED"}
                try:
                    result.update(status_request(client, job, response.version_number))
                except Exception as status_error:
                    result["status_check_error"] = error_info(status_error)
                write_json(intent_path, {"job": job["job"], "phase": "resolved", "at": now(), "version_number": result["version_number"], "request_sha256": request_sha})
                return result
            except Exception as exc:
                # Never resubmit an ambiguous save: recover the exact version first.
                found = get_existing(client, job)
                if found:
                    recovered = adopt_existing(client, job, found, fingerprint)
                    if recovered:
                        recovered["request_sha256"] = request_sha
                        write_json(intent_path, {"job": job["job"], "phase": "resolved", "at": now(), "version_number": recovered["version_number"], "request_sha256": request_sha})
                        return recovered
                failure_text = str(exc).lower()
                capacity_rejection = (
                    any(word in failure_text for word in CAPACITY_WORDS)
                    and any(word in failure_text for word in ("gpu", "accelerator", "p100", "machine"))
                    and not any(word in failure_text for word in ("quota", "concurren", "frequency", "rate limit", "too many"))
                )
                if accelerator == "NvidiaTeslaP100" and capacity_rejection and found is None:
                    write_json(intent_path, {"job": job["job"], "phase": "explicit_capacity_rejection", "at": now(), "request_sha256": request_sha, "machine_shape": accelerator})
                    continue
                raise
    raise RuntimeError("No accelerator submission succeeded")


def status_one(job, previous, state_path):
    if not previous.get("version_number"):
        return {"status": "NOT_SUBMITTED"}
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    with account_client(job) as client:
        result = status_request(client, job, previous["version_number"])
        # Persisted logs may be unavailable while running; this is diagnostic only.
        try:
            request = ApiListKernelSessionOutputRequest()
            request.user_name, request.kernel_slug = job["kernel_slug"].split("/", 1)
            request.version_label, request.page_size = f"v{previous['version_number']}", 1
            response = client.kernels.kernels_api_client.list_kernel_session_output(request)
            if response.log:
                output_root = Path(state_path).parent / "outputs" / job["job"]
                output_root.mkdir(parents=True, exist_ok=True)
                (output_root / "kernel.log").write_text(response.log, encoding="utf-8")
                result["log_tail"] = safe_message(response.log[-1500:])
        except Exception as exc:
            result["log_check_error"] = error_info(exc)
        return result


def download_one(job, previous, state_path):
    if not previous.get("version_number"):
        return {"download_status": "not_submitted"}
    import requests
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    root = Path(state_path).parent / "outputs" / job["job"]
    root.mkdir(parents=True, exist_ok=True)
    with account_client(job) as client:
        status = status_request(client, job, previous["version_number"])
        if status["status"] not in TERMINAL:
            return {**status, "download_status": "waiting_for_terminal_state"}
        request = ApiListKernelSessionOutputRequest()
        request.user_name, request.kernel_slug = job["kernel_slug"].split("/", 1)
        request.version_label, request.page_size = f"v{previous['version_number']}", 100
        downloaded, page_tokens = [], set()
        while True:
            response = client.kernels.kernels_api_client.list_kernel_session_output(request)
            if response.log:
                (root / "kernel.log").write_text(response.log, encoding="utf-8")
            for file in response.files or []:
                name = file.file_name
                basename = PurePosixPath(name.replace("\\", "/")).name.lower()
                if not (job.get("stage") == "gpu_account_qualification"
                        or basename.endswith(".zip") and "report" in basename
                        or basename in {"remote_job.json", "remote_job_manifest.json", "summary.json", "summary.csv"}
                        or basename.endswith(".log")):
                    continue
                path = safe_output_path(root, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                # Signed download URLs carry their own access; never forward API auth.
                with requests.get(file.url, stream=True, timeout=(20, 120)) as download:
                    download.raise_for_status()
                    temporary = path.with_name(path.name + ".part")
                    with temporary.open("wb") as target:
                        for chunk in download.iter_content(1024 * 1024):
                            if chunk:
                                target.write(chunk)
                    os.replace(temporary, path)
                downloaded.append({"name": name, "path": str(path), "bytes": path.stat().st_size, "sha256": digest(path.read_bytes())})
            token = response.next_page_token
            if not token:
                break
            if token in page_tokens:
                raise RuntimeError("Repeated output pagination token")
            page_tokens.add(token)
            request.page_token = token
        return {**status, "download_status": "downloaded", "downloaded_at": now(), "output_directory": str(root), "downloads": downloaded}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", required=True, type=Path)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--action", required=True, choices=("preflight", "submit", "status", "download"))
    args = parser.parse_args(argv)
    with state_lock(args.state):
        return execute(args)


def execute(args):
    manifest = json.loads(args.jobs.read_text(encoding="utf-8"))
    if manifest.get("schema") != "parallel_vision_jobs_v1":
        raise ValueError("Unsupported prepared jobs manifest")
    state = json.loads(args.state.read_text(encoding="utf-8")) if args.state.exists() else {"schema": "parallel_vision_deployment_v1", "run_id": manifest["run_id"], "jobs": {}}
    if state["run_id"] != manifest["run_id"]:
        raise ValueError("Deployment state belongs to another run")
    validate_batch(manifest, state, registered_profiles() if args.action in ("preflight", "submit") else None)
    state["jobs_manifest"] = str(args.jobs.resolve())
    function = {"preflight": preflight_one, "submit": submit_one, "status": status_one, "download": download_one}[args.action]
    if args.action == "submit":
        for job in manifest["jobs"]:
            if not state["jobs"].get(job["job"], {}).get("preflight", {}).get("ok"):
                raise RuntimeError("All assigned accounts must pass preflight before submission")
        from tools.kaggle_gpu_qualification import check_gpu_qualification
        for job in manifest["jobs"]:
            metadata, _, _ = prepare_job(job)
            check_gpu_qualification(job, metadata)
    failures = 0
    workers = parallel_workers(len(manifest["jobs"]))
    state["parallelism"] = dict(local_workers=workers, jobs=len(manifest["jobs"]),
                               accounts=len({j["account"].lower() for j in manifest["jobs"]}),
                               scope="Local API requests; Kaggle controls queue/start times")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(function, job, dict(state["jobs"].get(job["job"], {})), args.state): job for job in manifest["jobs"]}
        for future in as_completed(pending):
            job = pending[future]
            entry = state["jobs"].setdefault(job["job"], {"job": job["job"], "account": job["account"], "profile": job["profile"], "ref": job["kernel_slug"]})
            try:
                result = future.result()
                if args.action == "preflight":
                    entry["preflight"] = result
                else:
                    entry.update(result)
                entry.pop("last_error", None)
            except Exception as exc:
                failures += 1
                entry["last_error"] = {"action": args.action, "at": now(), **error_info(exc)}
                if args.action == "preflight":
                    entry["preflight"] = {"ok": False}
            state["updated_at"] = now()
            write_json(args.state, state)
            print(json.dumps({"job": job["job"], "action": args.action, "status": entry.get("status"), "version": entry.get("version_number"), "preflight": entry.get("preflight", {}).get("ok"), "gpu_qualification": entry.get("preflight", {}).get("gpu_qualification"), "error": entry.get("last_error"), "log_tail": entry.get("log_tail") if args.action == "status" else None}, ensure_ascii=False), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
