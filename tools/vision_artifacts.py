"""Inventory and back up exact-version Kaggle outputs without changing a run.

Signed download URLs stay in memory. Models are copied as opaque bytes, never
unpickled. The backup uses short local names plus a remote-path manifest so long
Kaggle paths remain usable on Windows.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
from time import sleep
from urllib.parse import urlsplit

if __package__:
    from .kaggle_parallel_vision import account_client, error_info, state_lock, status_request, write_json
else:
    from kaggle_parallel_vision import account_client, error_info, state_lock, status_request, write_json


TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}
GROUPS = ("readout_models", "features", "reports", "predictions", "checkpoints", "logs", "other")
RESERVE_BYTES = 128 * 1024**2


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def _io_path(path):
    """Allow the original deeply nested dataset mirror on Windows."""
    path = Path(path)
    if os.name != "nt":
        return path
    value = str(path.resolve())
    if value.startswith("\\\\?\\"):
        return Path(value)
    return Path("\\\\?\\UNC\\" + value[2:] if value.startswith("\\\\") else "\\\\?\\" + value)


def sha256_file(path):
    result = hashlib.sha256()
    with _io_path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _error(exc):
    value = error_info(exc)
    value["message"] = re.sub(r"KGAT_[A-Za-z0-9_-]+", "[redacted]", value["message"])
    return value


def _redacted_text(value):
    """Keep complete log text without download capabilities or account secrets."""
    value = re.sub(r"https?://[^\s\"'<>]+", "[URL omitted]", str(value))
    value = re.sub(r"(?i)(bearer|token|password|api[_ -]?key)([\s:=]+)[^\s,;]+",
                   r"\1\2[redacted]", value)
    return re.sub(r"KGAT_[A-Za-z0-9_-]+", "[redacted]", value)


def _name(value):
    value = str(value).replace("\\", "/")
    if not value or value.startswith("/") or any(p in ("", ".", "..") or ":" in p for p in value.split("/")):
        raise ValueError("Unsafe remote output name")
    return value


def _job_paths(job, deployment, run_root):
    job_id = str(job.get("job", ""))
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", job_id):
        raise ValueError("Unsafe job identifier")
    ref = str(job["kernel_slug"])
    if ref.count("/") != 1 or ref.split("/")[0].lower() != str(job["account"]).lower():
        raise ValueError("Assigned account and notebook owner differ")
    version = deployment.get("version_number")
    if version is not None and (isinstance(version, bool) or int(version) < 1):
        raise ValueError("Invalid notebook version")
    if deployment.get("ref", ref) != ref:
        raise ValueError("Deployment belongs to a different notebook")
    root = Path(run_root).resolve()
    identity = hashlib.sha256(ref.encode()).hexdigest()[:12]
    folder = root / "artifact_backups" / job_id / identity / f"v{version or 0}"
    report = root / "artifact_inventory" / f"{job_id}.json"
    return folder, report


def _local_file(folder, remote_name):
    remote_name = _name(remote_name)
    base = PurePosixPath(remote_name).name
    suffix = PurePosixPath(base).suffix[:12]
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", base[:-len(suffix)] if suffix else base)[:28] or "artifact"
    identity = hashlib.sha256(remote_name.encode()).hexdigest()[:14]
    return Path(folder) / f"{stem}-{identity}{suffix}"


def artifact_group(name):
    path = PurePosixPath(name.lower())
    if path.suffix in {".joblib", ".pkl", ".pickle"}:
        return "readout_models"
    if path.suffix in {".net", ".pt", ".pth", ".ckpt"}:
        return "checkpoints"
    if path.suffix == ".npy":
        return "features"
    if path.suffix == ".npz" or "prediction" in path.name:
        return "predictions"
    if path.suffix in {".log", ".txt"} and ("log" in path.name or "failure" in path.name):
        return "logs"
    if path.suffix in {".json", ".csv", ".png", ".svg", ".html", ".pdf", ".zip"}:
        return "reports"
    return "other"


def _request(type_name, job, version):
    from kagglesdk.kernels.types import kernels_api_service
    request = getattr(kernels_api_service, type_name)()
    request.user_name, request.kernel_slug = job["kernel_slug"].split("/", 1)
    request.version_label = f"v{int(version)}"
    if hasattr(request, "page_size"):
        request.page_size = 100
    return request


def _pages(api_method, request, *, retry_rate_limit=False):
    seen = set()
    waits_left, seconds_left = (6, 30) if retry_rate_limit else (0, 0)
    while True:
        try:
            response = api_method(request)
        except Exception as exc:
            if not waits_left or getattr(getattr(exc, "response", None), "status_code", None) != 429:
                raise
            delay = max(1, error_info(exc).get("retry_after_seconds", 5))
            if delay > seconds_left:
                raise
            sleep(delay)
            waits_left -= 1
            seconds_left -= delay
            continue
        yield response
        token = getattr(response, "next_page_token", None)
        if not token:
            return
        if token in seen:
            raise RuntimeError("Repeated artifact pagination token")
        seen.add(token)
        request.page_token = token


def _remote_files(client, job, version, *, include_metadata=True, retry_rate_limit=False):
    """Return serializable descriptors and an ephemeral URL map separately."""
    api = client.kernels.kernels_api_client
    files, urls, errors, log, output_names = {}, {}, [], None, set()
    if include_metadata:
        query = _request("ApiListKernelFilesRequest", job, version)
        try:
            for response in _pages(api.list_kernel_files, query):
                for item in response.files or []:
                    name = _name(item.name)
                    size = getattr(item, "size", None)
                    files[name] = {"name": name, "group": artifact_group(name),
                        # This endpoint can return display basenames and sizes
                        # inconsistent with the actual published object. Retain
                        # the hint, but never use it as a content integrity check.
                        "size_bytes": None,
                        "metadata_reported_size_bytes": int(size) if size is not None and int(size) >= 0 else None,
                        "created_at": getattr(item, "creation_date", None), "downloadable": False}
        except Exception as exc:
            errors.append({"source": "file_metadata", **_error(exc)})
    query = _request("ApiListKernelSessionOutputRequest", job, version)
    try:
        for response in _pages(api.list_kernel_session_output, query, retry_rate_limit=retry_rate_limit):
            if response.log:
                log = response.log
            for item in response.files or []:
                name = _name(item.file_name)
                output_names.add(name)
                descriptor = files.setdefault(name, {"name": name, "group": artifact_group(name),
                    "size_bytes": None, "created_at": None})
                descriptor["downloadable"] = False
                if item.url:
                    parsed = urlsplit(item.url)
                    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
                        raise ValueError("Artifact download URL must be credential-free HTTPS")
                    urls[name] = item.url
                    descriptor["downloadable"] = True
    except Exception as exc:
        errors.append({"source": "download_listing", **_error(exc)})
    # The metadata endpoint flattens nested paths to basenames. Those entries
    # are aliases, not additional files. Full session-output paths remain the
    # canonical identities, including when several files share one basename.
    for name in list(files):
        if name in output_names or "/" in name:
            continue
        matches = [actual for actual in output_names if PurePosixPath(actual).name == name]
        if matches:
            for actual in matches:
                files[actual].setdefault("metadata_aliases", []).append(name)
            del files[name]
    return sorted(files.values(), key=lambda value: value["name"]), urls, log, errors


@contextmanager
def _connection(job, client):
    if client is not None:
        yield client
    else:
        with account_client(job) as connected:
            yield connected


def _verified_local(item, old, path):
    local_io = _io_path(path)
    if old.get("backup_status") not in {"downloaded", "verified"} or not old.get("sha256") or not local_io.is_file():
        return None
    if old.get("local_path") != str(path) or local_io.stat().st_size != old.get("downloaded_bytes"):
        return None
    if item["size_bytes"] is not None and local_io.stat().st_size != item["size_bytes"]:
        return None
    actual = sha256_file(path)
    if actual != old["sha256"]:
        return None
    return dict(backup_status="verified", local_path=str(path), downloaded_bytes=local_io.stat().st_size,
                size_bytes=local_io.stat().st_size, size_source="verified_local_bytes",
                sha256=actual, downloaded_at=old.get("downloaded_at"))


@contextmanager
def _http_download(url, *, headers, http_get):
    if http_get is not None:
        with http_get(url, stream=True, headers=headers, timeout=(20, 120)) as response:
            yield response
        return
    import requests
    class NoAccountAuth(requests.auth.AuthBase):
        def __call__(self, request):
            request.headers.pop("Authorization", None)
            return request
    # This is deliberately a new session, never the authenticated Kaggle session.
    with requests.Session() as session:
        with session.get(url, stream=True, headers=headers, auth=NoAccountAuth(), timeout=(20, 120)) as response:
            yield response


def _joint_publication(job, urls, http_get):
    """Recognize a final joint worker report from the exact-version output listing."""
    prefix = "human_outputs/"
    report_name = prefix + "report.json"
    if not {report_name, prefix + "result.json"} <= urls.keys():
        return None
    data = bytearray()
    with _http_download(urls[report_name], headers={}, http_get=http_get) as response:
        response.raise_for_status()
        for block in response.iter_content(64 * 1024):
            data.extend(block)
            if len(data) > 2 * 1024**2:
                raise ValueError("Joint publication report exceeds its expected size")
    doc = json.loads(data)
    result = doc.get("result", {})
    ineligible = result.get("scientific_nominal_ineligible")
    backend = job["native_execution"]
    if (doc.get("job") != {key: value for key, value in job.items() if key != "notebook_sha256"}
            or doc.get("native_execution") != backend or doc.get("circuit_variant") != job["circuit_variant"]
            or result.get("native_plan_sha256") != job["native_plan"]["plan_sha256"]
            or {prefix + name for name in doc["artifacts"]} != {name for name in urls if name.startswith(prefix)} - {report_name}):
        raise ValueError("Exact-version joint publication does not match the registered worker")
    if doc.get("status") == result.get("status") == "failed" and result.get("error") and prefix + "failure.txt" in urls:
        status = "ERROR"
    elif (doc.get("status") == result.get("status") == "complete" and doc.get("worker_exit_code") == 0
            and prefix + "parallel_execution.json" in urls and doc.get("gpu_preflight", {}).get("status") == "passed"
            and doc.get("cpu_fallback") is False and result.get("full_neurons_per_replica") == 2000
            and type(ineligible) is bool
            and result.get("actual_native_image_paths") == (0 if ineligible else job["new_native_image_paths"])
            and doc.get("scientific_status") == ("native_control_infeasible" if ineligible else "native_paths_complete")):
        status = "COMPLETE"
    else:
        raise ValueError("Exact-version joint publication lacks a final result or failure receipt")
    return {"source": "exact_version_published_joint_report", "report_name": report_name, "status": status,
            "sha256": hashlib.sha256(data).hexdigest(), "checked_at": utc_now()}


def _download(item, url, path, binding, *, http_get=None, reserve_bytes=RESERVE_BYTES, disk_usage=shutil.disk_usage):
    _io_path(path.parent).mkdir(parents=True, exist_ok=True)
    # Keep canonical identity strings; temporary/sidecar suffixes can cross
    # Windows MAX_PATH even when the final target itself fits.
    temporary = _io_path(path.with_name(path.name + ".part"))
    partial_meta = temporary.with_name(temporary.name + ".json")
    offset = 0
    expected = item.get("size_bytes")
    if temporary.is_file() and partial_meta.is_file():
        try:
            saved = json.loads(partial_meta.read_text(encoding="utf-8"))
            if saved.get("binding") == binding and saved.get("bytes") == temporary.stat().st_size and saved.get("sha256") == sha256_file(temporary):
                offset = temporary.stat().st_size
                partial_expected = saved.get("expected_size_bytes")
                if expected is None and isinstance(partial_expected, int) and partial_expected >= 0:
                    expected = partial_expected
        except (OSError, ValueError, TypeError):
            pass
    # A completed but not finalized partial must not get stuck asking for an
    # unsatisfiable range. Redownload it rather than assume it is trustworthy.
    if expected is not None and offset >= expected:
        offset = 0
    budget_expected = expected if expected is not None else item.get("metadata_reported_size_bytes")
    if budget_expected is not None and budget_expected - offset + reserve_bytes > disk_usage(path.parent).free:
        return {"backup_status": "insufficient_space", "error": {"message": "Insufficient free disk space for this artifact and the safety reserve"}}
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    try:
        with _http_download(url, headers=headers, http_get=http_get) as response:
            response.raise_for_status()
            resuming = bool(offset and response.status_code == 206)
            if response.status_code == 206 and not offset:
                raise ValueError("Server returned an unsolicited partial artifact")
            if resuming:
                content_range = response.headers.get("Content-Range", "")
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", content_range)
                if not match or int(match.group(1)) != offset:
                    raise ValueError("Server returned an invalid resume range")
                if expected is not None and match.group(3) != "*" and int(match.group(3)) != expected:
                    raise ValueError("Remote artifact size changed during resume")
                if expected is None and match.group(3) != "*":
                    expected = int(match.group(3))
            else:
                offset = 0
            length = response.headers.get("Content-Length")
            length = int(length) if length is not None else None
            if expected is None and length is not None:
                expected = offset + length
            required = length if length is not None else (expected - offset if expected is not None else 0)
            if required + reserve_bytes > disk_usage(path.parent).free:
                return {"backup_status": "insufficient_space", "error": {"message": "Insufficient free disk space for the download"}}
            received = 0
            with temporary.open("ab" if resuming else "wb") as target:
                for chunk in response.iter_content(1024 * 1024):
                    if not chunk:
                        continue
                    if reserve_bytes + len(chunk) > disk_usage(path.parent).free:
                        raise OSError("Disk safety reserve reached while downloading")
                    target.write(chunk)
                    received += len(chunk)
                target.flush()
                os.fsync(target.fileno())
            size = temporary.stat().st_size
            if length is not None and received != length or expected is not None and size != expected:
                raise ValueError("Artifact download ended with an unexpected byte count")
            digest = sha256_file(temporary)
            os.replace(temporary, _io_path(path))
            if partial_meta.exists():
                partial_meta.unlink()
            return dict(backup_status="downloaded", local_path=str(path), downloaded_bytes=size,
                        size_bytes=size, size_source="downloaded_bytes",
                        sha256=digest, downloaded_at=utc_now())
    except Exception as exc:
        # A resumable partial is kept separately from final files and verified
        # against its exact immutable notebook/version/path binding on retry.
        if temporary.is_file():
            try:
                write_json(partial_meta, {"binding": binding, "bytes": temporary.stat().st_size,
                                          "sha256": sha256_file(temporary), "expected_size_bytes": expected})
            except OSError:
                # A failed metadata write (e.g. a full disk) makes the next
                # attempt start afresh; a partial never becomes a final file.
                pass
        return {"backup_status": "partial" if temporary.is_file() else "failed", "error": _error(exc)}


def backup_input_weights(job, run_root, source_root, *, reserve_bytes=RESERVE_BYTES,
                         disk_usage=shutil.disk_usage):
    """Copy matching local frozen SNN inputs, reading only their opaque bytes.

    No checkpoint is selected by dimensions/name. Only a SHA256 from the job's
    intended manifest can identify a checkpoint. These are separate from remote
    generated outputs and do not make a run/result complete.
    """
    expected = job.get("expected_checkpoint_sha256", {})
    result = dict(role="frozen_input", generated=False, checkpoint_sha256=expected,
                  note="Frozen SNN inputs; these are not newly trained output weights.", files=[])
    root = Path(run_root).resolve() / "input_weights"
    candidates = []
    source = _io_path(source_root)
    if source.is_dir():
        candidates = sorted(path for path in source.rglob("*")
                            if path.is_file() and path.suffix.lower() in {".net", ".pt", ".pth", ".ckpt"})
    by_hash = {}
    for path in candidates:
        digest = sha256_file(path)
        if digest in expected.values():
            by_hash.setdefault(digest, path)
    for task, digest in expected.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", task) or not re.fullmatch(r"[a-fA-F0-9]{64}", digest):
            raise ValueError("Invalid intended input-weight identity")
        entry = dict(task=task, sha256=digest, role="frozen_input", generated=False)
        source = by_hash.get(digest)
        if source is None:
            entry.update(backup_status="not_found", error={"message": "No local checkpoint matches the intended hash"})
            result["files"].append(entry)
            continue
        folder = root / task
        _io_path(folder).mkdir(parents=True, exist_ok=True)
        target = folder / f"checkpoint-{digest}{source.suffix.lower()}"
        entry.update(source_path=str(source.resolve()), local_path=str(target), size_bytes=source.stat().st_size)
        def target_verified():
            local_io = _io_path(target)
            return (local_io.is_file() and local_io.stat().st_size == entry["size_bytes"]
                    and sha256_file(target) == digest)
        try:
            # Reading an already finalized immutable checkpoint needs no lock.
            # Another job may be verifying the same shared input concurrently.
            if target_verified():
                entry["backup_status"] = "verified"
                result["files"].append(entry)
                continue
            # Reference/gray jobs share an immutable input checkpoint. A
            # separate lock prevents their copies racing over one .part file.
            with state_lock(_io_path(target)):
                if target_verified():
                    entry["backup_status"] = "verified"
                elif source.stat().st_size + reserve_bytes > disk_usage(folder).free:
                    entry.update(backup_status="insufficient_space", error={"message": "Insufficient free disk space for the input checkpoint"})
                else:
                    temporary = _io_path(target.with_name(target.name + ".part"))
                    with source.open("rb") as original, temporary.open("wb") as copied:
                        shutil.copyfileobj(original, copied, 1024 * 1024)
                        copied.flush()
                        os.fsync(copied.fileno())
                    if sha256_file(temporary) != digest:
                        raise ValueError("Input checkpoint changed during backup")
                    os.replace(temporary, _io_path(target))
                    entry["backup_status"] = "downloaded"
        except Exception as exc:
            # A peer may have atomically published the complete file between
            # our initial check and failed lock acquisition. Verify it again.
            busy = "Another process is using" in str(exc)
            if busy and target_verified():
                entry["backup_status"] = "verified"
            else:
                entry.update(backup_status="backup_in_progress" if busy else "failed", error=_error(exc))
        result["files"].append(entry)
    result["backup_complete"] = bool(expected and all(
        item["backup_status"] in {"downloaded", "verified"} for item in result["files"]))
    return result


def retain_live_logs(job, deployment, run_root, *, row=None, max_events=10000):
    """Retain bounded, deduplicated exact-version logs, separate from outputs."""
    if not isinstance(max_events, int) or max_events < 1:
        raise ValueError("max_events must be a positive integer")
    folder, _ = _job_paths(job, deployment, run_root)
    if not deployment.get("version_number"):
        return {"status": "not_submitted", "source": "kaggle_exact_version_log_stream"}
    if row is None:
        if __package__:
            from .watch_kaggle_vision import poll_one
        else:
            from watch_kaggle_vision import poll_one
        row = poll_one(job, deployment, lines=2000)
    # A live snapshot is accepted only for the requested immutable run version.
    if row.get("version") != deployment["version_number"] or row.get("job") != job["job"]:
        raise ValueError("Live log snapshot belongs to another job/version")
    path = folder / "live-log.json"
    with state_lock(path):
        old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        candidates = old.get("events", []) + row.get("events", [])
        if not row.get("events"):
            candidates += [{"data": line, "stream_name": "stdout"}
                           for line in row.get("all_lines", row.get("lines", []))]
        events, seen = [], set()
        for original in candidates:
            if not isinstance(original, dict):
                continue
            data = _redacted_text(original.get("data", ""))[:16000]
            data = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", data)
            if not data:
                continue
            event = {"data": data, "stream_name": "stderr" if original.get("stream_name") == "stderr" else "stdout"}
            for key in ("time", "timestamp", "created_at"):
                value = original.get(key)
                if isinstance(value, (int, float)) or isinstance(value, str) and re.fullmatch(r"\d{4}-\d\d-\d\d[T ][0-9:.+Z-]+", value):
                    event[key] = value
            signature = json.dumps(event, sort_keys=True)
            if signature not in seen:
                seen.add(signature)
                events.append(event)
        events = events[-max_events:]
        saved = dict(schema="vision_live_log_backup_v1", source="kaggle_exact_version_log_stream",
            ref=job["kernel_slug"], version_number=deployment["version_number"], captured_at=utc_now(),
            status="captured" if events else "unavailable", max_events=max_events, events=events,
            note="Bounded live stream capture; published output/log backup is collected separately.")
        if row.get("log_error") or row.get("error"):
            saved["error"] = _redacted_text(json.dumps(row.get("log_error") or row.get("error")))[:700]
        write_json(path, saved)
        text_path = folder / "live-kernel.log"
        text = "\n".join(("[stderr] " if event["stream_name"] == "stderr" else "") + event["data"] for event in events)
        text_path.write_text(text + ("\n" if text else ""), encoding="utf-8")
        return {key: saved[key] for key in ("source", "captured_at", "status", "max_events")} | {
            "local_path": str(text_path), "manifest_path": str(path), "events": len(events),
            "bytes": text_path.stat().st_size, "sha256": sha256_file(text_path)}


def _totals(report):
    files = report["files"]
    groups = {}
    for name in GROUPS:
        rows = [item for item in files if item["group"] == name]
        successful = [item for item in rows if item.get("backup_status") in {"downloaded", "verified"}]
        groups[name] = dict(available_files=len(rows),
            available_bytes=sum(item["size_bytes"] for item in rows) if all(item["size_bytes"] is not None for item in rows) else None,
            downloaded_files=len(successful), downloaded_bytes=sum(item.get("downloaded_bytes", 0) for item in successful))
    report.update(available_files=len(files),
        available_bytes=sum(item["size_bytes"] for item in files) if all(item["size_bytes"] is not None for item in files) else None,
        downloaded_files=sum(group["downloaded_files"] for group in groups.values()),
        downloaded_bytes=sum(group["downloaded_bytes"] for group in groups.values()), groups=groups)


def inventory_job(job, deployment, run_root, *, client=None, download=False, http_get=None,
                  reserve_bytes=RESERVE_BYTES, disk_usage=shutil.disk_usage,
                  input_weights_root=None, retain_live=False, joint_publication=False,
                  recorded_terminal=False, canonical_outputs_only=False, priority_names=()):
    """Persist a truthful, signed-URL-free inventory; optionally back up every file.

    Existing exact-version backups are SHA256-verified rather than redownloaded.
    Published files can be copied while RUNNING; an empty live listing means
    publication is unavailable, not that the worker has generated nothing.
    A rate-limited joint run can use its verified final report as terminal evidence.
    """
    if recorded_terminal and (joint_publication or retain_live or deployment.get("status") not in TERMINAL
            or deployment.get("ref") != job["kernel_slug"] or not deployment.get("checked_at")
            or deployment.get("version_number") != 1 or job.get("expected_version_number") != 1):
        raise ValueError("A saved official terminal response for this exact v1 is required")
    folder, inventory_path = _job_paths(job, deployment, run_root)
    report = dict(schema="vision_artifact_inventory_v1", job=job["job"], account=job["account"],
        ref=job["kernel_slug"], version_number=deployment.get("version_number"), checked_at=utc_now(),
        session_status=deployment.get("status", "UNKNOWN"), status="not_submitted", files=[], errors=[],
        local_directory=str(folder), inventory_path=str(inventory_path), backup_complete=False,
        input_weights=dict(role="frozen_input", generated=False,
            checkpoint_sha256=job.get("expected_checkpoint_sha256", {}),
            note="The SNN checkpoint is an input, not a newly trained output; diagnostic readout weights are separate."))
    if recorded_terminal:
        report["terminal_status_checked_at"] = deployment["checked_at"]
    if canonical_outputs_only:
        report["listing_source"] = "exact_version_session_outputs"
    _totals(report)
    if not deployment.get("version_number"):
        write_json(inventory_path, report)
        return report
    if joint_publication and (deployment.get("version_number") != 1
            or deployment.get("last_error", {}).get("http") != 429
            or not job.get("native_execution", "").startswith("two_gpu_joint_conv3_wang")
            or not job.get("native_plan")):
        raise ValueError("Joint publication recovery requires a rate-limited exact-version joint run")
    try:
        lock = state_lock(inventory_path)
        with lock:
            old = json.loads(inventory_path.read_text(encoding="utf-8")) if inventory_path.exists() else {}
            same_identity = old.get("ref") == report["ref"] and old.get("version_number") == report["version_number"]
            if same_identity:
                for key in ("input_weights", "live_log_backup", "log_backup"):
                    if key in old:
                        report[key] = old[key]
            if input_weights_root is not None:
                report["input_weights"] = backup_input_weights(job, run_root, input_weights_root,
                    reserve_bytes=reserve_bytes, disk_usage=disk_usage)
            if retain_live:
                try:
                    report["live_log_backup"] = retain_live_logs(job, deployment, run_root)
                except Exception as exc:
                    report["live_log_backup"] = {"status": "unavailable", "error": _error(exc)}
            previous = {item["name"]: item for item in old.get("files", [])} if same_identity else {}
            with _connection(job, client) as connected:
                if not (joint_publication or recorded_terminal):
                    report.update(status_request(connected, job, deployment["version_number"]))
                    report["session_status"] = report.pop("status")
                files, urls, log, errors = _remote_files(
                    connected, job, deployment["version_number"],
                    include_metadata=not (joint_publication or recorded_terminal or canonical_outputs_only),
                    retry_rate_limit=canonical_outputs_only,
                )
            if joint_publication and not errors:
                evidence = _joint_publication(job, urls, http_get)
                if not evidence:
                    report["status"] = "awaiting_publication"
                    return report
                report.update(session_status=evidence["status"], completion_evidence=evidence)
            report["files"], report["errors"] = files, errors
            report["listing_stale"] = bool(errors)
            report["currently_published_files"] = len(files)
            current_names = {item["name"] for item in files}
            for item in files:
                item["currently_published"] = True
            # A temporary listing failure or disappearance must not erase the
            # record of bytes already backed up. Retained entries are explicit
            # about their stale publication state and are SHA256-verified below.
            def unbacked_metadata_alias(name, item):
                if "/" in name or item.get("backup_status") in {"downloaded", "verified", "partial"}:
                    return False
                if (canonical_outputs_only and not errors and "metadata_reported_size_bytes" in item
                        and not item.get("downloadable")):
                    return True
                return any(PurePosixPath(actual).name == name for actual in current_names)
            retained = [dict(item, downloadable=False, currently_published=False)
                        for name, item in previous.items()
                        if name not in current_names and not unbacked_metadata_alias(name, item)]
            files.extend(retained)
            report["status"] = "available" if report["currently_published_files"] else "awaiting_publication" if report["session_status"] not in TERMINAL else "no_outputs"
            if errors:
                report["status"] = "read_error"
                report["error"] = errors[-1]
            report["note"] = ("Kaggle has not exposed working files for this running version; this does not mean the worker has generated no files."
                if not report["currently_published_files"] and report["session_status"] not in TERMINAL else "Only files exposed by Kaggle are listed; completion and model convergence are validated separately.")
            if retained:
                report["note"] += " Previously known local backups are retained and verified; their currently_published flag is false."
            if log:
                # Logs are stored as text only; exception URLs/credential-looking
                # fragments are redacted before disk persistence.
                from_message = log if isinstance(log, str) else json.dumps(log)
                clean_log = _redacted_text(from_message)
                folder.mkdir(parents=True, exist_ok=True)
                log_path = folder / "published-kernel.log"
                log_path.write_text(clean_log, encoding="utf-8")
                report["log_backup"] = {"local_path": str(log_path), "bytes": log_path.stat().st_size,
                                        "sha256": sha256_file(log_path), "source": "published_log"}
            for item in files:
                path = _local_file(folder, item["name"])
                valid = _verified_local(item, previous.get(item["name"], {}), path)
                item.update(valid or {"backup_status": "not_downloaded", "local_path": str(path)})
            _totals(report)
            write_json(inventory_path, report)
            if download and files and report["currently_published_files"]:
                report["status"] = "backing_up"
                write_json(inventory_path, report)
                priority = {name: index for index, name in enumerate(priority_names)}
                ordered = sorted(files, key=lambda item: priority.get(item["name"], len(priority))) if priority else files
                for item in ordered:
                    if item["backup_status"] in {"downloaded", "verified"}:
                        continue
                    if not item["downloadable"]:
                        item.update(backup_status="not_downloadable")
                        if canonical_outputs_only:
                            continue
                    else:
                        binding = {"ref": report["ref"], "version_number": report["version_number"],
                                   "name": item["name"], "size_bytes": item["size_bytes"]}
                        item.update(_download(item, urls[item["name"]], Path(item["local_path"]), binding,
                            http_get=http_get, reserve_bytes=reserve_bytes, disk_usage=disk_usage))
                    _totals(report)
                    report["checked_at"] = utc_now()
                    write_json(inventory_path, report)
                report["status"] = "backed_up" if report["downloaded_files"] == len(files) and not errors else "partial"
            elif files and report["downloaded_files"] == len(files) and not errors and report["currently_published_files"]:
                report["status"] = "backed_up"
            if joint_publication and not errors:
                archived = next(item for item in files if item["name"] == evidence["report_name"])
                if archived.get("sha256") != evidence["sha256"]:
                    errors.append({"source": "joint_publication", "message": "Archived report differs from publication evidence"})
                    report["status"] = "partial"
            report["backup_complete"] = bool(files and report["currently_published_files"] == len(files)
                and report["downloaded_files"] == len(files) and not errors and report["session_status"] in TERMINAL)
            report["checked_at"] = utc_now()
            _totals(report)
            write_json(inventory_path, report)
            return report
    except RuntimeError as exc:
        if "Another process is using" in str(exc) and inventory_path.exists():
            current = json.loads(inventory_path.read_text(encoding="utf-8"))
            current["another_backup_in_progress"] = True
            return current
        report.update(status="read_error", error=_error(exc))
    except Exception as exc:
        report.update(status="read_error", error=_error(exc))
    # Status/auth/network errors can happen before listing returns. Preserve
    # exact-version backed-up bytes in the report, without implying a fresh list.
    try:
        old = json.loads(inventory_path.read_text(encoding="utf-8")) if inventory_path.exists() else {}
        if old.get("ref") == report["ref"] and old.get("version_number") == report["version_number"]:
            report["files"] = []
            for item in old.get("files", []):
                path = _local_file(folder, item["name"])
                retained = dict(item, downloadable=False, currently_published=False)
                retained.update(_verified_local(item, item, path) or {"backup_status": "not_downloaded"})
                report["files"].append(retained)
            for key in ("input_weights", "live_log_backup", "log_backup"):
                if key in old:
                    report[key] = old[key]
            report.update(listing_stale=True, currently_published_files=0, backup_complete=False)
            _totals(report)
    except (OSError, ValueError, TypeError):
        pass
    write_json(inventory_path, report)
    return report


def backup_job(job, deployment, run_root, **kwargs):
    return inventory_job(job, deployment, run_root, download=True, **kwargs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", required=True, type=Path)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--backup-root", type=Path, help="Run directory; defaults beside deployment.json")
    parser.add_argument("--download", action="store_true", help="Back up all files Kaggle exposes, including feature caches")
    parser.add_argument("--input-weights-root", type=Path,
                        help="Local dataset mirror to preserve frozen input checkpoints by intended SHA256")
    parser.add_argument("--retain-live-logs", action="store_true",
                        help="Retain a bounded, deduplicated exact-version live log capture")
    args = parser.parse_args(argv)
    manifest = json.loads(args.jobs.read_text(encoding="utf-8"))
    state = json.loads(args.state.read_text(encoding="utf-8"))
    if state.get("run_id") != manifest.get("run_id"):
        raise ValueError("Jobs and deployment state belong to different runs")
    root = args.backup_root or args.state.parent
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(inventory_job, job, state["jobs"].get(job["job"], {}), root,
                              download=args.download, input_weights_root=args.input_weights_root,
                              retain_live=args.retain_live_logs)
                   for job in manifest["jobs"]]
        reports = [future.result() for future in futures]
    for report in reports:
        print(json.dumps({key: report.get(key) for key in ("job", "status", "session_status", "available_files", "downloaded_files", "downloaded_bytes", "local_directory", "error")}))
    return int(any(report["status"] in {"read_error", "partial"} for report in reports))


if __name__ == "__main__":
    raise SystemExit(main())
