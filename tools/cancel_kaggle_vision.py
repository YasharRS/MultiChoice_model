"""Cancel only manifest-bound Version 1 sessions identified by supplied Kaggle links.

Cancellation is never inferred from a notebook ID. The user supplies an exact
run/view link; owner/ref, current version and both local/remote source identities
are checked before one cancellation attempt. This command never submits work.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import errno
import json
from pathlib import Path
import re
import time
from urllib.parse import parse_qs, urlsplit

if __package__:
    from .kaggle_parallel_vision import (
        account_client, error_info, get_existing, normalize_kernel_ref,
        notebook_fingerprint, now, prepare_job, safe_message, state_lock,
        status_request, write_json,
    )
else:
    from kaggle_parallel_vision import (
        account_client, error_info, get_existing, normalize_kernel_ref,
        notebook_fingerprint, now, prepare_job, safe_message, state_lock,
        status_request, write_json,
    )


TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}
ATTEMPTED = {"cancel_attempted", "cancel_response_received", "cancel_rejected", "outcome_unknown", "terminal"}


def _clean(value):
    return re.sub(r"KGAT_[A-Za-z0-9_-]+", "[redacted]", safe_message(value))


def _error(exc):
    result = error_info(exc)
    result["message"] = _clean(result["message"])
    return result


def _write(path, value):
    """Retry short Windows sharing conflicts without changing atomic writes."""
    for attempt, delay in enumerate((0.05, 0.15, 0.35, 0)):
        try:
            write_json(path, value)
            return
        except OSError as exc:
            transient = getattr(exc, "winerror", None) in {5, 32, 33} or exc.errno in {errno.EACCES, errno.EPERM}
            if not transient or attempt == 3:
                raise
            time.sleep(delay)


def parse_session_link(value, expected_ref):
    """Return a canonical link and session ID, without retaining other queries."""
    if not isinstance(value, str) or len(value) > 2048 or re.search(r"[\x00-\x20\x7f]", value):
        raise ValueError("Supply a full Kaggle run/view URL without whitespace")
    parsed = urlsplit(value)
    if (parsed.scheme != "https" or parsed.hostname not in {"www.kaggle.com", "kaggle.com"}
            or parsed.username or parsed.password or parsed.port or parsed.fragment):
        raise ValueError("Session link must use the official HTTPS Kaggle hostname")
    match = re.fullmatch(r"/code/([A-Za-z0-9_-]+)/([A-Za-z0-9_-]+)(?:/edit/run/([1-9][0-9]*))?/?", parsed.path)
    if not match:
        raise ValueError("Expected an exact Kaggle notebook run link or scriptVersionId view link")
    ref = "/".join(match.group(1, 2))
    if ref.lower() != expected_ref.lower():
        raise ValueError("Session link does not match the assigned notebook owner/ref")
    query = parse_qs(parsed.query, keep_blank_values=True, strict_parsing=True)
    if set(query) - {"scriptVersionId"}:
        raise ValueError("Session link contains unsupported query parameters")
    values = query.get("scriptVersionId", [])
    if len(values) > 1:
        raise ValueError("Session link contains ambiguous scriptVersionId values")
    query_id = values[0] if values else None
    if query_id is not None and not re.fullmatch(r"[1-9][0-9]*", query_id):
        raise ValueError("scriptVersionId must be a positive session ID")
    path_id = match.group(3)
    if path_id and query_id and path_id != query_id:
        raise ValueError("Run path and query identify different sessions")
    session_id = int(path_id or query_id or 0)
    if not 0 < session_id < 2**63:
        raise ValueError("An explicit positive session ID is required")
    return {"session_id": session_id,
            "session_url": f"https://www.kaggle.com/code/{expected_ref}/edit/run/{session_id}"}


def _request(kind):
    from kagglesdk.kernels.types import kernels_api_service
    return getattr(kernels_api_service, kind)()


@contextmanager
def _connect(job, client):
    if client is not None:
        yield client
    else:
        with account_client(job, timeout=(5, 10)) as connected:
            yield connected


def _validate_assignment(job, deployment):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", str(job.get("job", ""))):
        raise ValueError("Invalid assigned job identifier")
    ref = str(job.get("kernel_slug", ""))
    if ref.count("/") != 1 or ref.split("/")[0].lower() != str(job.get("account", "")).lower():
        raise ValueError("Assigned account and notebook owner differ")
    if not job.get("profile"):
        raise ValueError("An isolated account profile is required")
    if (deployment.get("ref") != ref or isinstance(deployment.get("version_number"), bool)
            or deployment.get("version_number") != 1):
        raise ValueError("Cancellation is restricted to the tracked exact Version 1")
    if (isinstance(deployment.get("kernel_id"), bool) or not isinstance(deployment.get("kernel_id"), int)
            or deployment["kernel_id"] < 1):
        raise ValueError("A positive tracked notebook ID is required for identity checks")
    for name in ("account", "profile"):
        if name in deployment and deployment[name] != job[name]:
            raise ValueError("Deployment account/profile does not match the assigned job")


def _source_guard(client, job, deployment):
    """Verify prepared bytes, tracked fingerprint, latest version and v1 code."""
    if not re.fullmatch(r"[a-f0-9]{64}", str(job.get("notebook_sha256", ""))):
        raise ValueError("A reviewed prepared notebook SHA256 is required")
    _, _, expected = prepare_job(job)  # validates prepared file SHA256/privacy/ref
    if deployment.get("source_fingerprint") != expected:
        raise ValueError("Prepared source does not match the tracked submitted fingerprint")
    latest = get_existing(client, job)
    if latest is None or latest.metadata.current_version_number != 1:
        raise ValueError("Notebook current version has changed; refusing cancellation")
    normalize_kernel_ref(latest.metadata.ref, job["kernel_slug"])
    if not latest.metadata.is_private or latest.metadata.id != deployment.get("kernel_id"):
        raise ValueError("Current notebook identity/privacy differs from deployment")
    request = _request("ApiGetKernelRequest")
    request.user_name, request.kernel_slug = job["kernel_slug"].split("/", 1)
    request.version_label = "v1"
    exact = client.kernels.kernels_api_client.get_kernel(request)
    normalize_kernel_ref(exact.metadata.ref, job["kernel_slug"])
    if (exact.metadata.id != deployment.get("kernel_id") or not exact.metadata.is_private
            or exact.metadata.current_version_number != 1):
        raise ValueError("Exact Version 1 notebook identity differs from deployment")
    if notebook_fingerprint(exact.blob.source) != expected or notebook_fingerprint(latest.blob.source) != expected:
        raise ValueError("Remote Version 1 source differs from the reviewed prepared source")
    return expected


def cancel_one(job, deployment, state_path, link=None, *, client=None, dry_run=False,
               verify_attempts=4, poll_interval=2, sleeper=time.sleep):
    """Attempt cancellation once; ambiguous responses are reconciled, never retried."""
    _validate_assignment(job, deployment)
    if not 1 <= verify_attempts <= 12 or not 0 <= poll_interval <= 15:
        raise ValueError("Cancellation verification must have bounded attempts/interval")
    identity = parse_session_link(link, job["kernel_slug"]) if link else {}
    path = Path(state_path).resolve().parent / "cancellation_intents" / f"{job['job']}__v1.json"
    result = dict(schema="vision_cancellation_v1", job=job["job"], account=job["account"],
        profile=job["profile"], ref=job["kernel_slug"], version_number=1, checked_at=now(),
        phase="preflight", cancellation_sent=False, notebook_sha256=job.get("notebook_sha256"), **identity)
    if identity:
        result["session_id_evidence"] = "user_supplied_exact_run_or_view_link"
    with state_lock(path):
        previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        with _connect(job, client) as connected:
            before = status_request(connected, job, 1)
            result["status_before"] = before["status"]
            result["status"] = before["status"]
            if before["status"] in TERMINAL:
                result.update(phase="terminal", skipped="already_terminal")
                # Preserve the earlier exact session identity/attempt evidence.
                if previous.get("ref") == result["ref"] and previous.get("version_number") == 1:
                    result = {**previous, **result}
                _write(path, result)
                return result
            if not link:
                result.update(phase="link_required", error={"message": "The exact Version 1 run/view link is required"})
                _write(path, result)
                return result
            if identity["session_id"] == deployment.get("kernel_id"):
                raise ValueError("Notebook ID cannot be used as a session ID")
            result["source_fingerprint"] = _source_guard(connected, job, deployment)
            if previous.get("phase") in ATTEMPTED:
                if previous.get("ref") != result["ref"] or previous.get("session_id") != result["session_id"]:
                    raise ValueError("An earlier cancellation intent identifies a different session")
                result = {**previous, **result, "phase": "outcome_unknown", "cancellation_sent": False,
                          "skipped": "prior_attempt_requires_reconciliation"}
                _write(path, result)
                return result
            result["phase"] = "preflight_validated"
            if dry_run:
                result["phase"] = "dry_run_validated"
                _write(path, result)
                return result
            request = _request("ApiCancelKernelSessionRequest")
            request.kernel_session_id = identity["session_id"]
            result.update(phase="cancel_attempted", attempted_at=now(), cancellation_sent=True)
            _write(path, result)  # durable intent precedes the single mutation
            try:
                response = connected.kernels.kernels_api_client.cancel_kernel_session(request)
                if response.error_message:
                    result.update(phase="cancel_rejected", error={"message": _clean(response.error_message)})
                else:
                    result.update(phase="cancel_response_received", response_at=now())
            except Exception as exc:
                result.update(phase="outcome_unknown", error=_error(exc))
            _write(path, result)
            result["verification"] = []
            for attempt in range(verify_attempts):
                if attempt:
                    sleeper(poll_interval)
                try:
                    status = status_request(connected, job, 1)
                    if "failure_message" in status:
                        status["failure_message"] = _clean(status["failure_message"])
                    result["verification"].append(status)
                    result["status"] = status["status"]
                    if status["status"] in TERMINAL:
                        result.update(phase="terminal", verified_at=now())
                        break
                except Exception as exc:
                    result["verification"].append({"checked_at": now(), "error": _error(exc)})
            result["checked_at"] = now()
            _write(path, result)
            return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", "--jobsmanifest", dest="jobs", required=True, type=Path)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--links", required=True, type=Path,
                        help="JSON object mapping tracked job identifiers to exact Version 1 Kaggle run/view URLs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    manifest = json.loads(args.jobs.read_text(encoding="utf-8-sig"))
    state = json.loads(args.state.read_text(encoding="utf-8-sig"))
    links = json.loads(args.links.read_text(encoding="utf-8-sig"))
    if (manifest.get("schema") != "parallel_vision_jobs_v1" or not manifest.get("run_id")
            or state.get("schema") != "parallel_vision_deployment_v1"
            or state.get("run_id") != manifest.get("run_id")):
        raise ValueError("Manifest and deployment state must identify the same prepared run")
    if not isinstance(links, dict) or set(links) - {job["job"] for job in manifest["jobs"]}:
        raise ValueError("Links must map only the tracked job identifiers")
    results = []
    for job in manifest["jobs"]:
        try:
            row = cancel_one(job, state["jobs"].get(job["job"], {}), args.state,
                             links.get(job["job"]), dry_run=args.dry_run)
        except Exception as exc:
            row = {"job": job["job"], "phase": "refused_or_read_error", "error": _error(exc)}
        results.append(row)
        print(json.dumps({key: row.get(key) for key in ("job", "phase", "status", "skipped", "error")}))
    _write(args.state.parent / "cancellation_results.json",
           {"schema": "vision_cancellation_batch_v1", "run_id": manifest["run_id"], "checked_at": now(), "jobs": results})
    return int(any(row["phase"] not in {"terminal", "dry_run_validated"} for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
