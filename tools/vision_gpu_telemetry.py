"""Validate optional live GPU measurements without inventing API telemetry.

The installed Kaggle API connection exposes job status and logs, not live GPU
utilization. A separate authenticated resource reader or an in-notebook
``nvidia-smi`` publisher must supply a measurement file. This module only reads
that file; it never launches work, opens credentials, or writes state.

A sample uses ``schema='vision_gpu_telemetry_v1'``, ``ref='owner/kernel-slug'``,
``version_number=1``, an absolute timezone-aware ``measured_at``, a ``source`` of
``notebook_nvidia_smi`` or ``kaggle_resource_usage``, and a list of GPU records.
File modification time and dashboard polling time are never measurement times.
Even a valid zero GPU percentage does not establish whether CPU fitting advances.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re


SCHEMA = "vision_gpu_telemetry_v1"
LIVE_SOURCES = {"notebook_nvidia_smi", "kaggle_resource_usage"}
MAX_SAMPLE_BYTES = 256 * 1024
MAX_GPUS = 32
FUTURE_TOLERANCE_SECONDS = 5
UNAVAILABLE_REASON = (
    "Live GPU use is not exposed by the current Kaggle API connection; "
    "no authenticated measurement has been supplied."
)
ANSI = re.compile(r"\x1b\][^\x07]*(?:\x07|\x1b\\)|\x1b\[[0-?]*[ -/]*[@-~]")
CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def _clock(value):
    value = datetime.now(timezone.utc) if value is None else value
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError("now must be a timezone-aware datetime")
    return value.astimezone(timezone.utc)


def _positive_limit(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("max_age_seconds must be finite and positive")
    return float(value)


def _timestamp(value):
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.astimezone(timezone.utc) if parsed.tzinfo is not None else None


def _base(spec, saved, status="unavailable", reason=UNAVAILABLE_REASON):
    return dict(status=status, available=False, identity_validated=False,
                ref=spec.get("kernel_slug"), version_number=saved.get("version_number"),
                source=None, measured_at=None, age_seconds=None, gpus=[], reason=reason)


def _integer(value, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError("Expected an integer in the allowed range")
    return value


def _optional_bytes(value):
    return None if value is None else _integer(value)


def _gpu_name(value):
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("GPU name must be a string")
    value = CONTROL.sub("", ANSI.sub("", value)).strip()
    value = re.sub(r"(?i)\bKGAT_[a-z0-9._-]+|\bBearer\s+\S+", "[redacted]", value)
    return value[:80] or None


def _gpu_record(item):
    if not isinstance(item, dict):
        raise ValueError("GPU records must be objects")
    index = _integer(item.get("index"))
    if index > 1023:
        raise ValueError("GPU index is invalid")
    usage = item.get("utilization_percent")
    if usage is not None:
        if isinstance(usage, bool) or not isinstance(usage, (int, float)) or not math.isfinite(usage) or not 0 <= usage <= 100:
            raise ValueError("GPU utilization must be between zero and one hundred")
        usage = float(usage)
    used = _optional_bytes(item.get("memory_used_bytes"))
    total = _optional_bytes(item.get("memory_total_bytes"))
    if total is not None and (total == 0 or used is not None and used > total):
        raise ValueError("GPU memory values are inconsistent")
    return dict(index=index, name=_gpu_name(item.get("name")),
                utilization_percent=usage, memory_used_bytes=used, memory_total_bytes=total)


def validate_telemetry(payload, job_spec, deployment_entry, *, now=None, max_age_seconds=90):
    """Return fresh, stale or unavailable evidence for the exact submitted version.

    ``available`` is true only for a fresh sample from one of the supported
    machine-reading sources. Manual observations can be retained as evidence,
    but are deliberately not labelled live. GPU values missing from a sample
    remain ``None``; an accelerator request never creates a zero-use reading.
    """
    now, limit = _clock(now), _positive_limit(max_age_seconds)
    result = _base(job_spec, deployment_entry)
    try:
        expected_ref = job_spec.get("kernel_slug")
        expected_version = _integer(deployment_entry.get("version_number"), minimum=1)
        if not isinstance(expected_ref, str) or not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", expected_ref):
            raise ValueError("Invalid expected notebook identity")
        if deployment_entry.get("ref", expected_ref) != expected_ref:
            raise ValueError("Deployment and assigned notebook identities differ")
        if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
            raise ValueError("Unsupported telemetry sample")
        if payload.get("ref") != expected_ref or _integer(payload.get("version_number"), minimum=1) != expected_version:
            raise ValueError("Telemetry belongs to another notebook or version")
        measured = _timestamp(payload.get("measured_at"))
        if measured is None:
            raise ValueError("A timezone-aware measurement timestamp is required")
        age = (now - measured).total_seconds()
        if age < -FUTURE_TOLERANCE_SECONDS:
            raise ValueError("Telemetry timestamp is in the future")
        source = payload.get("source")
        if source not in LIVE_SOURCES | {"manual_observation"}:
            raise ValueError("Telemetry source is unsupported")
        raw_gpus = payload.get("gpus")
        if not isinstance(raw_gpus, list) or len(raw_gpus) > MAX_GPUS:
            raise ValueError("GPU records must be a bounded list")
        gpus = [_gpu_record(item) for item in raw_gpus]
        if len({gpu["index"] for gpu in gpus}) != len(gpus):
            raise ValueError("Duplicate GPU indices")
    except (ValueError, TypeError):
        return _base(job_spec, deployment_entry, "invalid", "GPU sample is invalid or does not match this submitted version.")
    result.update(identity_validated=True, source=source, measured_at=measured.isoformat(),
                  age_seconds=max(0.0, age), gpus=gpus)
    if age > limit:
        result.update(status="stale", reason="The last GPU measurement is stale; it is not current usage.")
    elif source == "manual_observation":
        result.update(reason="Manual observations are not a live telemetry feed.")
    elif not gpus or all(gpu["utilization_percent"] is None and gpu["memory_used_bytes"] is None for gpu in gpus):
        result.update(reason="The fresh sample contains no GPU usage measurements.")
    else:
        result.update(status="live", available=True,
                      reason="Fresh GPU measurements received; GPU use does not establish CPU solver progress.")
    return result


def default_telemetry_path(state_path, job_spec):
    """Derive a read-only per-job location without creating any directory."""
    job = job_spec.get("job")
    if not isinstance(job, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", job):
        raise ValueError("Unsafe job identifier")
    return Path(state_path).parent / "telemetry" / (job + ".json")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("Non-finite JSON value")


def read_telemetry(job_spec, deployment_entry, path=None, *, now=None, max_age_seconds=90):
    """Read a publisher file only; absent data is explicitly unavailable."""
    now, limit = _clock(now), _positive_limit(max_age_seconds)
    if path is None:
        return _base(job_spec, deployment_entry)
    try:
        path = Path(path)
        if not path.is_file():
            return _base(job_spec, deployment_entry)
        if path.stat().st_size > MAX_SAMPLE_BYTES:
            return _base(job_spec, deployment_entry, "invalid", "GPU measurement file exceeds the size limit.")
        payload = json.loads(path.read_text(encoding="utf-8-sig"),
                             object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (OSError, UnicodeError):
        return _base(job_spec, deployment_entry, "unavailable", "The GPU measurement file cannot currently be read.")
    except (ValueError, TypeError):
        return _base(job_spec, deployment_entry, "invalid", "GPU measurement file is malformed.")
    return validate_telemetry(payload, job_spec, deployment_entry, now=now, max_age_seconds=limit)
