"""Read-only binding and resource interpretation for the separate fit benchmark."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re

if __package__:
    from .vision_gpu_telemetry import SCHEMA, validate_telemetry
    from .vision_monitor_signals import _aware, _clean, _events_and_lines
else:
    from vision_gpu_telemetry import SCHEMA, validate_telemetry
    from vision_monitor_signals import _aware, _clean, _events_and_lines


LABELS = {"RUNNING": "Benchmark running", "QUEUED": "Benchmark queued",
          "COMPLETE": "Benchmark finished", "ERROR": "Benchmark failed",
          "READ_ERROR": "Benchmark status unavailable", "UNKNOWN": "Benchmark status unknown",
          "PREPARING": "Benchmark preparing", "NOT_SUBMITTED": "Benchmark not submitted",
          "CANCEL_REQUESTED": "Benchmark cancelling", "CANCEL_ACKNOWLEDGED": "Benchmark cancelled"}


def _unique(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate JSON field")
        value[key] = item
    return value


def _json(text):
    return json.loads(text, object_pairs_hook=_unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def _read(path):
    if path.stat().st_size > 2 * 1024**2:
        raise ValueError("Benchmark monitor metadata is too large")
    value = _json(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("Benchmark metadata must be an object")
    return value


def _version(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def read_benchmark_job(parent_state_path, parent_run_id, *, subdirectory="fit_benchmark"):
    """Return the validated single diagnostic job, or None when none is saved.

    Invalid existing metadata raises ValueError rather than monitoring an
    unverified notebook. No credentials, network calls or state writes occur.
    """
    owners = {"fit_benchmark": "thisisyrs", "fit_benchmark_gpu": "yshahir",
              "fit_benchmark_verified": "thisisyrs"}
    if subdirectory not in owners:
        raise ValueError("Unsupported diagnostic subdirectory")
    owner = owners[subdirectory]
    path = Path(parent_state_path).parent / subdirectory / "deployment.json"
    if not path.is_file():
        return None
    state = _read(path)
    run_id = state.get("run_id")
    if (state.get("schema") != "parallel_vision_deployment_v1"
            or not isinstance(run_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", run_id)
            or not isinstance(state.get("jobs_manifest"), str)):
        raise ValueError("Invalid benchmark deployment metadata")
    manifest = _read(Path(state["jobs_manifest"]))
    jobs, saved = manifest.get("jobs"), state.get("jobs")
    if (manifest.get("schema") != "parallel_vision_jobs_v1"
            or manifest.get("role") != "diagnostic_not_production_evaluation"
            or manifest.get("parent_run_id") != parent_run_id or manifest.get("run_id") != run_id
            or not isinstance(jobs, list) or len(jobs) != 1
            or not isinstance(saved, dict) or set(saved) != {"fit-benchmark"}):
        raise ValueError("Benchmark is not bound to the intended parent run")
    spec, entry = jobs[0], saved["fit-benchmark"]
    ref = owner + "/vision-fit-benchmark-" + run_id
    if (not isinstance(spec, dict) or not isinstance(entry, dict)
            or any(spec.get(key) != value for key, value in
                   {"job": "fit-benchmark", "account": owner, "profile": owner,
                    "run_id": run_id, "parent_run_id": parent_run_id, "kernel_slug": ref}.items())
            or spec.get("role") != "diagnostic"
            or any(entry.get(key) != value for key, value in
                   {"job": "fit-benchmark", "account": owner, "profile": owner, "ref": ref}.items())
            or not _version(entry.get("version_number"))
            or ("version_number" in spec and not _version(spec["version_number"]))
            or entry.get("url", "https://www.kaggle.com/code/" + ref) != "https://www.kaggle.com/code/" + ref
            or spec.get("version_number", entry["version_number"]) != entry["version_number"]):
        raise ValueError("Benchmark notebook/account/version binding differs")
    return spec, entry


def _sample(line, prefix, keys):
    if not line.startswith(prefix) or len(line) >= 260:
        raise ValueError("Unsupported resource log line")
    value = _json(line[len(prefix):])
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError("Unsupported resource sample fields")
    return value


def _host(line, spec, saved, now):
    unavailable = dict(status="unavailable", available=False, source="notebook_psutil",
                       cpu_percent=None, ram_percent=None, reason="No host resource sample received")
    if line is None:
        return unavailable
    try:
        sample = _sample(line, "BENCH_HOST ", {"at", "phase", "cpu_percent", "ram_percent"})
        stamp = _aware(sample["at"]) if isinstance(sample["at"], str) else None
        age = (now - stamp).total_seconds() if stamp else None
        if age is None or age < -5 or not isinstance(sample["phase"], str) or len(sample["phase"]) > 100:
            raise ValueError("Invalid host timestamp or phase")
        for key in ("cpu_percent", "ram_percent"):
            value = sample[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 100:
                raise ValueError("Invalid host percentage")
    except (ValueError, TypeError):
        return {**unavailable, "status": "invalid", "reason": "Invalid host resource sample"}
    return dict(status="stale" if age > 90 else "live", available=age <= 90,
                source="notebook_psutil", identity_validated=True, ref=spec["kernel_slug"],
                version_number=saved["version_number"], measured_at=stamp.isoformat(), age_seconds=max(0, age),
                phase=_clean(sample["phase"]), cpu_percent=sample["cpu_percent"], ram_percent=sample["ram_percent"],
                reason="Host CPU load; not evidence of progress within an individual solver")


def summarize_diagnostic(spec, saved, poll, now=None):
    """Interpret only logs and status bound to the exact submitted version."""
    now = _aware(now) if now is not None else datetime.now(timezone.utc)
    if now is None:
        raise ValueError("now must be timezone aware")
    ref = spec["kernel_slug"]
    owner = spec.get("account")
    url = "https://www.kaggle.com/code/" + ref
    bound = (owner in ("thisisyrs", "yshahir") and spec.get("profile") == owner
             and ref.startswith(owner + "/vision-fit-benchmark-")
             and poll.get("job") == "fit-benchmark" and _version(poll.get("version"))
             and poll.get("version") == saved.get("version_number")
             and _version(saved.get("version_number")) and saved.get("ref", ref) == ref
             and poll.get("account") == owner and poll.get("url") == url)
    status = poll.get("status", "UNKNOWN") if bound else "READ_ERROR"
    if bound and poll.get("error"):
        status = "READ_ERROR"
    if status not in LABELS:
        status = "UNKNOWN"
    result = dict(job="fit-benchmark", status=status, status_label=LABELS[status], url=url,
                  version_number=saved.get("version_number"), last_message=None)
    gpu_line, host_line = None, None
    if bound:
        _events, lines = _events_and_lines(poll)
        for line in lines:
            if line == "BENCH_GPU" or line.startswith("BENCH_GPU "):
                gpu_line = line
            elif line == "BENCH_HOST" or line.startswith("BENCH_HOST "):
                host_line = line
            elif line.startswith(("BENCHMARK ", "BENCHMARK_")):
                result["last_message"] = _clean(line)
    payload = None
    if gpu_line is not None:
        try:
            sample = _sample(gpu_line, "BENCH_GPU ", {"at", "g"})
            if not isinstance(sample["g"], list) or not sample["g"] or any(
                    not isinstance(g, dict) or set(g) != {"i", "u", "m", "t"} for g in sample["g"]):
                raise ValueError("Invalid GPU records")
            payload = dict(schema=SCHEMA, ref=ref, version_number=saved["version_number"],
                           measured_at=sample["at"], source="notebook_nvidia_smi",
                           gpus=[dict(index=g["i"], utilization_percent=g["u"],
                                      memory_used_bytes=g["m"], memory_total_bytes=g["t"]) for g in sample["g"]])
        except (ValueError, TypeError, KeyError):
            payload = {}
    telemetry = validate_telemetry(payload, spec, saved, now=now)
    if gpu_line is None:
        telemetry.update(status="unavailable", reason="No benchmark GPU resource sample received")
    cpu = _host(host_line, spec, saved, now)
    if status != "RUNNING":
        for sample in (telemetry, cpu):
            if sample["status"] == "live":
                sample.update(status="stale", available=False,
                              reason="Last measurement retained; the benchmark is not confirmed running")
    result.update(telemetry=telemetry, cpu=cpu)
    if not bound:
        result["last_message"] = "Benchmark poll does not match the submitted notebook/version"
    return result
