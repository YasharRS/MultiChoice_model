"""Record preserved CUDA probe evidence and reject previously failed GPU accounts.

The registry is local to this workspace. Missing evidence is explicitly unverified;
quota or a requested T4 never becomes evidence of a real CUDA device.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path

from tools.kaggle_parallel_vision import (
    ROOT, digest, now, prepare_job, safe_output_path, state_lock, validate_batch, write_json,
)

REGISTRY = ROOT.parent / "work/kaggle_parallel_vision/account_gpu_qualification.json"
SCHEMA = "kaggle_account_gpu_qualification_v1"


def read_registry(path):
    if not path.exists():
        return dict(schema=SCHEMA, accounts={})
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if value.get("schema") != SCHEMA or not isinstance(value.get("accounts"), dict):
        raise ValueError("Invalid GPU qualification registry; rebuild it from preserved probe outputs")
    return value


def check_gpu_qualification(job, metadata, path=None):
    if not metadata.get("enable_gpu", True):
        return "not_requested"
    if job.get("stage") == "gpu_account_qualification":
        return "qualification_probe"
    value = read_registry(Path(path) if path is not None else REGISTRY)
    record = value["accounts"].get(job["account"].lower(), {})
    if not record:
        return "unverified"
    if record.get("status") == "failed":
        raise RuntimeError(
            "GPU account " + job["account"] + " failed its last real CUDA qualification; "
            "run and record a new private GPU probe before submitting GPU work"
        )
    if record.get("status") != "passed":
        raise ValueError("Invalid GPU qualification status")
    if record.get("profile") != job["profile"]:
        return "unverified"
    return "previously_passed"


def _timestamp(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Qualification timestamps need a timezone")
    return stamp


def record(jobs_path, state_path, results_path=None, registry_path=None):
    """Import a whole terminal batch, verifying prepared source and file digests."""
    manifest = json.loads(jobs_path.read_text(encoding="utf-8-sig"))
    state = json.loads(state_path.read_text(encoding="utf-8-sig"))
    if results_path is not None:
        result = json.loads(results_path.read_text(encoding="utf-8-sig"))
    else:
        saved_rows = [state.get("jobs", {}).get(j["job"], {}) for j in manifest.get("jobs", [])]
        result = dict(all_collected=bool(saved_rows) and all(r.get("download_status") == "downloaded" for r in saved_rows),
                      accounts=[dict(account=r.get("account"), ref=r.get("ref"), version=r.get("version_number"),
                                     status=r.get("status"), files=r.get("downloads", [])) for r in saved_rows])
    if (manifest.get("schema") != "parallel_vision_jobs_v1"
            or manifest.get("stage") != "gpu_account_qualification"
            or manifest.get("run_id") != state.get("run_id") or result.get("all_collected") is not True):
        raise ValueError("Expected a completely preserved, matching CUDA qualification batch")
    validate_batch(manifest, state)
    rows = result.get("accounts", [])
    if (len(rows) != len(manifest["jobs"])
            or len({r["account"] for r in rows}) != len(rows)):
        raise ValueError("Qualification account coverage differs")
    records = {}
    for job in manifest["jobs"]:
        saved = state["jobs"][job["job"]]
        row = next(r for r in rows if r["account"] == job["account"])
        _, _, fingerprint = prepare_job(job)
        if (type(saved.get("version_number")) is not int or saved["version_number"] != 1
                or saved.get("source_fingerprint") != fingerprint
                or row.get("ref") != job["kernel_slug"]
                or type(row.get("version")) is not int or row["version"] != 1
                or row.get("status") != saved.get("status")):
            raise ValueError("Qualification notebook/version/source identity differs")

        def artifact(name):
            entries = [f for f in row.get("files", []) if f.get("name") == name]
            if len(entries) != 1:
                raise ValueError("Missing or ambiguous qualification artifact: " + name)
            entry = entries[0]
            path = safe_output_path(state_path.parent / "outputs" / job["job"], name)
            if Path(entry["path"]).resolve() != path:
                raise ValueError("Qualification artifact path differs")
            data = path.read_bytes()
            if digest(data) != entry.get("sha256"):
                raise ValueError("Qualification artifact digest differs")
            return data

        raw = artifact("gpu_access_report.json")
        report = json.loads(raw)
        if (report.get("account") != job["account"] or report.get("ref") != job["kernel_slug"]
                or type(report.get("version")) is not int or report["version"] != 1):
            raise ValueError("CUDA report belongs to another account or version")
        status = report.get("status")
        telemetry_sha = None
        devices = []
        if status == "passed" and saved["status"] == "COMPLETE":
            devices = report.get("devices", [])
            if not devices or not all(d.get("float64_passed") is True for d in devices):
                raise ValueError("Missing actual float64 CUDA validation")
            telemetry = artifact("gpu_samples.jsonl")
            telemetry_sha = digest(telemetry)
            samples = [json.loads(line) for line in telemetry.splitlines() if line.strip()]
            device_ids = {d["device"] for d in devices}
            if len(device_ids) != len(devices) or any(type(i) is not int or i < 0 for i in device_ids):
                raise ValueError("Invalid CUDA device identities")
            measured_ids, busy_ids = set(), set()
            for sample in samples:
                if (sample.get("schema") != "wang_gpu_telemetry_v1"
                        or sample.get("source") != "notebook_nvidia_smi"
                        or sample.get("ref") != job["kernel_slug"]
                        or type(sample.get("version_number")) is not int or sample["version_number"] != 1):
                    raise ValueError("GPU sample belongs to another source or version")
                _timestamp(sample["measured_at"])
                for gpu in sample.get("gpus", []):
                    utilization = gpu.get("utilization_percent")
                    if (type(utilization) not in (float, int) or not math.isfinite(utilization)
                            or not 0 <= utilization <= 100):
                        raise ValueError("Invalid GPU utilization measurement")
                    measured_ids.add(gpu["index"])
                    if utilization > 0:
                        busy_ids.add(gpu["index"])
            if not device_ids <= measured_ids or not device_ids <= busy_ids:
                raise ValueError("No measured CUDA activity for every validated device")
        elif not (status == "failed" and saved["status"] == "ERROR"):
            raise ValueError("CUDA result and terminal Kaggle status disagree")
        submitted = saved["submitted_at"]
        _timestamp(submitted)
        records[job["account"].lower()] = dict(
            profile=job["profile"], status=status, ref=job["kernel_slug"], version=1,
            submitted_at=submitted, recorded_at=now(), notebook_sha256=job["notebook_sha256"],
            source_fingerprint=fingerprint, report_sha256=digest(raw), telemetry_sha256=telemetry_sha,
            devices=len(devices), error=report.get("error"),
        )
    path = Path(registry_path) if registry_path is not None else REGISTRY
    with state_lock(path):
        registry = read_registry(path)
        for account, entry in records.items():
            old = registry["accounts"].get(account)
            if old is None or _timestamp(entry["submitted_at"]) >= _timestamp(old["submitted_at"]):
                registry["accounts"][account] = entry
        registry["updated_at"] = now()
        write_json(path, registry)
    return registry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", required=True, type=Path)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--results", type=Path, help="Optional preserved external collection; otherwise use deployment downloads")
    parser.add_argument("--registry", type=Path)
    args = parser.parse_args(argv)
    value = record(args.jobs, args.state, args.results, args.registry)
    print(json.dumps({account: entry["status"] for account, entry in value["accounts"].items()}))


if __name__ == "__main__":
    main()
