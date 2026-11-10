"""Upload the six registered, own-account column-joint source capsules once.

Each transfer has an independent journal. Unknown dataset-create outcomes are
reconciled by the existing uploader before another create can be attempted.
This script never submits or retries a Kaggle notebook.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from behavioral.pilot.common import read, sha, write
from tools.kaggle_parallel_vision import error_info, state_lock
from tools.upload_private_wang_bundles import upload, validate

EXPECTED = {
    ("3class", "yasharrs"), ("3class", "yshahir"), ("3class", "aahm18766"),
    ("4class", "yasharrshahir"), ("4class", "ibrainbytes"), ("4class", "barekati77"),
}


def run(manifest_path: Path, state_path: Path) -> dict:
    manifest_path, state_path = manifest_path.resolve(), state_path.resolve()
    manifest = read(manifest_path)
    jobs = manifest["jobs"]
    found = {(job["tasks"][0], job["account"]) for job in jobs}
    if (not isinstance(manifest.get("run_id"), str)
            or re.fullmatch(r"column-joint-\d{8}t\d{6}z", manifest["run_id"]) is None
            or manifest.get("stage") != "precontrast_column_joint_native_optimization"
            or len(jobs) != 6 or found != EXPECTED):
        raise ValueError("Unexpected run or account allocation; refusing private source upload")
    for job in jobs:
        if (job.get("bundle_input", {}).get("is_private") is not True
                or job["bundle_input"]["ref"].split("/")[0] != job["account"]
                or job.get("raw_human_records_included") is not False
                or job.get("human_data_uploaded") is not False):
            raise ValueError("Only private, own-account code capsules without raw humans are allowed")
        validate(job)

    state_path.parent.mkdir(parents=True, exist_ok=True)
    journals = state_path.parent / "private_sources"
    journals.mkdir(exist_ok=True)
    identity = dict(schema="column_joint_source_upload_v1", run_id=manifest["run_id"],
                    jobs_manifest=str(manifest_path), jobs_manifest_sha256=sha(manifest_path),
                    status="running", pid=os.getpid(), jobs={}, updated_at=datetime.now(timezone.utc).isoformat(),
                    notebook_submissions=0)
    with state_lock(state_path):
        if state_path.exists():
            old = read(state_path)
            if old.get("jobs_manifest_sha256") != identity["jobs_manifest_sha256"]:
                raise ValueError("Existing upload controller is bound to a different manifest")
            if old.get("status") == "running":
                raise RuntimeError("An upload controller is already recorded as running")
            identity["previous_status"] = old.get("status")
        write(state_path, identity)

    def one(job):
        journal = journals / f"{job['job']}.json"
        try:
            result = upload(job, journal)
            return job["job"], dict(account=job["account"], ref=result["ref"], status=result["status"],
                                    journal=str(journal.resolve()))
        except Exception as exc:
            return job["job"], dict(account=job["account"], ref=job["bundle_input"]["ref"],
                                    status="needs_cause_review", error=error_info(exc), journal=str(journal.resolve()))

    outcomes = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(one, job) for job in jobs]
        for future in as_completed(futures):
            name, result = future.result()
            outcomes[name] = result
            current = read(state_path)
            current["jobs"] = outcomes
            current["status"] = "uploading"
            current["updated_at"] = datetime.now(timezone.utc).isoformat()
            write(state_path, current)
            print({"job": name, **result}, flush=True)

    final = read(state_path)
    final["jobs"] = {job["job"]: outcomes[job["job"]] for job in jobs}
    final["status"] = "ready" if all(row["status"] == "ready_private_v1" for row in final["jobs"].values()) else "needs_cause_review"
    final["updated_at"] = datetime.now(timezone.utc).isoformat()
    write(state_path, final)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.jobs, args.state)
    print({"status": result["status"], "ready": sum(x["status"] == "ready_private_v1" for x in result["jobs"].values()),
           "total": len(result["jobs"]), "notebook_submissions": 0})
    raise SystemExit(0 if result["status"] == "ready" else 2)
