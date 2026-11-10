"""Monitor and preserve one registered Wang CUDA smoke notebook."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.backup_vision_outputs import one as backup_one
from tools.kaggle_parallel_vision import error_info, state_lock, status_one, write_json
from tools.vision_artifacts import sha256_file

TERMINAL = {"COMPLETE", "ERROR", "CANCELLED", "CANCEL_ACKNOWLEDGED"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def monitor(jobs_path, state_path):
    jobs_path, state_path = jobs_path.resolve(), state_path.resolve()
    run = state_path.parent
    record = run / "smoke_controller.json"
    terminal = run / "terminal_deployment_01.json"
    audit_path = run / "server_submission_validation_01.json"
    manifest, state, audit = read(jobs_path), read(state_path), read(audit_path)
    job, = manifest["jobs"]
    proof, = audit["jobs"]
    saved = state["jobs"][job["job"]]
    if (manifest["run_id"] != state["run_id"] or run.name != manifest["run_id"]
            or job["stage"] != "column_joint_cuda_reference_smoke"
            or job["account"] != "yasharrs" or saved["version_number"] != 1
            or saved["ref"] != job["kernel_slug"] or proof["ref"] != saved["ref"]
            or proof["version"] != 1 or proof["is_private"] is not True
            or proof["enable_gpu"] is not True
            or proof["source_fingerprint"] != saved["source_fingerprint"]
            or audit["jobs_manifest_sha256"] != sha256_file(jobs_path)):
        raise ValueError("One audited private version-1 smoke is required")
    receipt = {
        "schema": "column_joint_cuda_smoke_controller_v1",
        "pid": os.getpid(),
        "ref": saved["ref"],
        "version": 1,
        "jobs_manifest_sha256": sha256_file(jobs_path),
        "server_audit_sha256": sha256_file(audit_path),
        "status": "monitoring",
        "scientific_candidates_scored": 0,
    }

    def save(**changes):
        receipt.update(changes, updated_at=datetime.now(timezone.utc).isoformat())
        write_json(record, receipt)

    with state_lock(record):
        if record.exists() or terminal.exists():
            raise FileExistsError("Reconcile the existing smoke controller or terminal proof")
        save()
        deadline = time.monotonic() + 5400
        backup_attempts = 0
        last_status = None
        try:
            while time.monotonic() < deadline:
                try:
                    with state_lock(state_path):
                        state = read(state_path)
                        saved = state["jobs"][job["job"]]
                        if saved["version_number"] != 1 or saved["ref"] != job["kernel_slug"]:
                            raise ValueError("Submitted identity changed")
                        saved.update(status_one(job, saved, state_path))
                        write_json(state_path, state)
                except Exception as exc:
                    save(last_poll_error=error_info(exc))
                    time.sleep(45)
                    continue
                status = saved["status"]
                save(exact_status=status, last_poll_error=None)
                if status != last_status:
                    print(json.dumps({"ref": saved["ref"], "version": 1, "status": status}),
                          flush=True)
                    last_status = status
                if status in TERMINAL:
                    backup_attempts += 1
                    try:
                        backup = backup_one(job, saved, run)
                    except Exception as exc:
                        backup = {"backup_complete": False, "error": error_info(exc)}
                    save(backup_attempts=backup_attempts,
                         backup_complete=backup.get("backup_complete", False),
                         backup_error=backup.get("error"))
                    if backup.get("backup_complete") is True:
                        write_json(terminal, state)
                        save(status="terminal_preserved", terminal_sha256=sha256_file(terminal),
                             downloaded_files=backup.get("downloaded_files"))
                        print(json.dumps(receipt), flush=True)
                        return 0
                    if backup_attempts >= 4:
                        save(status="terminal_backup_needs_review")
                        return 1
                time.sleep(45)
            save(status="monitor_window_elapsed")
            return 1
        except Exception as exc:
            save(status="needs_review", error=error_info(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(monitor(args.jobs, args.state))
