"""Finite exact-version native wave; no parameter proposals or behavioral fits."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import account_client, get_existing, prepare_job, safe_message, state_lock, write_json
from tools.kaggle_account_quota import query as quota
from tools.protected_kinetic_api import bind, read, sha
from tools.run_goal37_temporal import complete_inventory

WORK = ROOT.parent / "work"
NUMERICAL = WORK / "vision_runtime/Scripts/python.exe"
WEIGHTS = WORK / "kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights"
TERMINAL = {"COMPLETE", "ERROR", "CANCELLED", "CANCEL_ACKNOWLEDGED"}
EXECUTION_SOURCES = (
    "tools/run_goal37_recurrence_native.py", "tools/run_goal37_temporal.py",
    "tools/upload_private_wang_bundles.py", "tools/kaggle_parallel_vision.py",
    "tools/verify_private_gpu_submission.py", "tools/backup_vision_outputs.py",
    "tools/collect_goal37_recurrence.py",
)


def checked(binding):
    path = Path(binding["path"]).resolve(strict=True)
    if bind(path) != binding:
        raise ValueError("Immutable dependency changed: " + path.name)
    return path


def prepare(path):
    prep = read(path)
    if prep.get("schema") != "goal37_recurrence_offline_preparation_v1" or prep.get("status") != "prepared_not_submitted":
        raise ValueError("An immutable recurrence preparation is required")
    manifest_path = checked(prep["jobs_manifest"])
    manifest = read(manifest_path)
    registration = read(checked(prep["registration"]))
    checked(prep["requests"])
    for name, digest in registration["source_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Registered scientific source changed: " + name)
    checked(registration["goal"])
    checked(registration["protocol"])
    for anchor in registration["anchors"].values():
        checked(anchor["measurement"])
        checked(anchor["independent_review"])
    checked(prep["collector"])
    state_path = Path(prep["state"]["path"]).resolve()
    jobs = manifest["jobs"]
    if (manifest["stage"] != "research_goal37_recurrence_interaction" or not 1 <= len(jobs) <= 6
            or len({j["account"] for j in jobs}) != len(jobs)
            or state_path.parent.parent != WORK / "kaggle_parallel_vision"
            or state_path.parent.name != manifest["run_id"]):
        raise ValueError("Registered wave or account ownership differs")
    preflight_path = Path(prep["independent_preflight_path"]).resolve()
    if preflight_path != state_path.parent / "secondary_offline_input_review_01.json":
        raise ValueError("Independent preflight must be beside its native preparation")
    preflight = read(preflight_path)
    if (preflight.get("status") != "verified_not_submitted"
            or preflight.get("preparation") != bind(path)
            or preflight.get("jobs_manifest") != prep["jobs_manifest"]
            or preflight.get("prepared_state") != prep["state"]
            or preflight.get("source_bundles") != prep["source_bundles"]
            or preflight.get("requests") != prep["requests"]
            or preflight.get("registration") != prep["registration"]):
        raise ValueError("Independent input and native-plan preflight is required")
    for job in jobs:
        prepare_job(job)
        if (job["required_nvcc_version"] != "12.8.93"
                or sha(job["bundle_path"]) != job["bundle_sha256"]
                or job.get("snn_training") is not False or job.get("human_data_uploaded") is not False):
            raise ValueError("Frozen native source/runtime/privacy contract differs")
    return prep, manifest_path, manifest, state_path


def run(preparation):
    preparation = Path(preparation).resolve()
    prep, jobs_path, manifest, state_path = prepare(preparation)
    work, jobs = state_path.parent, manifest["jobs"]
    controller = work / "recurrence_native_controller.json"
    closure = {name: sha(ROOT / name) for name in EXECUTION_SOURCES}
    with state_lock(controller):
        if controller.exists():
            record = read(controller)
            if record.get("preparation") != bind(preparation) or record.get("source_sha256") != closure:
                raise ValueError("Resume requires the same preparation and execution source")
            if record.get("status") == "native_bank_verified":
                checked(record["native_bank"])
                return 0
            if any(a.get("status") in ("started", "outer_watchdog_unknown_child") for a in record["attempts"]):
                raise RuntimeError("A prior child requires process and remote-state reconciliation")
            if record.get("submission_intent") and any(
                    read(state_path)["jobs"][j["job"]].get("version_number") != 1 for j in jobs):
                raise RuntimeError("Reconcile every ambiguous submission before continuing")
        else:
            if bind(state_path) != prep["state"]:
                raise ValueError("Initial prepared state changed before execution")
            record = dict(schema="goal37_finite_recurrence_native_execution_v1", preparation=bind(preparation),
                          registration=prep["registration"], source_sha256=closure, attempts=[],
                          independent_preflight=bind(prep["independent_preflight_path"]),
                          submission_intent=False, prior_costs=read(checked(prep["registration"]))["prior_costs"],
                          started_at=datetime.now(timezone.utc).isoformat(), goal_complete=False)

        def stamp(status, **fields):
            record.update(status=status, pid=os.getpid(), updated_at=datetime.now(timezone.utc).isoformat(), **fields)
            write_json(controller, record)
            print(json.dumps(dict(status=status, **fields)), flush=True)

        def call(operation, script, arguments, *, numerical=False):
            if any(sha(ROOT / name) != digest for name, digest in closure.items()):
                raise ValueError("A bound controller source changed during execution")
            n = len(record["attempts"]) + 1
            log = work / (f"execution-{n:03d}-" + operation + ".log")
            command = [str(NUMERICAL) if numerical else sys.executable, "-B", "-X", "utf8", "-m", "tools." + script]
            command += list(map(str, arguments))
            attempt = dict(name=operation, command=command, log=str(log), status="started",
                           started_at=datetime.now(timezone.utc).isoformat())
            record["attempts"].append(attempt)
            write_json(controller, record)
            start = time.monotonic()
            environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                               NUMEXPR_NUM_THREADS="1", PYTHONUTF8="1")
            with log.open("x", encoding="utf-8") as stream:
                child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                                         shell=False, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
                attempt["pid"] = child.pid
                write_json(controller, record)
                watchdog = 1800 if numerical else 1200 if script in ("backup_vision_outputs", "upload_private_wang_bundles") else 300
                try:
                    code = child.wait(timeout=watchdog)
                except subprocess.TimeoutExpired:
                    attempt.update(status="outer_watchdog_unknown_child", wall_seconds=time.monotonic() - start,
                                   child_stopped=False)
                    write_json(controller, record)
                    raise RuntimeError("Observe this same child and exact remote versions before any resume")
            attempt.update(status="terminal", exit_code=code, wall_seconds=time.monotonic() - start)
            write_json(controller, record)
            return code

        def step(operation, script, arguments, **kwargs):
            if call(operation, script, arguments, **kwargs):
                raise RuntimeError("Preserved execution step needs cause review: " + operation)

        try:
            args = ["--jobs", jobs_path, "--state", state_path]
            if not record["submission_intent"]:
                saved = read(state_path)
                if any(saved["jobs"][j["job"]].get("version_number") is not None for j in jobs):
                    raise RuntimeError("An unexpected existing version requires reconciliation")
                remaining = prep.get("remaining_forecast_bytes_including_512MiB_save_reserve",
                                     prep["forecast_bytes_including_512MiB_save_reserve"])
                if remaining < len(jobs) * 65 * 2**20 + 512 * 2**20:
                    raise ValueError("Keep the full published-output allowance and save reserve")
                if shutil.disk_usage(work).free < remaining:
                    stamp("storage_required_before_submission")
                    return 2
                with ThreadPoolExecutor(max_workers=3) as pool:
                    allowances = list(pool.map(lambda j: quota(j["account"], j["profile"]), jobs))
                write_json(work / "account_quota_before_submission.json", allowances)
                if any(q.get("remaining_hours") is None or q["remaining_hours"] < 1.5 for q in allowances):
                    stamp("quota_required_before_submission")
                    return 2
                for job in jobs:
                    with account_client(job) as client:
                        if get_existing(client, job) is not None:
                            raise RuntimeError("An exact notebook already exists before this execution intent")
                stamp("private_source_upload")
                step("private-source", "upload_private_wang_bundles", ["--jobs", jobs_path, "--state-root", work / "source_uploads"])
                step("private-account-preflight", "kaggle_parallel_vision", [*args, "--action", "preflight"])
                stamp("submitting_once", submission_intent=True)
                step("submit-once", "kaggle_parallel_vision", [*args, "--action", "submit"])
            official = work / "server_submission_validation_01.json"
            if not official.exists():
                step("official-source-audit", "verify_private_gpu_submission", [*args, "--output", official])
            stamp("monitoring_exact_versions", refs=[j["kernel_slug"] for j in jobs])
            previous, count = None, 0
            deadline = time.monotonic() + 24 * 3600
            while time.monotonic() < deadline:
                count += 1
                call("exact-status", "kaggle_parallel_vision", [*args, "--action", "status"])
                saved = read(state_path)
                statuses = {j["job"]: saved["jobs"][j["job"]].get("status") for j in jobs}
                if statuses != previous:
                    stamp("monitoring_exact_versions", exact_statuses=statuses)
                    previous = statuses
                if count % 3 == 0 or all(s in TERMINAL for s in statuses.values()):
                    call("all-artifact-backup", "backup_vision_outputs", [*args, "--input-weights-root", WEIGHTS])
                if all(s in TERMINAL for s in statuses.values()):
                    break
                time.sleep(60)
            if not all(saved["jobs"][j["job"]].get("status") in TERMINAL for j in jobs):
                stamp("observation_watchdog_preserved_remote_work")
                return 2
            if not all(complete_inventory(work, j, saved["jobs"][j["job"]]) for j in jobs):
                stamp("terminal_downloads_incomplete")
                return 2
            terminal = work / "terminal_deployment_01.json"
            if not terminal.exists():
                write_json(terminal, saved)
            if not all(saved["jobs"][j["job"]]["status"] == "COMPLETE" for j in jobs):
                stamp("technical_failure_preserved", terminal=bind(terminal))
                return 2
            bank = work / "verified_01/comparison.json"
            if not bank.exists():
                step("independent-native-collection", "collect_goal37_recurrence",
                     ["--jobs", jobs_path, "--state", terminal, "--server", official, "--output", bank.parent], numerical=True)
            # Scientific nominal failures are verified bank entries with no image score.
            stamp("native_bank_verified", native_bank=bind(bank))
            return 0
        except Exception as exc:
            stamp("needs_cause_review", error=safe_message(exc))
            return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.execute:
        raise SystemExit(run(args.preparation))
    _, jobs, manifest, _ = prepare(args.preparation)
    print(json.dumps(dict(status="registered_native_wave_verified", jobs_manifest=str(jobs), jobs=len(manifest["jobs"]), new_submissions=0)))


if __name__ == "__main__":
    main()
