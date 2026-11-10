"""Execute, preserve and score one registered paired temporal Wang experiment."""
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

from tools.kaggle_parallel_vision import (
    account_client, get_existing, prepare_job, safe_message, state_lock, write_json,
)
from tools.kaggle_account_quota import query as quota
from tools.protected_kinetic_api import bind, read, sha

WORK = ROOT.parent / "work"
NUMERICAL = WORK / "vision_runtime/Scripts/python.exe"
WEIGHTS = WORK / "kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights"
TERMINAL = {"COMPLETE", "ERROR", "CANCELLED", "CANCEL_ACKNOWLEDGED"}
EXECUTION_SOURCES = (
    "tools/run_goal37_temporal.py", "tools/score_goal37_temporal.py",
    "tools/upload_private_wang_bundles.py", "tools/kaggle_parallel_vision.py",
    "tools/verify_private_gpu_submission.py", "tools/backup_vision_outputs.py",
    "tools/collect_goal37_temporal_contrast.py",
)


def checked(spec):
    path = Path(spec["path"]).resolve()
    if bind(path) != spec:
        raise ValueError("Immutable preparation dependency changed: " + path.name)
    return path


def prepare(path):
    prep = read(path)
    if prep.get("schema") != "goal37_temporal_offline_preparation_v1" or prep.get("status") != "prepared_not_submitted":
        raise ValueError("Exact Goal37 temporal preparation required")
    manifest_path = checked(prep["jobs_manifest"])
    manifest = read(manifest_path)
    registration = read(checked(prep["registration"]))
    for binding in registration["source_bindings"]:
        checked(binding)
    checked(registration["goal"])
    checked(registration["parent_jobs"])
    checked(registration["protocol"])
    checked(prep["parent_verified_bank"])
    checked(prep["source_bundle"])
    checked(prep["collector"])
    state_path = Path(prep["state"]["path"]).resolve()
    state = read(state_path)
    jobs = manifest["jobs"]
    review_path = state_path.parent / "secondary_offline_input_review_01.json"
    review = read(review_path)
    if (review.get("schema") != "goal37_secondary_offline_input_review_v1"
            or review.get("status") != "verified_not_submitted"
            or review.get("jobs_manifest") != prep["jobs_manifest"]
            or review.get("source_bundle") != prep["source_bundle"]
            or review.get("prepared_state") != prep["state"]
            or len(review.get("checks", [])) != 3
            or sum(r["data_paths"] for r in review["checks"]) != 300
            or not all(r["physical_streams_match_parent"] for r in review["checks"])):
        raise ValueError("Independent full input and shard review required before release")
    if (manifest["stage"] != "research_goal37_temporal_contrast" or len(jobs) != 3
            or state_path.parent.parent != WORK / "kaggle_parallel_vision"
            or state_path.parent.name != manifest["run_id"] or state["run_id"] != manifest["run_id"]
            or {j["account"] for j in jobs} != {"yasharrs", "yshahir", "aahm18766"}
            or prep["new_native_paths"] != 300 or sum(j["new_native_image_paths"] for j in jobs) != 300
            or any(j["goal37_registration"] != prep["registration"] for j in jobs)):
        raise ValueError("Goal37 task, shards or prospective experiment identity differs")
    for job in jobs:
        prepare_job(job)
        if job["required_nvcc_version"] != "12.8.93" or sha(job["bundle_path"]) != job["bundle_sha256"]:
            raise ValueError("Registered pinned runtime or source bundle changed")
    return prep, manifest_path, manifest, state_path


def complete_inventory(work, job, saved):
    path = work / "artifact_inventory" / (job["job"] + ".json")
    if not path.is_file():
        return False
    value = read(path)
    return (value.get("backup_complete") is True and value.get("listing_stale") is not True
            and value.get("ref") == saved.get("ref") == job["kernel_slug"]
            and value.get("version_number") == saved.get("version_number") == 1
            and value.get("session_status") == saved.get("status"))


def run(preparation):
    preparation = Path(preparation).resolve()
    prep, manifest_path, manifest, state_path = prepare(preparation)
    jobs, work = manifest["jobs"], state_path.parent
    controller = work / "goal37_temporal_controller.json"
    registration = prep["registration"]
    source_hashes = {name: sha(ROOT / name) for name in EXECUTION_SOURCES}
    with state_lock(controller):
        if controller.exists():
            record = read(controller)
            if record.get("preparation") != bind(preparation) or record.get("registration") != registration:
                raise ValueError("Cannot resume another native experiment")
            if record.get("source_sha256") != source_hashes:
                raise ValueError("Resume requires the original execution and scoring programs")
            if record.get("status") == "TRAIN_review_ready":
                checked(record["native_bank"])
                checked(record["choice_review"])
                checked(record["observer_review"])
                return 0
            if any(a.get("status") in ("started", "outer_watchdog_unknown_child") for a in record["attempts"]):
                raise RuntimeError("A prior child process requires reconciliation before native-controller resume")
            if record.get("submission_intent") and any(
                    read(state_path)["jobs"][j["job"]].get("version_number") != 1 for j in jobs):
                raise RuntimeError("Prior submission outcome requires exact remote reconciliation before resume")
        else:
            if bind(state_path) != prep["state"]:
                raise ValueError("Initial prepared state changed before the first execution intent")
            record = dict(schema="finite_goal37_temporal_native_execution_v1", preparation=bind(preparation),
                          registration=registration, started_at=datetime.now(timezone.utc).isoformat(),
                          independent_preflight=bind(work / "secondary_offline_input_review_01.json"),
                          prior_costs=read(checked(registration))["prior_costs"],
                          submission_intent=False, attempts=[], goal_complete=False, source_sha256=source_hashes)

        def stamp(status, **values):
            record.update(status=status, pid=os.getpid(), updated_at=datetime.now(timezone.utc).isoformat(), **values)
            write_json(controller, record)
            print(json.dumps(dict(status=status, **values)), flush=True)

        def call(name, script, arguments, numerical=False):
            if any(sha(ROOT / name) != digest for name, digest in record["source_sha256"].items()):
                raise ValueError("A bound execution source changed while the controller was running")
            number = len(record["attempts"]) + 1
            log = work / (f"execution-{number:03d}-" + name + ".log")
            command = [str(NUMERICAL) if numerical else sys.executable, "-B", "-X", "utf8", "-m", "tools." + script]
            command += list(map(str, arguments))
            started = time.monotonic()
            attempt = dict(name=name, command=command, log=str(log), status="started",
                           started_at=datetime.now(timezone.utc).isoformat())
            record["attempts"].append(attempt)
            write_json(controller, record)
            environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1")
            with log.open("x", encoding="utf-8") as stream:
                child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream,
                                         stderr=subprocess.STDOUT, shell=False,
                                         creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
                attempt["pid"] = child.pid
                write_json(controller, record)
                watchdog = 1800 if numerical else 900 if script in ("backup_vision_outputs", "upload_private_wang_bundles") else 240
                try:
                    code = child.wait(timeout=watchdog)
                except subprocess.TimeoutExpired:
                    attempt.update(status="outer_watchdog_unknown_child", wall_seconds=time.monotonic() - started,
                                   child_stopped=False)
                    write_json(controller, record)
                    raise RuntimeError("Operational child watchdog reached. Preserve and reconcile its process and exact remote versions.")
            attempt.update(status="terminal", exit_code=code, wall_seconds=time.monotonic() - started)
            write_json(controller, record)
            return code

        def step(name, script, arguments, numerical=False):
            if call(name, script, arguments, numerical):
                raise RuntimeError("Preserved technical step needs cause review: " + name)

        try:
            args = ["--jobs", manifest_path, "--state", state_path]
            saved = read(state_path)
            if not record["submission_intent"]:
                if any(saved["jobs"][j["job"]].get("version_number") is not None for j in jobs):
                    raise ValueError("Unregistered or already submitted exact notebook requires reconciliation")
                if shutil.disk_usage(work).free < prep["forecast_bytes_including_512MiB_save_reserve"]:
                    stamp("storage_required_before_submission")
                    return 2
                with ThreadPoolExecutor(max_workers=3) as pool:
                    allowances = list(pool.map(lambda j: quota(j["account"], j["profile"]), jobs))
                if any(q.get("remaining_hours") is None or q["remaining_hours"] < 0.5 for q in allowances):
                    stamp("quota_required_before_submission", account_quota=allowances)
                    return 2
                write_json(work / "account_quota_before_submission.json", allowances)
                for job in jobs:
                    with account_client(job) as client:
                        if get_existing(client, job) is not None:
                            raise ValueError("An exact notebook already exists before this submission intent")
                stamp("private_source_upload")
                step("private-sources", "upload_private_wang_bundles", ["--jobs", manifest_path, "--state-root", work / "source_uploads"])
                step("account-preflight", "kaggle_parallel_vision", [*args, "--action", "preflight"])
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
                if count % 3 == 0 or all(status in TERMINAL for status in statuses.values()):
                    call("all-artifact-backup", "backup_vision_outputs", [*args, "--input-weights-root", WEIGHTS])
                if all(status in TERMINAL for status in statuses.values()):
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
            verified = work / "verified_01/comparison.json"
            if not verified.exists():
                step("independent-native-collection", "collect_goal37_temporal_contrast",
                     ["--jobs", manifest_path, "--state", terminal, "--server", official, "--output", verified.parent], True)
            review = work / "ownTRAIN_review_01/choice_result.json"
            if not review.exists():
                step("choice-and-qualified-observers", "score_goal37_temporal",
                     ["--registration", checked(registration), "--bank", verified, "--output", review.parent, "--calibrate"], True)
            observers = work / "ownTRAIN_review_01/observer_result.json"
            stamp("TRAIN_review_ready", native_bank=bind(verified), choice_review=bind(review), observer_review=bind(observers))
            return 0
        except Exception as exc:
            stamp("needs_cause_review", error=safe_message(exc))
            return 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.execute:
        raise SystemExit(run(args.preparation))
    prep, jobs, manifest, state = prepare(args.preparation)
    print(json.dumps(dict(status="registered_native_plan_verified", jobs_manifest=str(jobs),
                          data_paths=prep["new_native_paths"], new_submissions=0, goal_complete=False)))
