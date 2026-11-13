"""Submit once, reconcile exact state, and preserve the Goal47 native worker."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from tools.column_joint_source import verify_notebook_job
from tools.kaggle_account_quota import query as quota
from tools.kaggle_parallel_vision import (
    account_client, adopt_existing, get_existing, prepare_job, safe_message, state_lock, write_json,
)
from tools.protected_kinetic_api import bind, read, sha
from tools.run_goal37_recurrence_native import ROOT, TERMINAL, WEIGHTS, checked
from tools.run_goal37_temporal import complete_inventory
from tools.upload_private_wang_bundles import validate


SCHEMA = "goal47_regional_timing_native_controller_v1"
PREPARATION = "goal47_regional_timing_native_preparation_v1"
REVIEW = "goal47_regional_timing_native_package_review_v1"
SOURCES = (
    "tools/run_goal47_regional_timing_native.py", "tools/kaggle_parallel_vision.py",
    "tools/kaggle_account_quota.py", "tools/upload_private_wang_bundles.py",
    "tools/verify_private_gpu_submission.py", "tools/backup_vision_outputs.py", "tools/vision_artifacts.py",
)


def require(value, detail):
    if not value:
        raise ValueError(detail)


def utc():
    return datetime.now(timezone.utc).isoformat()


def check(preparation, digest):
    require(sha(preparation) == digest, "Use the exact immutable Goal47 preparation")
    prep = read(preparation)
    jobs_path = checked(prep["jobs_manifest"])
    job, = read(jobs_path)["jobs"]
    task = prep["task"]
    account, profile = {"3class": ("yasharrs", "yasharrs"), "4class": ("yasharrshahir", "personal")}[task]
    count = 30 * int(task[0])
    require(prep["schema"] == PREPARATION and prep["status"] == "prepared_not_submitted"
            and job["tasks"] == [task] and job["new_native_image_paths"] == count
            and (job["account"], job["profile"]) == (account, profile)
            and job["required_GPU_workers"] == 2 and job["expected_version_number"] == 1
            and job["human_data_uploaded"] is False and job["physical_rate_mixture"] == .5
            and job["native_plan"]["coverage"]["panel_phase"] == "screen",
            "Registered screen coverage or worker allocation changed")
    work = Path(prep["state"]["path"]).parent
    review_path = work / "offline_package_review_01.json"
    review = read(review_path)
    require(review["schema"] == REVIEW and review["status"] == "verified"
            and review["preparation"] == bind(preparation) and review["task"] == task
            and review["native_data_paths"] == count and review["canonical_batches"] == len(job["native_plan"]["batches"])
            and review["same_seed_and_slot_verified"] is True and review["raw_human_rows_included"] is False,
            "Exact local package and protected physical rates must be verified before submission")
    for ref in (prep["panel"], prep["rate_package"], prep["portable_rates"], prep["input_review"],
                prep["protected_plan"], prep["goal"], *prep["prior_costs"]):
        checked(ref)
    require(checked(prep["kernel_metadata"][job["job"]]) == Path(job["directory"]) / "kernel-metadata.json",
            "Wrong private kernel metadata")
    verify_notebook_job(checked(prep["notebook"]), job)
    validate(job)
    prepare_job(job)
    return prep, jobs_path, job, bind(review_path)


def run(preparation, digest):
    prep, jobs, job, package_review = check(preparation, digest)
    state = Path(prep["state"]["path"])
    work = state.parent
    control = work / "goal47_native_controller.json"
    hashes = {name: sha(ROOT / name) for name in SOURCES}
    with state_lock(work.parent / ("goal47_native_"+job["account"])), state_lock(control):
        if control.exists():
            record = read(control)
            require(record["preparation"] == bind(preparation) and record["execution_sources"] == hashes
                    and record["package_review"] == package_review, "Resume requires original source bytes and controller")
            require(all(a["status"] == "terminal" for a in record["attempts"]),
                    "Reconcile the existing child before any retry")
            if record["status"] in ("native_artifacts_preserved", "technical_failure_preserved"):
                checked(record["terminal"])
                return 0 if record["status"] == "native_artifacts_preserved" else 2
        else:
            require(bind(state) == prep["initial_state"], "Initial unsubmitted state changed")
            record = dict(schema=SCHEMA, preparation=bind(preparation), execution_sources=hashes,
                          package_review=package_review, attempts=[], prior_costs=prep["prior_costs"],
                          submission_intent=False, started_at=utc(), goal_complete=False)

        def stamp(status, **fields):
            record.update(status=status, updated_at=utc(), pid=os.getpid(), **fields)
            write_json(control, record)
            print(json.dumps(dict(status=status, **fields)), flush=True)

        def call(label, module, *arguments, allow_error=False):
            require(all(sha(ROOT/name) == digest for name, digest in hashes.items()), "Bound operational source changed")
            log = work / f"execution-{len(record['attempts']) + 1:04d}-{label}.log"
            attempt = dict(action=label, status="started", log=str(log), started_at=utc())
            record["attempts"].append(attempt)
            write_json(control, record)
            start = time.monotonic()
            with log.open("x", encoding="utf-8") as stream:
                child = subprocess.Popen([sys.executable, "-B", "-X", "utf8", "-m", "tools."+module, *map(str, arguments)],
                                         cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                         creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
                attempt["pid"] = child.pid
                write_json(control, record)
                try:
                    code = child.wait(timeout=1800)
                except subprocess.TimeoutExpired:
                    attempt.update(status="child_requires_reconciliation", wall_seconds=time.monotonic()-start)
                    write_json(control, record)
                    raise RuntimeError("Observe the exact outstanding child before any new action") from None
            attempt.update(status="terminal", exit_code=code, wall_seconds=time.monotonic()-start)
            write_json(control, record)
            if code and not allow_error:
                raise RuntimeError(f"Preserved {label} failure requires review")
            return code

        args = ("--jobs", jobs, "--state", state)
        key = job["job"]
        try:
            stamp("checking_exact_state")
            saved = read(state)
            if not record["submission_intent"]:
                require(saved["jobs"][key]["version_number"] is None, "Unexpected existing submitted version")
                free = shutil.disk_usage(work).free
                need = prep["remaining_forecast_bytes_including_512MiB_save_reserve"]
                if free < need:
                    stamp("storage_required_before_submission", free_bytes=free, required_bytes=need)
                    return 2
                q = quota(job["account"], job["profile"])
                write_json(work/"account_quota_before_submission.json", q)
                require(q["remaining_hours"] is not None and q["remaining_hours"] > 0,
                        "Available GPU quota could not be verified")
                with account_client(job) as client:
                    require(get_existing(client, job) is None, "Existing version requires reconciliation")
                stamp("private_source_upload")
                call("private-source", "upload_private_wang_bundles", "--jobs", jobs, "--state-root", work/"source_uploads")
                call("account-preflight", "kaggle_parallel_vision", *args, "--action", "preflight")
                stamp("submitting_once", submission_intent=True)
                call("submit-once", "kaggle_parallel_vision", *args, "--action", "submit")
            elif saved["jobs"][key]["version_number"] is None:
                with account_client(job) as client:
                    existing = get_existing(client, job)
                    require(existing is not None, "Prior submission intent is unresolved")
                    adopted = adopt_existing(client, job, existing, prepare_job(job)[2])
                require(adopted is not None and adopted["version_number"] == 1, "Cannot reconcile exact v1")
                saved["jobs"][key].update(adopted)
                write_json(state, saved)
            entry = read(state)["jobs"][key]
            require(entry["version_number"] == 1 and entry["ref"] == job["kernel_slug"], "Expected exact registered v1")
            server = work/"server_submission_validation_01.json"
            if not server.exists():
                call("official-audit", "verify_private_gpu_submission", *args, "--output", server)
            prior_status = None
            deadline = time.monotonic() + 24 * 3600
            polls = 0
            while time.monotonic() < deadline:
                code = call("exact-status", "kaggle_parallel_vision", *args, "--action", "status", allow_error=True)
                entry = read(state)["jobs"][key]
                status = entry["status"]
                if not code and status != prior_status:
                    stamp("monitoring_exact_version", ref=job["kernel_slug"], version=1, exact_status=status)
                    prior_status = status
                if not code and status in TERMINAL:
                    break
                polls += 1
                if not code and polls % 3 == 0:
                    call("published-output-backup", "backup_vision_outputs", *args, "--input-weights-root", WEIGHTS,
                         allow_error=True)
                time.sleep(30)
            else:
                stamp("observation_watchdog_preserved_remote_work")
                return 2
            call("terminal-output-backup", "backup_vision_outputs", *args, "--input-weights-root", WEIGHTS)
            require(complete_inventory(work, job, entry), "Resume the incomplete exact-version backup")
            terminal = work/"terminal_deployment_01.json"
            if not terminal.exists():
                write_json(terminal, read(state))
            phase = "native_artifacts_preserved" if status == "COMPLETE" else "technical_failure_preserved"
            stamp(phase, terminal=bind(terminal), official_server_audit=bind(server))
            return 0 if status == "COMPLETE" else 2
        except Exception as exc:
            stamp("needs_reconciliation", error=safe_message(str(exc)))
            return 2


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check(args.preparation, args.sha256)
        print("Verified protected stimulus support, source, private notebook and pinned package")
        return
    raise SystemExit(run(args.preparation, args.sha256))


if __name__ == "__main__":
    main()
