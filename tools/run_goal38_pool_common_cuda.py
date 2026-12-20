"""Submit once and preserve the prepared K3 CUDA canary's exact version."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
from shutil import disk_usage
import subprocess
import sys
import time

from tools.kaggle_account_quota import query
from tools.kaggle_parallel_vision import account_client, adopt_existing, get_existing, now, prepare_job, safe_message
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.run_goal38_k3_image_oracle import active_goal
from tools.run_goal37_recurrence_native import TERMINAL
from tools.run_goal37_temporal import complete_inventory
from tools.upload_private_wang_bundles import validate


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
STATE = ROOT / "research/GOAL38_EXECUTION_20261111.json"
NUMERICAL = WORK / "vision_runtime/Scripts/python.exe"
SCHEMA = "goal38_K3_pool_common_cuda_controller_v1"
PREP_SCHEMA = "goal38_K3_pool_common_cuda_preparation_v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def context(preparation, digest):
    preparation = preparation.resolve(strict=True)
    reference = bind(preparation)
    authority = active_goal()
    require(preparation.is_relative_to(WORK / "kaggle_parallel_vision") and reference["sha256"] == digest
            and reference == authority["K3_pool_common_sensory_canary"]["cuda_preparation"],
            "Only the registered immutable canary is eligible")
    prep = read(preparation)
    jobs = Path(prep["jobs_manifest"]["path"]).resolve(strict=True)
    work = preparation.parent
    state = work / "deployment.json"
    job, = read(jobs)["jobs"]
    metadata, _, fingerprint = prepare_job(job)
    require(prep["schema"] == PREP_SCHEMA and prep["status"] == "prepared_not_submitted"
            and prep["goal"] == authority["goal"] and bind(jobs) == prep["jobs_manifest"]
            and prep["state"]["path"] == str(state) and prep["native_paths_planned"] == job["new_native_image_paths"] == 0
            and job["account"] == job["profile"] == "yasharrs" and job["kernel_slug"] == prep["expected_kernel_ref"]
            and fingerprint == prep["notebook_source_fingerprint"] and prep["expected_version"] == 1
            and metadata["is_private"] and metadata["enable_gpu"] and metadata["machine_shape"] == "NvidiaTeslaT4"
            and job["human_data_uploaded"] is False and job["raw_human_records_included"] is False
            and prep["source_bundle"] == {"path": job["bundle_path"], "sha256": job["bundle_sha256"]},
            "Protected canary job, privacy, or exact source changed")
    validate(job)
    return reference, prep, job, jobs, state


def portal(preparation, status, stage, **fields):
    with state_lock(STATE):
        goal = read(STATE)
        canary = goal["K3_pool_common_sensory_canary"]
        require(canary["cuda_preparation"] == preparation, "Canary registration changed")
        measured = now()
        canary.update(cuda_status=status, measured_at=measured, **fields)
        goal["updated_at"] = measured
        goal["portal_stage"] = "هدف ۳۸ · آزمون CUDA ورودی سه‌کلاسه"
        goal["portal_local_rows"][0].update(status=status, stage=stage, measured_at=measured)
        write_json(STATE, goal)


def run(preparation, digest):
    ref, prep, job, jobs, state = context(preparation, digest)
    work, key = state.parent, job["job"]
    controller = work / "cuda_canary_controller.json"
    intent = work / "submission_intents" / (key + ".json")
    with state_lock(controller):
        record = read(controller) if controller.exists() else dict(
            schema=SCHEMA, preparation=ref, attempts=[], submission_started=False)
        require(record["preparation"] == ref and record["schema"] == SCHEMA
                and all(attempt["status"] == "terminal" for attempt in record["attempts"]),
                "Reconcile the exact prior child before proceeding")
        if record.get("status") == "CUDA_canary_verified":
            return 0

        def stamp(status, **fields):
            record.update(status=status, updated_at=now(), pid=os.getpid(), **fields)
            write_json(controller, record)
            print(json.dumps(dict(status=status, **fields)), flush=True)

        def call(module, *args, numeric=False, allow_error=False):
            label = f"{len(record['attempts'])+1:03d}-{module}"
            log = work / (label + ".log")
            start = time.monotonic()
            attempt = dict(action=module, status="starting", started_at=now(), log=str(log))
            record["attempts"].append(attempt)
            write_json(controller, record)
            command = [str(NUMERICAL if numeric else sys.executable), "-B", "-X", "utf8",
                       "-m", "tools." + module, *map(str, args)]
            with log.open("x", encoding="utf-8") as stream:
                child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                         creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
                attempt.update(status="running", pid=child.pid)
                write_json(controller, record)
                code = child.wait(timeout=1800)
            attempt.update(status="terminal", exit_code=code, wall_seconds=time.monotonic() - start)
            write_json(controller, record)
            if code and not allow_error:
                raise RuntimeError("Preserved operation failure: " + label)
            return code

        def saved():
            return read(state)["jobs"][key]

        args = ("--jobs", jobs, "--state", state)
        try:
            if saved()["version_number"] is None:
                if record["submission_started"] or intent.exists():
                    with account_client(job) as client:
                        existing = get_existing(client, job)
                        require(existing is not None, "Prior submission outcome remains ambiguous")
                        row = adopt_existing(client, job, existing, prep["notebook_source_fingerprint"])
                    require(row is not None and row["version_number"] == 1, "No exact v1 to reconcile")
                    with state_lock(state):
                        value = read(state)
                        value["jobs"][key].update(row)
                        write_json(state, value)
                else:
                    floor = prep["remaining_forecast_bytes_including_512MiB_save_reserve"]
                    require(disk_usage(work).free >= floor, "Insufficient space to preserve the complete canary")
                    quota = query(job["account"], job["profile"])
                    write_json(work / "account_quota_before_submission.json", quota)
                    require(quota["remaining_hours"] is not None and quota["remaining_hours"] > 0, "No verified GPU quota")
                    with account_client(job) as client:
                        require(get_existing(client, job) is None, "Existing ref needs exact reconciliation")
                    call("upload_private_wang_bundles", "--jobs", jobs, "--state-root", work / "source_uploads")
                    call("kaggle_parallel_vision", *args, "--action", "preflight")
                    require(disk_usage(work).free >= floor, "Output reserve fell below the registered floor")
                    stamp("submitting_exact_v1_once", submission_started=True)
                    call("kaggle_parallel_vision", *args, "--action", "submit")
            require(saved()["version_number"] == 1 and saved()["ref"] == job["kernel_slug"], "Unexpected version or ref")
            server = work / "server_submission_validation_01.json"
            if not server.exists():
                call("verify_private_gpu_submission", *args, "--output", server)
            deadline, last = time.monotonic() + 24 * 3600, None
            for count in range(2880):
                if time.monotonic() > deadline:
                    raise TimeoutError("Exact remote observation watchdog")
                ok = call("kaggle_parallel_vision", *args, "--action", "status", allow_error=True) == 0
                row = saved()
                if ok and row["status"] != last:
                    last = row["status"]
                    stamp("monitoring_exact_v1", exact_status=last)
                    portal(ref, last, f"وضعیت نسخهٔ ۱ در Kaggle · {last}", exact_ref=row["ref"], exact_version=1)
                if ok and last in TERMINAL | {"FAILED"}:
                    break
                if ok and count % 3 == 2:
                    call("backup_vision_outputs", *args, allow_error=True)
                time.sleep(30)
            else:
                raise TimeoutError("Exact remote observation limit")
            call("backup_vision_outputs", *args)
            require(complete_inventory(work, job, row), "Exact terminal backup remains incomplete")
            terminal = work / "terminal_deployment_01.json"
            if not terminal.exists():
                write_json(terminal, read(state))
            if last != "COMPLETE":
                stamp("technical_failure_preserved", exact_status=last, terminal=bind(terminal))
                portal(ref, last, "خروجی اجرای فنی ناموفق حفظ شد", terminal=bind(terminal))
                return 2
            review = work / "independent_CUDA_review_01.json"
            if not review.exists():
                call("review_goal38_pool_common_cuda", "--preparation", preparation, "--sha256", digest,
                     "--output", review, numeric=True)
            require(read(review)["status"] == "CUDA_canary_verified", "Independent CUDA review did not pass")
            stamp("CUDA_canary_verified", terminal=bind(terminal), independent_review=bind(review))
            portal(ref, "verified", "بازپخش مرجع و انتقال ورودی روی CUDA تأیید شد؛ برازش در انتظار",
                   cuda_verified=True, independent_review=bind(review))
            return 0
        except Exception as error:
            stamp("needs_reconciliation", error=safe_message(str(error)))
            return 2


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    if options.check:
        _, prep, job, _, state = context(options.preparation, options.sha256)
        print(json.dumps(dict(ref=job["kernel_slug"], exact_state=read(state)["jobs"][job["job"]]["status"],
                              free_bytes=disk_usage(state.parent).free,
                              required_bytes=prep["remaining_forecast_bytes_including_512MiB_save_reserve"])))
    else:
        raise SystemExit(run(options.preparation, options.sha256))
