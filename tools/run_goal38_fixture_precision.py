"""Run and preserve one exact private CUDA fixture retry."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from tools.kaggle_account_quota import query
from tools.kaggle_parallel_vision import account_client, adopt_existing, get_existing, now, prepare_job, safe_message
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read
from tools.run_goal37_recurrence_native import TERMINAL
from tools.run_goal37_temporal import complete_inventory
from tools.upload_private_wang_bundles import validate


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
SCHEMA = "goal38_pool_common_fixture_precision_retry_v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(preparation, digest, offline):
    ref = bind(preparation)
    p = read(preparation)
    o = read(offline)
    require(ref["sha256"] == digest and p["schema"] == SCHEMA and o["preparation"] == ref
            and o["status"] == "verified_offline_before_submission" and o["bundle"] == p["source_bundle"],
            "An exact locally verified precision retry is required")
    module = p.get("review_module", "repair_goal38_pool_common_precision")
    require(module in {"repair_goal38_pool_common_precision", "repair_goal38_pool_common_voltage"},
            "Unsupported fixture review source")
    if module == "repair_goal38_pool_common_voltage":
        require(p["source"] == o["source"] == bind(ROOT / "tools" / (module + ".py")),
                "Exact independent voltage review source required")
    m = Path(p["jobs"]["path"])
    require(bind(m) == p["jobs"], "Exact manifest changed")
    job, = read(m)["jobs"]
    spec, _, fingerprint = prepare_job(job)
    require(spec["is_private"] is True and job["account"] == job["profile"] == "yasharrs"
            and job["precision_retry"] is True and job["new_native_image_paths"] == 0
            and job["human_data_uploaded"] is False and spec["enable_gpu"] is True
            and bind(Path(job["directory"]) / "kernel-metadata.json") == p["kernel_metadata"],
            "Private exact technical job required")
    validate(job)
    return ref, p, m, job, fingerprint


def run(preparation, digest, offline):
    ref, prep, jobs, job, fingerprint = check(preparation, digest, offline)
    state = Path(prep["state"])
    work = state.parent
    controller = work / "precision_controller.json"
    key = job["job"]
    with state_lock(controller):
        journal = read(controller) if controller.exists() else dict(schema=SCHEMA, preparation=ref,
            offline=bind(offline), attempts=[], submission_intent=False)
        require(journal["preparation"] == ref and journal["offline"] == bind(offline)
                and all(a["status"] == "terminal" for a in journal["attempts"]), "Reconcile existing child first")
        if journal.get("status") in {"verified_fixture_transport", "technical_failure_preserved"}:
            return 0 if journal["status"] == "verified_fixture_transport" else 2

        def stamp(status, **fields):
            journal.update(status=status, updated_at=now(), pid=os.getpid(), **fields)
            write_json(controller, journal)
            print(json.dumps(dict(status=status, **fields)), flush=True)

        def call(module, *args, numeric=False, allow=False):
            path = work / f"{len(journal['attempts']) + 1:03d}-{module}.log"
            row = dict(module=module, status="running", log=str(path), started_at=now())
            journal["attempts"].append(row)
            command = [str(WORK / "vision_runtime/Scripts/python.exe") if numeric else sys.executable,
                       "-B", "-X", "utf8", "-m", "tools." + module, *map(str, args)]
            start = time.monotonic()
            with path.open("x", encoding="utf8") as stream:
                process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
                row["pid"] = process.pid
                write_json(controller, journal)
                code = process.wait(timeout=1800)
            row.update(status="terminal", code=code, wall_seconds=time.monotonic() - start)
            write_json(controller, journal)
            if code and not allow:
                raise RuntimeError(f"See preserved operation log {path.name}")
            return code

        def saved():
            return read(state)["jobs"][key]

        args = ("--jobs", jobs, "--state", state)
        try:
            stamp("checking_exact_retry")
            if saved()["version_number"] is None:
                if journal["submission_intent"]:
                    with account_client(job) as client:
                        existing = get_existing(client, job)
                        require(existing is not None, "Prior submission remains ambiguous")
                        entry = adopt_existing(client, job, existing, fingerprint)
                    require(entry is not None and entry["version_number"] == 1, "Unexpected exact version")
                    with state_lock(state):
                        deployment = read(state)
                        deployment["jobs"][key].update(entry)
                        write_json(state, deployment)
                else:
                    require(shutil.disk_usage(work).free >= prep["output_reserve"], "Save reserve unavailable")
                    quota = query(job["account"], job["profile"])
                    require(quota.get("remaining_hours", 0) > 0, "No verified allowance")
                    write_json(work / "account_quota_before_submission.json", quota)
                    with account_client(job) as client:
                        require(get_existing(client, job) is None, "Existing ref needs reconciliation")
                    stamp("private_source_upload")
                    call("upload_private_wang_bundles", "--jobs", jobs, "--state-root", work / "source_uploads")
                    call("kaggle_parallel_vision", *args, "--action", "preflight")
                    stamp("submitting_exact_v1_once", submission_intent=True)
                    call("kaggle_parallel_vision", *args, "--action", "submit")
            require(saved()["version_number"] == 1 and saved()["ref"] == job["kernel_slug"], "Exact retry identity differs")
            official = work / "server_submission_validation_01.json"
            if not official.exists():
                call("verify_private_gpu_submission", *args, "--output", official)
            last = None
            deadline = time.monotonic() + 24 * 3600
            while time.monotonic() < deadline:
                code = call("kaggle_parallel_vision", *args, "--action", "status", allow=True)
                status = saved()["status"]
                if not code and status != last:
                    stamp("monitoring_exact_version", exact_status=status, exact_ref=job["kernel_slug"], version=1)
                    last = status
                if not code and status in TERMINAL | {"FAILED"}:
                    break
                time.sleep(30)
            else:
                raise TimeoutError("Resume the same exact remote version")
            call("backup_vision_outputs", *args)
            require(complete_inventory(work, job, saved()), "Incomplete exact backup")
            terminal = work / "terminal_deployment_01.json"
            if not terminal.exists():
                write_json(terminal, read(state))
            if status != "COMPLETE":
                stamp("technical_failure_preserved", terminal=bind(terminal))
                return 2
            review = work / "independent_fixture_review_01.json"
            if not review.exists():
                call(prep.get("review_module", "repair_goal38_pool_common_precision"), "review", "--preparation", preparation,
                     "--terminal", terminal, "--official", official, "--output", review, numeric=True)
            require(read(review)["status"] == "verified_fixture_transport", "Exact independent review did not pass")
            stamp("verified_fixture_transport", terminal=bind(terminal), independent_review=bind(review))
            return 0
        except Exception as exc:
            stamp("needs_reconciliation", error=safe_message(str(exc)))
            return 2


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preparation", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--offline-review", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        _, _, _, job, _ = check(a.preparation, a.sha256, a.offline_review)
        print(job["kernel_slug"])
    else:
        raise SystemExit(run(a.preparation, a.sha256, a.offline_review))

