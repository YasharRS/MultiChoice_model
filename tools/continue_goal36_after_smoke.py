"""Finish one registered technical smoke and, on proof, run two matched pilots."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.kaggle_parallel_vision import safe_message, state_lock, write_json
from tools.column_joint_source import verify_notebook_job
from tools.verify_private_gpu_submission import pinned_runtime

TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"}
WORK = ROOT.parent / "work"
NUMERICAL = WORK / "vision_runtime/Scripts/python.exe"
WEIGHTS = WORK / "kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(spec):
    path = Path(spec["path"]).resolve()
    if sha(path) != spec["sha256"]:
        raise ValueError("Registered file changed: " + path.name)
    return path


def compiler_bytes(job):
    if sha(job["bundle_path"]) != job["bundle_sha256"]:
        raise ValueError("Registered source bundle changed")
    with zipfile.ZipFile(job["bundle_path"]) as archive:
        return tuple(hashlib.sha256(archive.read(name)).hexdigest() for name in (
            "decision/cuda_toolchain.py", "decision/protected_kinetic_validation.py",
        ))


def run(registration):
    reg = read(registration)
    if reg["schema"] != "goal36_execution_20261110_v1":
        raise ValueError("Exact registered Goal 36 stage required")
    smoke_jobs = checked(reg["smoke"]["jobs"])
    smoke_job, = read(smoke_jobs)["jobs"]
    checked(reg["smoke"]["server_submission"])
    smoke_controller = Path(reg["smoke"]["finite_controller"]).resolve()
    smoke_work = smoke_controller.parent
    matched_jobs = checked(reg["matched"]["manifest"])
    prep = read(checked(reg["matched"]["preparation"]))
    anchors = read(checked(reg["matched"]["anchors"]))
    offline = read(checked(reg["matched"]["independent_preflight"]))
    checked(reg["matched"]["registration"])
    scorer_registration = checked(reg["cached_choice_screen"]["registration"])
    checked(reg["cached_choice_screen"]["report"])
    matched_state = Path(prep["state"]).resolve()
    work = matched_state.parent
    jobs = read(matched_jobs)["jobs"]
    if (offline["status"] != "offline_contract_verified"
            or offline["manifest"] != reg["matched"]["manifest"]
            or offline["preparation"] != reg["matched"]["preparation"]
            or checked(offline["state"]) != matched_state
            or offline["new_submissions"] != 0 or offline["new_uploads"] != 0
            or anchors["job_manifest"] != offline["manifest"]
            or not anchors["records"]
            or not all(row["evidence_bit_exact"] and row["gain_bit_exact"] for row in anchors["records"])):
        raise ValueError("Exact matched offline proof and archived input parity required")
    for job in jobs:
        verify_notebook_job(Path(job["directory"]) / "native_images.ipynb", job)
    if (len(jobs) != 2 or {job["account"] for job in jobs} != {"yasharrs", "yasharrshahir"}
            or {job["tasks"][0]: job["new_native_image_paths"] for job in jobs}
            != {"3class": 300, "4class": 400}
            or any(compiler_bytes(job) != compiler_bytes(smoke_job)
                   or pinned_runtime(job) != pinned_runtime(smoke_job) for job in jobs)):
        raise ValueError("The registered two pilots must use the smoke's exact compiler repair")
    record = work / "goal36_continuation.json"
    data = dict(schema="finite_goal36_smoke_to_matched_v1", registration_sha256=sha(registration),
                raw_human_data_uploaded=False, goal_complete=False)

    def stamp(status, **fields):
        data.update(status=status, updated_at=datetime.now(timezone.utc).isoformat(), **fields)
        write_json(record, data)
        print(json.dumps({"status": status, **fields}), flush=True)

    logs = work / "continuation_logs"

    def invoke(script, arguments, label, *, numerical=False):
        with (logs / (label + ".txt")).open("x", encoding="utf-8") as stream:
            process = subprocess.run(
                [str(NUMERICAL if numerical else sys.executable), "-B", "-u",
                 str(ROOT / "tools" / script), *map(str, arguments)],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False,
            )
        return process.returncode

    def step(script, arguments, label, *, numerical=False):
        if invoke(script, arguments, label, numerical=numerical):
            raise RuntimeError("Review preserved stage log: " + label)

    with state_lock(record):
        if record.exists() or (work / "submission_intents").exists():
            raise FileExistsError("Reconcile any prior launch or submission intent")
        logs.mkdir()
        stamp("waiting_for_unique_smoke_controller")
        try:
            deadline = time.monotonic() + 5600
            while time.monotonic() < deadline:
                smoke = read(smoke_controller)
                if smoke["status"] == "terminal_preserved":
                    break
                if smoke["status"] != "monitoring":
                    stamp("smoke_controller_needs_review", smoke_status=smoke["status"])
                    return 1
                time.sleep(20)
            else:
                stamp("smoke_observation_window_elapsed")
                return 1
            terminal_smoke = smoke_work / "terminal_deployment_01.json"
            if sha(terminal_smoke) != smoke["terminal_sha256"] or smoke["backup_complete"] is not True:
                raise ValueError("Exact preserved terminal smoke record required")
            smoke_args = ["--jobs", smoke_jobs, "--state", terminal_smoke]
            if smoke["exact_status"] == "COMPLETE":
                step("backup_vision_outputs.py", [*smoke_args, "--input-weights-root", WEIGHTS],
                     "smoke-checkpoint-backup")
            smoke_review = smoke_work / "independent_smoke_review_01.json"
            if not smoke_review.exists():
                invoke("review_column_joint_cuda_smoke.py", [*smoke_args, "--output", smoke_review],
                       "smoke-independent-review", numerical=True)
            proof = read(smoke_review)
            if (proof["schema"] != "independent_Wang_CXX17_smoke_review_v1"
                    or proof["jobs"]["sha256"] != sha(smoke_jobs)
                    or proof["deployment"]["sha256"] != sha(terminal_smoke)
                    or proof["status"] != "technical_smoke_verified"
                    or proof["rollout_eligible"] is not True
                    or any(proof.get("pinned_worker_environment", {}).get(key) != value
                           for key, value in pinned_runtime(smoke_job).items())):
                stamp("smoke_review_blocks_rollout", review=str(smoke_review))
                return 1
            stamp("smoke_verified", review=str(smoke_review))
            if shutil.disk_usage(work).free < prep["forecast_total_including_reserve"]:
                stamp("matched_storage_gate_failed")
                return 1
            args = ["--jobs", matched_jobs, "--state", matched_state]
            step("upload_private_wang_bundles.py", ["--jobs", matched_jobs, "--state-root", work / "source_uploads"],
                 "matched-private-inputs")
            step("kaggle_parallel_vision.py", [*args, "--action", "preflight"], "matched-account-preflight")
            step("kaggle_parallel_vision.py", [*args, "--action", "submit"], "matched-submit-once")
            step("verify_private_gpu_submission.py",
                 [*args, "--output", work / "server_submission_validation_01.json"], "matched-official-audit")
            stamp("monitoring_two_exact_matched_jobs", refs=[job["kernel_slug"] for job in jobs])
            deadline = time.monotonic() + 10800
            count, previous = 0, None
            while time.monotonic() < deadline:
                count += 1
                invoke("kaggle_parallel_vision.py", [*args, "--action", "status"], f"matched-status-{count:03d}")
                state = read(matched_state)
                status = [state["jobs"][job["job"]]["status"] for job in jobs]
                if status != previous:
                    stamp("monitoring_two_exact_matched_jobs", exact_statuses=status)
                    previous = status
                if all(value in TERMINAL for value in status):
                    invoke("backup_vision_outputs.py", [*args, "--input-weights-root", WEIGHTS],
                           f"matched-backup-{count:03d}")
                    inventories = [work / "artifact_inventory" / (job["job"] + ".json") for job in jobs]
                    if all(p.exists() and read(p).get("backup_complete") for p in inventories):
                        break
                time.sleep(60)
            else:
                stamp("matched_observation_window_elapsed")
                return 1
            terminal = work / "terminal_deployment_01.json"
            write_json(terminal, state)
            if any(value != "COMPLETE" for value in status):
                stamp("matched_technical_failure_preserved", exact_statuses=status)
                return 1
            verified = work / "verified_01"
            step("collect_column_joint_native.py",
                 ["--jobs", matched_jobs, "--state", terminal, "--output", verified],
                 "matched-independent-collection", numerical=True)
            scores = work / "ownTRAIN_choices_01.json"
            step("score_column_joint_owntrain.py",
                 ["--registration", scorer_registration, "--bank", verified / "comparison.json", "--output", scores],
                 "matched-ownTRAIN-choices", numerical=True)
            observers = work / "ownTRAIN_observers_01"
            step("calibrate_column_joint_owntrain.py", ["--screen", scores, "--output", observers],
                 "matched-qualified-observers", numerical=True)
            stamp("matched_TRAIN_pilot_review_ready", choice_screen=str(scores),
                  observer_review=str(observers / "result.json"))
            return 0
        except Exception as exc:
            stamp("needs_cause_review", error=safe_message(str(exc)))
            return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(args.registration.resolve()))
