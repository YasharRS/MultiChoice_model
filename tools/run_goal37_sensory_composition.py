"""Submit once, monitor and preserve the registered two-shard composition pilot."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from tools.kaggle_account_quota import query as quota
from tools.kaggle_parallel_vision import account_client, get_existing, prepare_job, safe_message, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.run_goal37_recurrence_native import ROOT, TERMINAL, WEIGHTS, WORK, checked
from tools.run_goal37_temporal import complete_inventory


SCHEMA = "goal37_sensory_composition_offline_preparation_v1"
STAGE = "goal37_composition_ownTRAIN_paired_K4_R0"
SOURCES = (
    "tools/run_goal37_sensory_composition.py", "tools/collect_goal37_sensory_composition.py",
    "tools/kaggle_parallel_vision.py", "tools/upload_private_wang_bundles.py",
    "tools/verify_private_gpu_submission.py", "tools/backup_vision_outputs.py",
    "tools/run_goal37_recurrence_native.py", "tools/run_goal37_temporal.py",
    "tools/kaggle_account_quota.py", "tools/protected_kinetic_api.py",
)


def require(value, message):
    if not value:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def check_notebook_packages(proof, jobs):
    metadata = proof["kernel_metadata"]
    require(set(metadata) == {job["job"] for job in jobs},
            "Independent review must bind every notebook's submission metadata")
    for job in jobs:
        expected = Path(job["directory"]).resolve() / "kernel-metadata.json"
        require(checked(metadata[job["job"]]) == expected,
                "Reviewed submission metadata belongs to a different notebook")
        prepare_job(job)


def prepare(path):
    prep = read(path)
    require(prep["schema"] == SCHEMA and prep["status"] == "prepared_not_submitted",
            "Only the immutable composition preparation can be executed")
    manifest_path = checked(prep["jobs_manifest"])
    manifest = read(manifest_path)
    registration = read(checked(prep["registration"]))
    for reference in registration["source_bindings"]:
        checked(reference)
    for reference in registration["prior_costs"]:
        checked(reference)
    for key in ("goal", "protocol", "physical_preflight", "physical_preflight_review"):
        checked(registration[key])
    state_path = Path(prep["state"]["path"]).resolve(strict=True)
    bundle = checked(prep["source_bundle"])
    require(manifest["stage"] == STAGE and len(manifest["jobs"]) == 2
            and {(j["account"], j["profile"]) for j in manifest["jobs"]} ==
                {("ibrainbytes", "ibrainbytes"), ("yasharrshahir", "personal")}
            and state_path.parent.parent == WORK / "kaggle_parallel_vision"
            and state_path.parent.name == manifest["run_id"] == read(state_path)["run_id"],
            "Registered task, run or isolated accounts differ")
    preflight = Path(prep["independent_preflight_path"]).resolve(strict=True)
    require(preflight == state_path.parent / "secondary_offline_input_review_01.json",
            "Review belongs to another execution")
    proof = read(preflight)
    require(proof["status"] == "verified_not_submitted" and proof["preparation"] == bind(path)
            and proof["jobs_manifest"] == prep["jobs_manifest"] and proof["source_bundle"] == prep["source_bundle"]
            and proof["prepared_state"] == prep["state"] and proof["new_native_paths"] == 200
            and proof["original_source_shards_disjoint"] and not proof["human_outcomes_read"],
            "Independent source, schedule and exact-pair review is required")
    check_notebook_packages(proof, manifest["jobs"])
    for job in manifest["jobs"]:
        require(job["required_nvcc_version"] == "12.8.93" and job["bundle_path"] == str(bundle)
                and job["bundle_sha256"] == prep["source_bundle"]["sha256"]
                and job["native_plan"]["coverage"]["native_data_paths"] == 100
                and job["snn_training"] is False and job["human_data_uploaded"] is False,
                "Pinned CUDA, exact bundle, shard coverage or privacy changed")
    return prep, manifest_path, manifest, state_path, preflight


def run(preparation):
    prep, manifest_path, manifest, state, preflight = prepare(preparation)
    work, jobs = state.parent, manifest["jobs"]
    controller = work / "composition_controller.json"
    source_hashes = {name: sha(ROOT / name) for name in SOURCES}
    with state_lock(controller):
        if controller.exists():
            record = read(controller)
            require(record["preparation"] == bind(preparation) and record["source_sha256"] == source_hashes,
                    "Resume must use the original composition plan and execution sources")
            if record["status"] == "native_bank_verified":
                checked(record["native_bank"])
                return 0
            require(not any(a["status"] != "terminal" for a in record["attempts"]),
                    "Reconcile the existing child process before resume")
        else:
            require(bind(state) == prep["state"], "Initial prepared state changed")
            record = dict(schema="goal37_finite_sensory_composition_execution_v1",
                          preparation=bind(preparation), independent_preflight=bind(preflight),
                          source_sha256=source_hashes, attempts=[], submission_intent=False,
                          prior_costs=read(checked(prep["registration"]))["prior_costs"],
                          started_at=now(), goal_complete=False)

        def stamp(status, **fields):
            record.update(status=status, pid=os.getpid(), updated_at=now(), **fields)
            write_json(controller, record)
            print(json.dumps(dict(status=status, **fields)), flush=True)

        def call(name, script, arguments, *, numerical=False, tolerate_failure=False):
            require(all(sha(ROOT / n) == digest for n, digest in source_hashes.items()),
                    "An execution source changed")
            executable = WORK / "vision_runtime/Scripts/python.exe" if numerical else sys.executable
            command = [str(executable), "-B", "-X", "utf8", "-m", "tools." + script, *map(str, arguments)]
            log = work / f"execution-{len(record['attempts']) + 1:03d}-{name}.log"
            attempt = dict(name=name, log=str(log), status="started", started_at=now())
            record["attempts"].append(attempt)
            write_json(controller, record)
            started = time.monotonic()
            with log.open("x", encoding="utf-8") as stream:
                child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                    shell=False, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
                attempt["pid"] = child.pid
                write_json(controller, record)
                try:
                    code = child.wait(timeout=1800)
                except subprocess.TimeoutExpired:
                    attempt.update(status="child_requires_reconciliation", wall_seconds=time.monotonic() - started)
                    write_json(controller, record)
                    raise RuntimeError("Observe the same child and remote versions before resuming")
            attempt.update(status="terminal", exit_code=code, wall_seconds=time.monotonic() - started)
            write_json(controller, record)
            if code and not tolerate_failure:
                raise RuntimeError("Preserved execution step needs review: " + name)
            return code

        args = ["--jobs", manifest_path, "--state", state]
        try:
            saved = read(state)["jobs"]
            if not record["submission_intent"]:
                require(all(saved[j["job"]]["version_number"] is None for j in jobs), "An exact version already exists")
                required = prep["remaining_forecast_bytes_including_512MiB_save_reserve"]
                require(required >= (512 + 2 * 65) * 2**20, "Keep complete output allowance and 512MiB reserve")
                if shutil.disk_usage(work).free < required:
                    stamp("storage_required_before_submission")
                    return 2
                with ThreadPoolExecutor(max_workers=2) as pool:
                    allowances = list(pool.map(lambda job: quota(job["account"], job["profile"]), jobs))
                write_json(work / "account_quota_before_submission.json", allowances)
                require(all(q.get("remaining_hours") is not None and q["remaining_hours"] >= 1.5
                            for q in allowances), "Fresh isolated account quota is insufficient")
                for job in jobs:
                    with account_client(job) as client:
                        require(get_existing(client, job) is None, "An exact notebook already exists")
                proof = read(checked(record["independent_preflight"]))
                check_notebook_packages(proof, jobs)
                stamp("private_source_upload")
                call("private-source", "upload_private_wang_bundles", ["--jobs", manifest_path,
                     "--state-root", work / "source_uploads"])
                call("account-preflight", "kaggle_parallel_vision", [*args, "--action", "preflight"])
                check_notebook_packages(proof, jobs)
                stamp("submitting_once", submission_intent=True)
                call("submit-once", "kaggle_parallel_vision", [*args, "--action", "submit"])
            else:
                require(all(saved[j["job"]]["version_number"] == 1 for j in jobs),
                        "Exact-version reconciliation required; never resubmit this intent")
            official = work / "server_submission_validation_01.json"
            if not official.exists():
                call("official-audit", "verify_private_gpu_submission", [*args, "--output", official])
            deadline = time.monotonic() + 24 * 3600
            previous, poll_count = None, 0
            while time.monotonic() < deadline:
                poll_count += 1
                code = call("exact-status", "kaggle_parallel_vision", [*args, "--action", "status"], tolerate_failure=True)
                saved = read(state)["jobs"]
                statuses = {j["job"]: saved[j["job"]]["status"] for j in jobs}
                if statuses != previous:
                    stamp("monitoring_exact_versions", exact_statuses=statuses)
                    previous = statuses
                if not code and all(s in TERMINAL for s in statuses.values()):
                    break
                if not code and poll_count % 3 == 0:
                    call("published-output-backup", "backup_vision_outputs",
                         [*args, "--input-weights-root", WEIGHTS], tolerate_failure=True)
                time.sleep(30)
            else:
                stamp("observation_watchdog_preserved_remote_work")
                return 2
            call("complete-output-backup", "backup_vision_outputs", [*args, "--input-weights-root", WEIGHTS])
            require(all(complete_inventory(work, j, saved[j["job"]]) for j in jobs),
                    "Resume missing exact-version backups before collection")
            terminal = work / "terminal_deployment_01.json"
            if not terminal.exists():
                write_json(terminal, read(state))
            if not all(s == "COMPLETE" for s in statuses.values()):
                stamp("technical_failure_preserved", terminal=bind(terminal))
                return 2
            bank = work / "verified_01/comparison.json"
            if not bank.exists():
                call("independent-native-collection", "collect_goal37_sensory_composition",
                     ["--jobs", manifest_path, "--state", terminal, "--server", official, "--output", bank.parent],
                     numerical=True)
            stamp("native_bank_verified", native_bank=bind(bank))
            return 0
        except Exception as error:
            stamp("needs_cause_review", error=safe_message(error))
            return 2


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--preparation", type=Path, required=True)
    cli.add_argument("--execute", action="store_true")
    args = cli.parse_args()
    if args.execute:
        raise SystemExit(run(args.preparation.resolve()))
    _, manifest, _, _, _ = prepare(args.preparation.resolve())
    print(json.dumps(dict(status="composition_preflight_verified", manifest=str(manifest), new_submissions=0)))


if __name__ == "__main__":
    main()
