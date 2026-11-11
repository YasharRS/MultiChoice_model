"""Submit and preserve one immutable Goal 38 recurrence batch through Kagitch."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
ACCOUNTS = {
    "3class": {"yasharrs": "yasharrs", "yshahir": "yshahir", "aahm18766": "aahm18766"},
    "4class": {"yasharrshahir": "personal", "ibrainbytes": "ibrainbytes", "barekati77": "barekati77"},
}
STATUS_TERMINAL = {"COMPLETE", "ERROR", "CANCELLED", "CANCEL_ACKNOWLEDGED"}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def manifest_context(jobs_path, ops_root):
    from tools import kaggle_parallel_vision as kaggle
    from tools.kaggle_gpu_qualification import REGISTRY, read_registry
    from tools.verify_private_gpu_submission import pinned_runtime

    manifest = load(jobs_path)
    run = manifest["run_id"]
    require(run.startswith("goal38-paired-recurrence-") and jobs_path.parent.name == run
            and manifest["schema"] == "parallel_vision_jobs_v1", "Expected the registered paired recurrence batch")
    folder = ROOT.parent / "work/kaggle_parallel_vision" / run
    registration = load(folder / "preparation.json")
    require(registration["jobs_manifest"] == {"path": str(jobs_path), "sha256": sha(jobs_path)},
            "Preparation and manifest hashes differ")
    jobs = manifest["jobs"]
    observed = {task: {j["account"]: j["profile"] for j in jobs if j["tasks"] == [task]}
                for task in ACCOUNTS}
    require(len(jobs) == 6 and observed == ACCOUNTS, "Expected three different isolated accounts per task")
    state_path = folder / "deployment.json"
    state = load(state_path)
    require(state["run_id"] == run, "Deployment and preparation differ")
    kaggle.validate_batch(manifest, state, kaggle.registered_profiles())
    registry = read_registry(REGISTRY)["accounts"]
    for job in jobs:
        metadata, _, _ = kaggle.prepare_job(job)
        account = registry[job["account"]]
        require(account["status"] == "passed" and account["devices"] >= 2 and account["profile"] == job["profile"],
                "Two measured CUDA devices required for this account and profile")
        pin = pinned_runtime(job)
        require(metadata.get("is_private") is True and metadata.get("enable_gpu") is True
                and metadata["machine_shape"] == "NvidiaTeslaT4"
                and pin.get("required_nvcc_version") == "12.8.93"
                and pin["requested_docker_image"] == metadata["docker_image"], "Private pinned CUDA metadata differs")
    return manifest, folder, state_path, state


def submit(jobs_path, ops_root, folder, state_path, state, jobs):
    from tools import kaggle_parallel_vision as kaggle
    from tools.kaggle_account_quota import query
    from tools.upload_private_wang_bundles import upload, validate

    require(not any(row.get("version_number") for row in state["jobs"].values()),
            "This manifest already has submitted versions. Observe it instead.")
    require(not (folder / "submission_intents").exists()
            and not (folder / "source_publication").exists(), "A previous dispatch attempt needs reconciliation")
    portal_manifest = ops_root / "dist/kaggle_parallel_vision" / state["run_id"] / "jobs_manifest.json"
    portal_manifest.parent.mkdir(parents=True, exist_ok=True)
    if not portal_manifest.exists():
        with portal_manifest.open("xb") as stream:
            stream.write(jobs_path.read_bytes())
    require(sha(portal_manifest) == sha(jobs_path), "Portal and dispatch manifests differ")

    for job in jobs:
        validate(job)
    source = folder / "source_publication"
    source.mkdir()
    state.update(jobs_manifest=str(jobs_path),
                 parallelism=dict(local_workers=6, jobs=6, accounts=6,
                                  scope="Private upload, preflight and submission run independently"))
    for job in jobs:
        state["jobs"].setdefault(job["job"], dict(job=job["job"], account=job["account"], profile=job["profile"], ref=job["kernel_slug"])).update(status="NOT_SUBMITTED", local_phase="preparing_private_source")
    kaggle.write_json(state_path, state)

    def one(job):
        result = {}
        stage = "account_quota"
        try:
            quota = query(job["account"], job["profile"])
            require(quota["status"] == "available" and quota["remaining_hours"] is not None
                    and quota["remaining_hours"] > 0, "Kaggle did not report remaining GPU quota")
            result["quota_at_dispatch"] = quota
            stage = "upload_private_source"
            receipt = upload(job, source / (job["job"] + ".json"))
            require(receipt["status"] == "ready_private_v1", "Exact private source is unavailable")
            stage = "preflight"
            preflight = kaggle.preflight_one(job, {}, state_path)
            result["preflight"] = preflight
            require(preflight["ok"] and preflight["gpu_qualification"] == "previously_passed"
                    and all(item["is_private"] for item in preflight["datasets"].values()),
                    "Official preflight did not prove private inputs and prior CUDA qualification")
            stage = "submit"
            result.update(kaggle.submit_one(job, {}, state_path))
            require(result["version_number"] == 1 and result["ref"] == job["kernel_slug"],
                    "Unexpected server version or owner")
            result["local_phase"] = "submitted_exact_v1"
        except Exception as exc:
            result.update(local_phase="reconcile_" + stage, last_error={"action": stage, **kaggle.error_info(exc)})
        return result

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(one, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            result = future.result()
            state["jobs"][job["job"]].update(result)
            state["updated_at"] = kaggle.now()
            kaggle.write_json(state_path, state)
            print(json.dumps({"job": job["job"], "account": job["account"],
                              "status": result.get("status"), "version": result.get("version_number"),
                              "local_phase": result["local_phase"]}), flush=True)


def monitor(jobs_path, folder, state_path, state, jobs, controller):
    from tools import kaggle_parallel_vision as kaggle
    from tools.backup_vision_outputs import one as backup
    from tools.verify_private_gpu_submission import verify

    active = [job for job in jobs if state["jobs"][job["job"]].get("version_number") == 1]
    if not active:
        controller("submission_requires_reconciliation", submitted=0)
        return 1
    official = folder / "server_submission_validation_01.json"
    if len(active) == len(jobs) and not official.exists():
        try:
            verify(jobs_path, state_path, official)
        except Exception as exc:
            controller("awaiting_server_metadata_reconciliation", error=kaggle.error_info(exc))
    weights = ROOT.parent / "work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights"
    downloaded = {}
    def poll(job, previous):
        row = {}
        try:
            row = kaggle.status_one(job, previous, state_path)
            require(row.get("version_number", 1) == 1 and row.get("ref", job["kernel_slug"]) == job["kernel_slug"],
                    "Status belongs to another kernel version")
        except Exception as exc:
            row["status_check_error"] = kaggle.error_info(exc)
        else:
            row["status_check_error"] = None
        try:
            inventory = backup(job, dict(previous, **row), folder, input_weights_root=weights)
        except Exception as exc:
            inventory = {"status": "read_error", "error": kaggle.error_info(exc)}
        return row, {k: inventory.get(k) for k in ("status", "backup_complete", "session_status", "available_files",
                                                    "downloaded_files", "downloaded_bytes", "error")}
    last = None
    with ThreadPoolExecutor(max_workers=6) as pool:
        while True:
            futures = {}
            for job in active:
                name = job["job"]
                previous = state["jobs"][name]
                if previous.get("status") in STATUS_TERMINAL and downloaded.get(name, {}).get("backup_complete"):
                    continue
                futures[pool.submit(poll, job, dict(previous))] = job
            for future in as_completed(futures):
                name = futures[future]["job"]
                row, inventory = future.result()
                state["jobs"][name].update(row)
                downloaded[name] = inventory
                state["updated_at"] = kaggle.now()
                kaggle.write_json(state_path, state)
            summary = {job["account"]: {"status": state["jobs"][job["job"]].get("status"),
                       "version": state["jobs"][job["job"]].get("version_number"), "backup": downloaded.get(job["job"], {})}
                       for job in jobs}
            terminal = all(state["jobs"][j["job"]].get("status") in STATUS_TERMINAL for j in active)
            preserved = all(downloaded.get(j["job"], {}).get("backup_complete") for j in active)
            phase = "preserved_terminal" if terminal and preserved else "exact_version_monitoring"
            controller(phase, submitted=len(active), accounts=summary, official_submission_proof=official.exists())
            signature = tuple((a, v["version"], state["jobs"][j["job"]].get("status"), v["backup"].get("downloaded_files"))
                              for j, (a, v) in zip(jobs, summary.items()))
            if signature != last:
                print(json.dumps(signature), flush=True)
                last = signature
            if terminal and preserved:
                terminal_path = folder / "terminal_deployment_01.json"
                if not terminal_path.exists():
                    with terminal_path.open("xb") as output:
                        output.write(state_path.read_bytes())
                return int(len(active) != len(jobs) or any(state["jobs"][j["job"]]["status"] != "COMPLETE" for j in active))
            time.sleep(45)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--ops-root", type=Path, required=True)
    parser.add_argument("--action", choices=("submit-monitor", "monitor"), required=True)
    args = parser.parse_args()
    ops_root = args.ops_root.resolve(strict=True)
    sys.path.insert(0, str(ops_root))
    from tools import kaggle_parallel_vision as kaggle

    jobs_path = args.jobs.resolve(strict=True)
    manifest, folder, state_path, state = manifest_context(jobs_path, ops_root)
    jobs = manifest["jobs"]
    record = folder / "paired_recurrence_controller.json"

    def controller(phase, **fields):
        kaggle.write_json(record, {"phase": phase, "pid": os.getpid(), "run_id": state["run_id"],
                                   "updated_at": kaggle.now(), **fields})

    with kaggle.state_lock(record):
        if args.action == "submit-monitor":
            with kaggle.state_lock(state_path):
                controller("parallel_dispatch")
                submit(jobs_path, ops_root, folder, state_path, state, jobs)
        with kaggle.state_lock(state_path):
            return monitor(jobs_path, folder, state_path, load(state_path), jobs, controller)


if __name__ == "__main__":
    raise SystemExit(main())
