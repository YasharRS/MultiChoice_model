"""Verify, dispatch and preserve a three-account Goal 38 native pilot."""
from argparse import ArgumentParser
import os
from pathlib import Path
from shutil import disk_usage
import sys

from tools.run_goal38_paired_recurrence import ACCOUNTS, load, monitor, require, sha, submit


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
K3_PREFIX = "goal38-k3-t11-pool-common-"
K4_PREFIX = "goal38-k4-dominant-evidence-"
FIXTURE = WORK / "kaggle_parallel_vision" / "goal38-k3-fixture-voltage-20261111t180302z"
K4_TRAIN = WORK / "pooled_human_fit_20261111_v38" / "K4_dominant_evidence_01.json"
T4_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435"
SAVE_RESERVE = 512 * 1024 * 1024
PILOT_ALLOWANCE = 300 * 1024 * 1024


def bind(path):
    return dict(path=str(path.resolve()), sha256=sha(path))


def context(jobs_path):
    from tools import kaggle_parallel_vision as kaggle
    from tools.kaggle_gpu_qualification import REGISTRY, read_registry
    from tools.verify_private_gpu_submission import pinned_runtime

    manifest = load(jobs_path)
    run_id = manifest["run_id"]
    if run_id.startswith(K3_PREFIX):
        task = "3class"
    elif run_id.startswith(K4_PREFIX):
        task = "4class"
    else:
        raise ValueError("Unknown registered native pilot")
    require(jobs_path.parent.name == run_id and manifest["schema"] == "parallel_vision_jobs_v1",
            "Manifest is not the registered pilot")
    folder = WORK / "kaggle_parallel_vision" / run_id
    state_path = folder / "deployment.json"
    preparation = load(folder / "preparation.json")
    cold = load(folder / "cold_source_preflight.json")
    require(preparation["jobs_manifest"] == cold["jobs_manifest"] == bind(jobs_path)
            and cold["status"] == "verified_offline_before_submission",
            "Exact cold-source preflight is required")
    state = load(state_path)
    require(state["run_id"] == run_id, "Wrong exact deployment state")
    jobs = manifest["jobs"]
    require(len(jobs) == 3 and {job["account"]: job["profile"] for job in jobs} == ACCOUNTS[task]
            and all(job["tasks"] == [task] and job["human_data_uploaded"] is False for job in jobs),
            "Expected three isolated, private task-specific jobs")
    repeats = [job["native_plan"]["repeat"] for job in jobs]
    require(sorted(repeats) == [0, 1, 2], "Three disjoint original repeat shards are required")
    kaggle.validate_batch(manifest, state, kaggle.registered_profiles())
    registry = read_registry(REGISTRY)["accounts"]
    for job in jobs:
        metadata, _, _ = kaggle.prepare_job(job)
        account = registry[job["account"]]
        require(account["status"] == "passed" and account["devices"] >= 2
                and account["profile"] == job["profile"], "Existing two-device qualification required")
        pin = pinned_runtime(job)
        require(metadata["is_private"] is True and metadata["enable_gpu"] is True
                and metadata["machine_shape"] == "NvidiaTeslaT4" and metadata["docker_image"] == T4_IMAGE
                and pin["required_nvcc_version"] == "12.8.93" and pin["requested_docker_image"] == T4_IMAGE,
                "Pinned private T4 runtime differs")
    return task, manifest, folder, state_path


def launch_gate(task):
    """Confirm the task-specific prospective gate before any remote mutation."""
    if task == "3class":
        proof = FIXTURE / "independent_fixture_review_01.json"
        journal = load(FIXTURE / "precision_controller.json")
        require(journal.get("status") == "verified_fixture_transport" and proof.is_file()
                and journal["independent_review"] == bind(proof)
                and load(proof)["status"] == "verified_fixture_transport",
                "K3 requires the preserved exact-version voltage/transport fixture proof")
        return bind(proof)
    train = load(K4_TRAIN)
    require(train["native_pilot_supported"] is True and train["held_outcomes_read"] is False
            and train["new_native_paths"] == 0 and train["ownTRAIN_images"] == 560,
            "K4 requires its locked TRAIN candidate to pass every direct evidence guard")
    return bind(K4_TRAIN)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--ops-root", type=Path, required=True)
    parser.add_argument("--action", choices=("check", "submit-monitor", "monitor"), required=True)
    args = parser.parse_args()
    ops_root = args.ops_root.resolve(strict=True)
    sys.path.insert(0, str(ops_root))
    from tools import kaggle_parallel_vision as kaggle

    jobs_path = args.jobs.resolve(strict=True)
    task, manifest, folder, state_path = context(jobs_path)
    jobs = manifest["jobs"]
    if args.action == "check":
        print(f"{task}: {len(jobs)} verified local shards, no remote writes", flush=True)
        return 0

    record = folder / "parallel_native_pilot_controller.json"

    def controller(phase, **fields):
        kaggle.write_json(record, dict(phase=phase, pid=os.getpid(), run_id=manifest["run_id"],
                                      updated_at=kaggle.now(), **fields))

    with kaggle.state_lock(record):
        if args.action == "submit-monitor":
            with kaggle.state_lock(state_path):
                gate = launch_gate(task)
                free = disk_usage(WORK).free
                # Reserve both active pilots, their preserved artifacts and shared working space.
                require(free >= SAVE_RESERVE + 2 * PILOT_ALLOWANCE, "Disk reserve cannot cover both three-account pilots")
                kaggle.write_json(folder / "pilot_dispatch_gate_01.json",
                                  dict(task=task, proof=gate, jobs_manifest=bind(jobs_path),
                                       free_bytes=free, reserved_bytes=SAVE_RESERVE + 2 * PILOT_ALLOWANCE))
                controller("parallel_dispatch", task=task)
                submit(jobs_path, ops_root, folder, state_path, load(state_path), jobs)
        with kaggle.state_lock(state_path):
            return monitor(jobs_path, folder, state_path, load(state_path), jobs, controller)


if __name__ == "__main__":
    raise SystemExit(main())
