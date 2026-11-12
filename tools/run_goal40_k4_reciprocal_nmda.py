"""Validate, submit once, and preserve the registered Goal40 K4 paired pilot."""
from argparse import ArgumentParser
import os
from pathlib import Path
from shutil import disk_usage
import sys

from tools.run_goal38_paired_recurrence import ACCOUNTS, load, monitor, require, sha, submit


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
PREFIX = "goal40-k4-reciprocal-nmda-"
SCHEMA = "goal40_k4_reciprocal_nmda_preparation_v1"
REG_SHA = "b60b523302183e1d620b27f3e255184a6b1c9208f5d6f1319e58dc15db09da83"
RUNTIME = "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435"
RESERVE = 900 * 2**20


def checked(ref):
    path = Path(ref["path"]).resolve(strict=True)
    require(sha(path) == ref["sha256"], "Bound local artifact differs: " + path.name)
    return path


def bind(path):
    return dict(path=str(path.resolve()), sha256=sha(path))


def context(jobs_path):
    from tools import kaggle_parallel_vision as kaggle
    from tools.kaggle_gpu_qualification import REGISTRY, read_registry
    from tools.upload_private_wang_bundles import validate
    from tools.verify_private_gpu_submission import pinned_runtime

    manifest = load(jobs_path)
    run_id = manifest["run_id"]
    require(run_id.startswith(PREFIX) and jobs_path.parent.name == run_id
            and manifest["schema"] == "parallel_vision_jobs_v1", "Wrong reciprocal pilot manifest")
    folder = WORK / "kaggle_parallel_vision" / run_id
    state_path = folder / "deployment.json"
    prep = load(folder / "preparation.json")
    cold = load(checked(prep["cold_source_preflight"]))
    require(prep["schema"] == SCHEMA and prep["run_id"] == run_id and Path(prep["state"]) == state_path
            and prep["jobs_manifest"] == cold["jobs_manifest"] == bind(jobs_path)
            and cold["status"] == "verified_offline_before_submission"
            and cold["exact_original_schedules"] is True and cold["paired_ownTRAIN_paths"] == 1680
            and cold["source_target_rows_included"] is False,
            "Exact original input and cold preflight are required")
    registration = checked(prep["registration"])
    require(sha(registration) == REG_SHA, "Scientific registration changed")
    verified = load(checked(load(registration)["engineering_fixture"]))
    require(verified["passed"] and len(verified["checks"]) == 11
            and all(check["passed"] for check in verified["checks"].values()), "CPU fixture is unverified")
    jobs = manifest["jobs"]
    require(len(jobs) == 3 and {job["account"]: job["profile"] for job in jobs} == ACCOUNTS["4class"]
            and sorted(job["native_plan"]["repeat"] for job in jobs) == [0, 1, 2], "Wrong private account shards")
    state = load(state_path)
    kaggle.validate_batch(manifest, state, kaggle.registered_profiles())
    registry = read_registry(REGISTRY)["accounts"]
    for job in jobs:
        validate(job)
        metadata, _, _ = kaggle.prepare_job(job)
        account = registry[job["account"]]
        pin = pinned_runtime(job)
        require(account["status"] == "passed" and account["devices"] >= 2 and account["profile"] == job["profile"]
                and job["tasks"] == ["4class"] and job["human_data_uploaded"] is False
                and job["reciprocal_nmda_fraction"] == .25 and job["reciprocal_pair"] == [2, 3]
                and metadata["is_private"] is True and metadata["enable_gpu"] is True
                and metadata["machine_shape"] == "NvidiaTeslaT4" and metadata["docker_image"] == RUNTIME
                and pin["required_nvcc_version"] == "12.8.93" and pin["requested_docker_image"] == RUNTIME,
                "Private pinned two-device qualification differs")
    return manifest, folder, state_path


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
    manifest, folder, state_path = context(jobs_path)
    jobs = manifest["jobs"]
    if args.action == "check":
        print("Three verified local W0-paired shards; no remote writes", flush=True)
        return 0
    record = folder / "parallel_native_pilot_controller.json"

    def controller(phase, **fields):
        kaggle.write_json(record, dict(phase=phase, pid=os.getpid(), run_id=manifest["run_id"],
                                      updated_at=kaggle.now(), **fields))

    with kaggle.state_lock(record):
        if args.action == "submit-monitor":
            with kaggle.state_lock(state_path):
                state = load(state_path)
                free = disk_usage(WORK).free
                require(free >= RESERVE, "Disk reserve cannot cover all three artifact banks")
                gate = folder / "pilot_dispatch_gate_01.json"
                require(not gate.exists(), "A prior dispatch attempt requires reconciliation")
                kaggle.write_json(gate, dict(task="4class", proof=bind(folder / "cold_source_preflight.json"),
                                            jobs_manifest=bind(jobs_path), free_bytes=free, reserved_bytes=RESERVE))
                controller("parallel_dispatch", task="4class", planned_accounts=len(jobs))
                submit(jobs_path, ops_root, folder, state_path, state, jobs)
                state["parallelism"] = dict(local_workers=len(jobs), jobs=len(jobs), accounts=len(jobs),
                                            scope="Three independent private account shards")
                kaggle.write_json(state_path, state)
        with kaggle.state_lock(state_path):
            return monitor(jobs_path, folder, state_path, load(state_path), jobs, controller)


if __name__ == "__main__":
    raise SystemExit(main())
