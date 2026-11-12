"""Run and preserve the registered exact t11 subthreshold image canaries."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
from shutil import disk_usage

from tools import kaggle_parallel_vision as api
from tools.protected_kinetic_api import bind, read
from tools.run_goal42_k3_lower_layer_extraction import ACCOUNT, DOCKER, monitor, require, submit
from tools.run_goal43_k4_potential_feasibility import checked


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work/kaggle_parallel_vision"
DESIGN = ROOT / "research/GOAL43_K3_PRETHRESHOLD_20261112.json"
DESIGN_SHA = "8385b3b6e700bb67cbfcd6af2737ff19b2ade1c8b30177acade9e00fa4c32aaa"
NAME = "vision-g43-k3-pot-canary"
STAGE = "research_goal43_k3_potential_canary"
SOURCE_KERNEL = "ibrainbytes/snn-3c-k8teach-20261031t201300z/1"


def context(preparation, digest):
    preparation = preparation.resolve(strict=True)
    require(bind(preparation)["sha256"] == digest, "Exact offline canary receipt changed")
    cold = read(preparation)
    run = cold["run_id"]
    require(re.fullmatch(r"goal43-k3-potential-canary-\d{8}t\d{6}z", run)
            and preparation == WORK / run / "cold_source_preflight.json"
            and cold["schema"] == "goal43_K3_t11_CUDA_early_potential_feasibility_v1"
            and cold["status"] == "offline_prepared_not_submitted"
            and cold["fixture_rows"] == 7 and cold["gate_rows"] == 5 and cold["focal_rows"] == 2
            and cold["expected_output_chunks"] == 1,
            "Only the registered seven-image feasibility package may run")
    design_ref = bind(DESIGN)
    require(design_ref["sha256"] == DESIGN_SHA, "Prospective ownTRAIN restriction changed")
    design = read(checked(design_ref))
    jobs = checked(cold["jobs"])
    manifest = read(jobs)
    job, = manifest["jobs"]
    metadata, _, fingerprint = api.prepare_job(job)
    require(manifest["run_id"] == job["run_id"] == run and jobs.parent == ROOT / "dist/kaggle_parallel_vision" / run
            and manifest["raw_human_upload"] is False and job["job"] == NAME and job["stage"] == STAGE
            and job["account"] == job["profile"] == ACCOUNT and job["tasks"] == ["3class"]
            and job["kernel_slug"].startswith(f"{ACCOUNT}/{NAME}-") and job["expected_version_number"] == 1
            and job["human_data_uploaded"] is job["snn_training"] is False
            and job["expected_checkpoint_sha256"] == {"3class": design["checkpoint_sha256"]}
            and fingerprint == cold["source_fingerprint"] and metadata == read(checked(cold["metadata"]))
            and metadata["is_private"] is metadata["enable_gpu"] is True and metadata["enable_internet"] is False
            and metadata["machine_shape"] == "NvidiaTeslaT4" and metadata["docker_image"] == DOCKER
            and metadata["docker_image_pinning_type"] == "original" and metadata["kernel_sources"] == [SOURCE_KERNEL],
            "Exact private CUDA source, inputs, version, or protected checkpoint differs")
    state = WORK / run / "deployment.json"
    require(state == Path(cold["deployment"]["path"]).resolve(), "Expected exact canary deployment")
    return cold, jobs, job, fingerprint, state, design_ref


def execute(preparation, digest, action):
    cold, jobs, job, fingerprint, state_path, design = context(preparation, digest)
    controller = state_path.parent / "potential_canary_controller.json"

    def stamp(phase, **fields):
        report = dict(phase=phase, pid=os.getpid(), run_id=cold["run_id"], design=design,
                      updated_at=api.now(), **fields)
        api.write_json(controller, report)
        print(json.dumps(report), flush=True)

    with api.state_lock(controller), api.state_lock(state_path):
        state = read(state_path)
        require(state["run_id"] == cold["run_id"] and set(state["jobs"]) == {NAME}, "Exact deployment changed")
        if action == "submit-monitor":
            require(bind(state_path) == cold["deployment"] and not controller.exists()
                    and not (state_path.parent / "submission_intents").exists(),
                    "Previous dispatch requires reconciliation")
            require(disk_usage(state_path.parent).free >= 512 * 2**20, "Keep room for exact-version artifacts")
            submit(jobs, job, state_path, state, stamp)
        return monitor(jobs, job, fingerprint, state_path, state, stamp)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--action", choices=("check", "submit-monitor", "monitor"), required=True)
    args = parser.parse_args()
    if args.action == "check":
        _, jobs, job, fingerprint, _, design = context(args.preparation, args.digest)
        print(json.dumps(dict(status="ready_offline", manifest=bind(jobs), ref=job["kernel_slug"],
                              source_fingerprint=fingerprint, design=design)))
    else:
        raise SystemExit(execute(**vars(args)))
