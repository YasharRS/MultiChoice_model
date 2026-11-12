"""Submit one registered exact t11 cue extraction and preserve its version."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
from shutil import disk_usage

from tools import kaggle_parallel_vision as api
from tools.protected_kinetic_api import bind, read
from tools.run_goal42_k3_lower_layer_extraction import ACCOUNT, DOCKER, monitor, require, submit
from tools.run_goal43_k3_potential_canary import ROOT, WORK, SOURCE_KERNEL
from tools.run_goal43_k4_potential_feasibility import checked


NAME = "vision-g43-k3-pot-source0"
STAGE = "research_goal43_k3_potential_source0"
CANARY_SHA = "150129317a7919f9653ba30408d14750255a8cff03c83c302f50bc9ec5470d6b"
SCORING_SHA = "fe35d10cbf57283b7e950726f59387333f04ced5d28147bb785ed7dd1bebcfa2"


def context(preparation, digest):
    path = preparation.resolve(strict=True)
    require(bind(path)["sha256"] == digest, "Exact cold full-scope receipt changed")
    cold = read(path)
    run = cold["run_id"]
    require(re.fullmatch(r"goal43-k3-potential-source0-\d{8}t\d{6}z", run)
            and path == WORK / run / "cold_source_preflight.json"
            and cold["schema"] == "goal43_K3_t11_CUDA_early_potential_source0_v1"
            and cold["status"] == "offline_prepared_not_submitted"
            and cold["fixture_rows"] == 420 and cold["gate_rows"] == 7 and cold["focal_rows"] == 2
            and cold["expected_output_chunks"] == 1, "Require exact 420-image package with the seven cue canaries")
    registration = bind(ROOT.parent / "work/pooled_human_fit_20261112_v43/k3_exact_t11_potential_scoring_registration_01.json")
    require(registration["sha256"] == SCORING_SHA, "Local score registration changed")
    score = read(checked(registration))
    canary = score["canary_review"]
    require(canary["sha256"] == CANARY_SHA and cold["original"]["canary_review"] == canary, "Verified exact seven-cue bank differs")
    checkpoint = read(checked(canary))["protected_checkpoint"]
    jobs = checked(cold["jobs"])
    manifest = read(jobs)
    job, = manifest["jobs"]
    metadata, _, fingerprint = api.prepare_job(job)
    require(manifest["run_id"] == job["run_id"] == run and jobs.parent == ROOT / "dist/kaggle_parallel_vision" / run
            and manifest["raw_human_upload"] is False and job["job"] == NAME and job["stage"] == STAGE
            and job["account"] == job["profile"] == ACCOUNT and job["tasks"] == ["3class"]
            and job["kernel_slug"].startswith(f"{ACCOUNT}/{NAME}-") and job["expected_version_number"] == 1
            and job["human_data_uploaded"] is job["snn_training"] is False
            and job["expected_checkpoint_sha256"] == {"3class": checkpoint}
            and fingerprint == cold["source_fingerprint"] and metadata == read(checked(cold["metadata"]))
            and metadata["is_private"] is metadata["enable_gpu"] is True and metadata["enable_internet"] is False
            and metadata["machine_shape"] == "NvidiaTeslaT4" and metadata["docker_image"] == DOCKER
            and metadata["docker_image_pinning_type"] == "original" and metadata["kernel_sources"] == [SOURCE_KERNEL],
            "Exact private CUDA request, inputs or checkpoint differs")
    state = WORK / run / "deployment.json"
    require(state == Path(cold["deployment"]["path"]).resolve(), "Exact deployment path differs")
    return cold, jobs, job, fingerprint, state, registration


def execute(preparation, digest, action):
    cold, jobs, job, fingerprint, path, score = context(preparation, digest)
    controller = path.parent / "potential_source0_controller.json"

    def stamp(phase, **fields):
        result = dict(phase=phase, pid=os.getpid(), run_id=cold["run_id"], scoring_registration=score,
                      updated_at=api.now(), **fields)
        api.write_json(controller, result)
        print(json.dumps(result), flush=True)

    with api.state_lock(controller), api.state_lock(path):
        state = read(path)
        require(state["run_id"] == cold["run_id"] and set(state["jobs"]) == {NAME}, "Exact deployment differs")
        if action == "submit-monitor":
            require(bind(path) == cold["deployment"] and not controller.exists()
                    and not (path.parent / "submission_intents").exists(),
                    "Previous dispatch requires reconciliation")
            require(disk_usage(path.parent).free >= 530 * 2**20, "Keep room for exact-version artifacts")
            submit(jobs, job, path, state, stamp)
        return monitor(jobs, job, fingerprint, path, state, stamp)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--action", choices=("check", "submit-monitor", "monitor"), required=True)
    args = parser.parse_args()
    if args.action == "check":
        _, jobs, job, fingerprint, _, score = context(args.preparation, args.digest)
        print(json.dumps(dict(status="ready_offline", manifest=bind(jobs), ref=job["kernel_slug"],
                              source_fingerprint=fingerprint, scoring_registration=score)))
    else:
        raise SystemExit(execute(**vars(args)))
