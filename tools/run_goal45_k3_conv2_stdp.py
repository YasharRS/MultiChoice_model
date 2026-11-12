"""Submit, preserve, or review the one registered exact-version K3 visual pilot."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
from shutil import disk_usage

from tools import kaggle_parallel_vision as kaggle
from tools.protected_kinetic_api import bind, read


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work/kaggle_parallel_vision"
ACCOUNT = "aahm18766"
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435"
NAME = "vision-g45-k3-conv2-stdp"
REPORT_ROOT = "goal45_conv2_visual_TRAIN/"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def context(jobs):
    manifest = read(jobs)
    run_id = manifest["run_id"]
    require(re.fullmatch(r"goal45-k3-conv2-stdp-\d{8}t\d{6}z", run_id)
                  and jobs.parent == ROOT / "dist/kaggle_parallel_vision" / run_id
                  and manifest["raw_human_upload"] is False, "Expected one locked visual-only experiment")
    job, = manifest["jobs"]
    work = WORK / run_id
    cold_path = work / "cold_source_preflight.json"
    cold = read(cold_path)
    metadata, _, fingerprint = kaggle.prepare_job(job)
    require(cold["jobs"] == bind(jobs) and cold["source_fingerprint"] == fingerprint
                  and cold["plan"]["sha256"] == job["fixture_sha256"] and not cold["human_outcomes_opened"]
                  and not cold["held_outcomes_opened"] and cold["protected_reference"] == "t11"
                  and job["job"] == NAME and job["tasks"] == ["3class"]
                  and job["account"] == job["profile"] == ACCOUNT
                  and job["expected_version_number"] == 1 and job["snn_training"] is True
                  and job["human_data_uploaded"] is False and metadata["is_private"] is True
                  and metadata["enable_internet"] is False and metadata["enable_gpu"] is True
                  and metadata["docker_image"] == DOCKER and metadata["docker_image_pinning_type"] == "original"
                  and metadata["machine_shape"] == "NvidiaTeslaT4"
                  and metadata["kernel_sources"] == ["ibrainbytes/snn-3c-k8teach-20261031t201300z/1"],
                  "The locked private source or training scope differs")
    return job, fingerprint, work / "deployment.json", cold_path


def submit(jobs, job, state_path, state, stamp):
    from tools import run_goal42_k3_lower_layer_extraction as exact

    work, saved = state_path.parent, state["jobs"][NAME]
    require(saved["status"] == "PREPARED_NOT_SUBMITTED" and not saved.get("version_number")
                  and not (work / "submission_intents").exists(), "Previous submission needs reconciliation")
    require(disk_usage(work).free >= 640 * 2**20, "Not enough space to preserve the output and save reserve")
    preflight = kaggle.preflight_one(job, saved, state_path)
    require(preflight["ok"] and preflight["gpu_hours_remaining"] > 0
                  and all(item["is_private"] for item in preflight["datasets"].values()),
                  "The exact private data and available GPU quota must be verified")
    saved.update(preflight=preflight, quota_at_dispatch=exact.query(ACCOUNT, ACCOUNT))
    state["parallelism"] = dict(local_workers=1, jobs=1, accounts=1, scope="One sequential Conv2 STDP pass")
    mirror = exact.publish_manifest(jobs, work)
    kaggle.write_json(state_path, state)
    stamp("submitting_exact_v1", portal_manifest=mirror, preflight=preflight)
    saved.update(kaggle.submit_one(job, saved, state_path))
    require(saved["version_number"] == 1, "Expected exactly the registered first version")
    state["updated_at"] = kaggle.now()
    kaggle.write_json(state_path, state)


def review(jobs, job, fingerprint, state_path, cold_path):
    import numpy as np
    import torch
    from types import SimpleNamespace
    from tools.collect_kaggle_wang_results import Inventory
    from tools import build_goal40_k4_lower_layer_cuda_canary as archived
    from tools.validate_goal38_reporting_folds import checked
    from vision.checkpoints import state_sha256
    from vision import conv2_visual_pilot as pilot

    work = state_path.parent
    output = work / "independent_visual_review_01.json"
    require(not output.exists(), "Keep the original independent visual review")
    terminal_path = work / "terminal_deployment_01.json"
    terminal = read(terminal_path)["jobs"][NAME]
    require(terminal["status"] == "COMPLETE" and terminal["version_number"] == 1
            and terminal["ref"] == job["kernel_slug"] and terminal["source_fingerprint"] == fingerprint,
            "Require an exact COMPLETE terminal deployment")
    official_path = work / "server_submission_validation_01.json"
    official = read(official_path)
    proof, = official["jobs"]
    docker_path = work / "server_docker_pin_validation_01.json"
    docker = read(docker_path)
    require(official["status"] == "verified" and official["jobs_manifest_sha256"] == bind(jobs)["sha256"]
            and proof["ref"] == docker["ref"] == job["kernel_slug"] and proof["version"] == docker["version"] == 1
            and proof["source_fingerprint"] == docker["source_fingerprint"] == fingerprint
            and proof["is_private"] is True and proof["enable_gpu"] is True and docker["docker_image"] == DOCKER,
            "Official Kaggle source, privacy or exact runtime request differs")
    inventory_path = work / "artifact_inventory" / (NAME + ".json")
    inv = Inventory(inventory_path, job, terminal, work)
    require(inv.value["backup_complete"] and all(
        name in inv.verified for name, item in inv.files.items() if item["currently_published"]
    ), "Every published exact-version artifact must be rehashed")
    cold = read(cold_path)
    plan = read(checked(cold["plan"]))
    require(bind(checked(cold["worker"])) == cold["worker"], "Registered pilot source differs")
    report = inv.json(REPORT_ROOT + "report.json")
    runtime = report["runtime"]
    require(report["status"] == "complete" and report["ref"] == job["kernel_slug"]
            and report["version_number"] == 1 and report["plan_sha256"] == job["fixture_sha256"]
            and report["code_sha256"] == job["bundle_sha256"] and report["checkpoint"] == plan["checkpoint"]
            and report["train_sources_digest"] == plan["train_sources_digest"]
            and report["human_data_used"] is report["visual_TEST_pixels_used"] is False
            and report["native_image_paths"] == 0 and report["diagnostic_rows"] == len(plan["diagnostic"]) == 1410
            and runtime["cuda"] == "12.8" and runtime["torch"] == "2.11.0+cu128"
            and runtime["capability"] == [7, 5] and "T4" in runtime["gpu"],
            "Worker scope, exact protected identity or actual T4 runtime differs")
    require([row["position"] for row in report["canary"]] == plan["canary_positions"]
            and len(report["canary"]) == 5
            and all(row["digests"] == plan["canary_hashes"][str(row["position"])] for row in report["canary"]),
            "The five original visual-TRAIN feature hashes must match before training")
    weight = inv.get(REPORT_ROOT + "layer2/saved_l2.net")
    resume = inv.get(REPORT_ROOT + "layer2/resume.pt")
    old_cases = read(checked(dict(path=str(archived.OUT / "lower_layer_forward_registration_01.json"),
                                  sha256=archived.FIXTURE_SHA)))["cases"]
    parent_ref = old_cases["3class"]["checkpoint"]
    require(parent_ref["sha256"] == plan["checkpoint"]["checkpoint_sha256"]
            and bind(weight)["sha256"] == report["candidate_sha256"], "Candidate or parent weight receipt differs")
    parent = torch.load(checked(parent_ref), map_location="cpu", weights_only=True)
    candidate = torch.load(weight, map_location="cpu", weights_only=True)
    restored = torch.load(resume, map_location="cpu", weights_only=True)
    require(parent.keys() == candidate.keys() == restored["model_state_dict"].keys()
            and state_sha256(SimpleNamespace(state_dict=lambda: candidate)) == report["parameters"]
            and all(torch.equal(candidate[key], value) for key, value in restored["model_state_dict"].items())
            and restored["completed_epoch"] == restored["target_epochs"] == 1
            and restored["scheduler_counters"] == {"spk_cnt1":0,"spk_cnt2":397,"spk_cnt3":0}
            and restored["history"] == report["training"]["history"]
            and restored["history"][0]["presentations"] == len(plan["updates"]) == 897,
            "The complete single-epoch candidate and exact resume disagree")
    changes = [key for key in candidate if not torch.equal(parent[key], candidate[key])]
    require(changes == report["changed_state_names"]
            and all(key == "conv2.weight" or key.startswith("stdp2.") for key in changes)
            and report["activation"] == [5.,5.,10.,plan["checkpoint"]["channel_threshold_sha256"]],
            "Non-Conv2 parameters or the physical thresholds changed")
    old_weight, new_weight = (arm["conv2.weight"].numpy() for arm in (parent,candidate))
    require(np.isfinite(new_weight).all() and ((0. <= new_weight) & (new_weight <= 1.)).all()
            and int(np.count_nonzero(new_weight != old_weight)) == report["changed_weights"]
            and np.isclose(np.mean(new_weight * (1. - new_weight)),report["final_C"], rtol=1e-6, atol=1e-9),
            "Conv2 weight or convergence summary differs")
    feature_file = inv.get(REPORT_ROOT + "diagnostic_counts.npz")
    require(bind(feature_file)["sha256"] == report["diagnostic_sha256"], "Candidate feature file differs")
    with np.load(feature_file, allow_pickle=False) as measured, np.load(checked(cold["protected_counts"]), allow_pickle=False) as protected:
        comparison = pilot.compare_counts(protected["counts"], measured["counts"], plan)
    telemetry_file = inv.get(REPORT_ROOT + "gpu_samples.jsonl")
    samples = [json.loads(line) for line in telemetry_file.read_text(encoding="utf-8").splitlines()]
    require(samples and all(row["ref"] == job["kernel_slug"] and row["version_number"] == 1 for row in samples)
            and any(gpu["index"] == 0 and "T4" in gpu["name"] and gpu["utilization_percent"] > 0
                    for row in samples for gpu in row["gpus"]), "Actual exact-version T4 work was not observed")
    result = dict(schema="goal45_K3_visual_TRAIN_conv2_stdp_review_v1", status="verified_visual_TRAIN_only",
                  ref=job["kernel_slug"], version=1, cold_preflight=bind(cold_path), terminal=bind(terminal_path),
                  official_source=bind(official_path), official_docker=bind(docker_path), inventory=bind(inventory_path),
                  parent=parent_ref, weight=bind(weight), resume=bind(resume), candidate_counts=bind(feature_file),
                  published_files=inv.value["currently_published_files"], telemetry=bind(telemetry_file),
                  runtime=runtime, initial_C=report["initial_C"], final_C=report["final_C"],
                  changed_weights=report["changed_weights"], elapsed_seconds=report["elapsed_seconds"],
                  comparison=comparison, candidate_promoted=False, held_outcomes_read=False,
                  human_fit_accepted=False, new_native_paths=0)
    return archived.json_write(output, result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--action", choices=("check", "submit-monitor", "monitor", "review"), required=True)
    args = parser.parse_args()
    jobs = args.jobs.resolve(strict=True)
    job, fingerprint, state_path, cold_path = context(jobs)
    if args.action == "review":
        print(json.dumps(review(jobs, job, fingerprint, state_path, cold_path)))
        return 0
    if args.action == "check":
        print(json.dumps(dict(status="offline_checked", ref=job["kernel_slug"], source_fingerprint=fingerprint)))
        return 0
    from tools import run_goal42_k3_lower_layer_extraction as exact

    controller = state_path.parent / "exact_conv2_controller.json"

    def stamp(phase, **fields):
        payload = dict(phase=phase, pid=os.getpid(), run_id=job["run_id"], updated_at=kaggle.now(), **fields)
        kaggle.write_json(controller, payload)
        print(json.dumps(payload), flush=True)

    with kaggle.state_lock(controller), kaggle.state_lock(state_path):
        state = read(state_path)
        if args.action == "submit-monitor":
            try:
                submit(jobs, job, state_path, state, stamp)
            except Exception as exc:
                stamp("check_dispatch_state", error=kaggle.error_info(exc))
                raise
        return exact.monitor(jobs, job, fingerprint, state_path, state, stamp)


if __name__ == "__main__":
    raise SystemExit(main())
