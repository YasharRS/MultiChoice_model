"""Submit one exact private t11 mechanism comparison and preserve its outputs."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
from shutil import disk_usage

from tools import kaggle_parallel_vision as kaggle
from tools.kaggle_account_quota import query
from tools.protected_kinetic_api import bind, read
from tools.upload_private_wang_bundles import upload, validate
from tools.verify_private_gpu_submission import pinned_runtime


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent/"work/kaggle_parallel_vision"
POOL = ROOT.parent/"work/pooled_human_fit_20261112_v43"
NAME = "wang-g43-k3-t11-off"
ACCOUNT = "aahm18766"
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435"
RUN_PATTERN = r"goal43-k3-t11-recurrence-\d{8}t\d{6}z"
SCORING_SHA = "689e29961da2f6d5534a0c1d22f1246ee7c7126d437982082d0f4c9616def179"
RESERVE = 900*2**20


def require(condition,message):
    if not condition:
        raise ValueError(message)


def bound(ref):
    require(bind(ref["path"]) == ref, "Bound file differs")
    return read(ref["path"])


def context(jobs_path):
    manifest = read(jobs_path)
    run = manifest["run_id"]
    require(re.fullmatch(RUN_PATTERN,run)
            and jobs_path.parent == ROOT/"dist/kaggle_parallel_vision"/run
            and manifest["schema"] == "parallel_vision_jobs_v1"
            and manifest["raw_human_upload"] is False, "Unregistered exact K3 mechanism package")
    work = WORK/run
    preparation = read(work/"preparation.json")
    cold = bound(preparation["cold_source_preflight"])
    reg = bound(preparation["registration"])
    scoring = bind(POOL/"t11_native_scoring_registration_01.json")
    require(scoring["sha256"] == SCORING_SHA
            and preparation["status"] == "prepared_offline_not_submitted"
            and preparation["jobs_manifest"] == cold["jobs_manifest"] == bind(jobs_path)
            and cold["status"] == "verified_offline_before_submission"
            and cold["fixture_rows"] == 420 and cold["exact_original_schedules"] is True
            and cold["source_target_rows_included"] is False and cold["exact_GPU_verified"] is False
            and preparation["new_native_image_paths"] == 420
            and preparation["raw_human_data_uploaded"] is False
            and len(reg["ownTRAIN_paths"]) == 420
            and reg["held_outcomes_allowed"] is False, "Original scoped package, scoring lock or cold proof differs")
    job, = manifest["jobs"]
    validate(job)
    metadata, _, fingerprint = kaggle.prepare_job(job)
    pin = pinned_runtime(job)
    account = read(WORK/"account_gpu_qualification.json")["accounts"][ACCOUNT]
    require(job["job"] == NAME and job["account"] == job["profile"] == ACCOUNT
            and job["kernel_slug"].startswith(ACCOUNT+"/"+NAME+"-") and job["tasks"] == ["3class"]
            and job["new_native_image_paths"] == 420 and job["expected_version_number"] == 1
            and job["human_data_uploaded"] is False and job["required_GPU_workers"] == 2
            and metadata["is_private"] is metadata["enable_gpu"] is True
            and metadata["machine_shape"] == "NvidiaTeslaT4"
            and metadata["docker_image"] == DOCKER and metadata["docker_image_pinning_type"] == "original"
            and pin["requested_docker_image"] == DOCKER
            and pin["required_nvcc_version"] == "12.8.93"
            and account["status"] == "passed" and account["devices"] >= 2 and account["profile"] == ACCOUNT,
            "Expected original qualified account and immutable pinned private two-device run")
    state_path = work/"deployment.json"
    state = read(state_path)
    require(state["run_id"] == run and set(state["jobs"]) == {NAME}, "Exact deployment differs")
    return job, fingerprint, state_path, state


def submit(jobs_path,job,state_path,state,stamp):
    from tools.run_goal41_k3_focal_repeat import publish_manifest

    work, saved = state_path.parent,state["jobs"][NAME]
    require(not saved.get("version_number") and not (work/"submission_intents").exists()
            and not (work/"source_publication").exists(), "Previous dispatch requires reconciliation")
    free = disk_usage(work).free
    require(free >= RESERVE, "Insufficient space for all exact published results")
    quota = query(ACCOUNT,ACCOUNT)
    require(quota["remaining_hours"] is not None and quota["remaining_hours"] > 0., "Actual account quota required")
    with kaggle.account_client(job) as client:
        require(kaggle.get_existing(client,job) is None, "Official notebook already exists; reconcile before any upload")
    saved["quota_at_dispatch"] = quota
    state["jobs_manifest"] = str(jobs_path)
    state["parallelism"] = dict(local_workers=1,jobs=1,accounts=1,scope="One exact paired CUDA mechanism control")
    kaggle.write_json(state_path,state)
    portal = publish_manifest(jobs_path,work)
    stamp("publishing_private_bundle",portal_manifest=portal,free_bytes=free,preservation_reserve_bytes=RESERVE)
    published = work/"source_publication"
    published.mkdir()
    upload(job,published/(NAME+".json"))
    receipt = read(published/(NAME+".json"))
    require(receipt["status"] == "ready_private_v1" and receipt["is_private"] is True,
            "Exact private source bundle not verified")
    preflight = kaggle.preflight_one(job,saved,state_path)
    require(preflight["ok"] and preflight["gpu_hours_remaining"] > 0
            and all(x["is_private"] for x in preflight["datasets"].values()), "Exact private input preflight failed")
    saved["preflight"] = preflight
    kaggle.write_json(state_path,state)
    stamp("submitting_exact_v1",portal_manifest=portal)
    saved.update(kaggle.submit_one(job,saved,state_path))
    require(saved["ref"] == job["kernel_slug"] and saved["version_number"] == 1, "Unexpected official version")
    state["updated_at"] = kaggle.now()
    kaggle.write_json(state_path,state)
    stamp("submitted",ref=saved["ref"],version=1,status=saved["status"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=Path,required=True)
    parser.add_argument("--action",choices=("check","submit-monitor","monitor"),required=True)
    args = parser.parse_args()
    jobs = args.jobs.resolve(strict=True)
    job,fingerprint,path,state = context(jobs)
    if args.action == "check":
        print(json.dumps(dict(status="ready_offline",ref=job["kernel_slug"],source_fingerprint=fingerprint)))
        return 0
    from tools.run_goal42_k3_lower_layer_extraction import monitor

    controller = path.parent/"t11_recurrence_controller.json"

    def stamp(phase,**fields):
        value = dict(phase=phase,pid=os.getpid(),run_id=state["run_id"],updated_at=kaggle.now(),**fields)
        kaggle.write_json(controller,value)
        print(json.dumps(value),flush=True)

    with kaggle.state_lock(controller),kaggle.state_lock(path):
        state = read(path)
        if args.action == "submit-monitor":
            try:
                submit(jobs,job,path,state,stamp)
            except Exception as exc:
                stamp("dispatch_reconciliation_required",error=kaggle.error_info(exc))
                raise
        return monitor(jobs,job,fingerprint,path,state,stamp)


if __name__ == "__main__":
    raise SystemExit(main())
