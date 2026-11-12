"""Submit one frozen K3 feature job, then preserve its exact-version output."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
from shutil import disk_usage
from time import monotonic, sleep

from tools import kaggle_parallel_vision as kaggle
from tools.backup_vision_outputs import one as backup
from tools.kaggle_account_quota import query
from tools.protected_kinetic_api import bind, read
from tools.run_goal41_k3_focal_repeat import publish_manifest
from tools.verify_private_gpu_submission import verify


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work/kaggle_parallel_vision"
ACCOUNT = "aahm18766"
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435"
TERMINAL = {"COMPLETE", "ERROR", "CANCELLED", "CANCEL_ACKNOWLEDGED"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def context(jobs_path):
    manifest = read(jobs_path)
    run_id = manifest["run_id"]
    require(re.fullmatch(r"goal42-k3-lower-layer-extract-\d{8}t\d{6}z", run_id)
            and jobs_path.parent == ROOT / "dist/kaggle_parallel_vision" / run_id
            and manifest["schema"] == "parallel_vision_jobs_v1"
            and manifest["raw_human_upload"] is False, "Unregistered feature extraction")
    job, = manifest["jobs"]
    work = WORK / run_id
    cold = read(work / "cold_source_preflight.json")
    metadata, _, fingerprint = kaggle.prepare_job(job)
    require(cold["jobs"] == bind(jobs_path) and cold["source_fingerprint"] == fingerprint
            and cold["fixture_rows"] == 420 and cold["gate_rows"] == 5 and cold["code_compiles"] is True
            and cold["human_outcomes_opened"] is False, "Cold source/ownTRAIN registration differs")
    require(job["tasks"] == ["3class"] and job["account"] == job["profile"] == ACCOUNT
            and job["kernel_slug"].startswith(ACCOUNT + "/") and job["expected_version_number"] == 1
            and job["snn_training"] is job["human_data_uploaded"] is False
            and metadata["is_private"] is metadata["enable_gpu"] is True
            and metadata["enable_internet"] is False and metadata["machine_shape"] == "NvidiaTeslaT4"
            and metadata["docker_image"] == DOCKER and metadata["docker_image_pinning_type"] == "original"
            and metadata["kernel_sources"] == ["ibrainbytes/snn-3c-k8teach-20261031t201300z/1"],
            "Preserve exact private accelerator, graph and trained input")
    state_path = work / "deployment.json"
    state = read(state_path)
    require(state["run_id"] == run_id and set(state["jobs"]) == {job["job"]}, "Deployment identity differs")
    return job, fingerprint, state_path, state


def submit(jobs_path, job, state_path, state, stamp):
    work, saved = state_path.parent, state["jobs"][job["job"]]
    require(not saved.get("version_number") and not (work / "submission_intents").exists(),
            "Previous submission requires reconciliation")
    require(disk_usage(work).free >= 128 * 2**20, "Need 128 MiB for source and artifact preservation")
    preflight = kaggle.preflight_one(job, saved, state_path)
    require(preflight["ok"] and preflight["gpu_hours_remaining"] > 0
            and all(item["is_private"] for item in preflight["datasets"].values()),
            "Pinned private sources and measured GPU allowance required")
    saved["preflight"] = preflight
    saved["quota_at_dispatch"] = query(ACCOUNT, ACCOUNT)
    state["jobs_manifest"] = str(jobs_path)
    state["parallelism"] = dict(local_workers=1, jobs=1, accounts=1, scope="Frozen K3 features and five-image parity gate")
    mirror = publish_manifest(jobs_path, work)
    kaggle.write_json(state_path, state)
    stamp("submitting_exact_v1", portal_manifest=mirror, preflight=preflight)
    saved.update(kaggle.submit_one(job, saved, state_path))
    state["updated_at"] = kaggle.now()
    kaggle.write_json(state_path, state)


def official_proof(jobs_path, job, state_path, fingerprint):
    root = state_path.parent
    source = root / "server_submission_validation_01.json"
    if not source.exists():
        verify(jobs_path, state_path, source)
    proof = read(source)
    row, = proof["jobs"]
    require(proof["status"] == "verified" and proof["jobs_manifest_sha256"] == bind(jobs_path)["sha256"]
            and row["ref"] == job["kernel_slug"] and row["version"] == 1
            and row["source_fingerprint"] == fingerprint, "Official source is not the submitted v1")
    docker = root / "server_docker_pin_validation_01.json"
    if not docker.exists():
        with kaggle.account_client(job) as client:
            existing = kaggle.get_existing(client, job)
        require(existing is not None and existing.metadata.current_version_number == 1
                and existing.metadata.docker_image == DOCKER
                and kaggle.notebook_fingerprint(existing.blob.source) == fingerprint,
                "Official Docker/source differs")
        kaggle.write_json(docker, dict(status="verified_official_docker_and_source", ref=job["kernel_slug"],
                         version=1, private=True, gpu_request="NvidiaTeslaT4", docker_image=DOCKER,
                         source_fingerprint=fingerprint, checked_at=kaggle.now(), runtime_cuda_verified=False))
    row = read(docker)
    require(row["ref"] == job["kernel_slug"] and row["version"] == 1
            and row["source_fingerprint"] == fingerprint and row["docker_image"] == DOCKER,
            "Docker receipt is not the submitted v1")
    return bind(source), bind(docker)


def monitor(jobs_path, job, fingerprint, state_path, state, stamp):
    work, saved = state_path.parent, state["jobs"][job["job"]]
    require(saved.get("version_number") == 1 and saved["ref"] == job["kernel_slug"]
            and saved["source_fingerprint"] == fingerprint, "Monitor only the exact submitted v1")
    expires = monotonic() + 1800
    empty_terminal_checks = 0
    previous = None
    while monotonic() < expires:
        try:
            proof_error = None
            official = docker = None
            try:
                official, docker = official_proof(jobs_path, job, state_path, fingerprint)
            except Exception as exc:
                proof_error = kaggle.error_info(exc)
            saved.update(kaggle.status_one(job, saved, state_path))
            state["updated_at"] = kaggle.now()
            kaggle.write_json(state_path, state)
            inv = backup(job, saved, work)
            terminal = saved["status"] in TERMINAL and inv["session_status"] == saved["status"]
            status = dict(ref=saved["ref"], version=1, status=saved["status"],
                          artifacts_available=inv["currently_published_files"], artifacts_downloaded=inv["downloaded_files"],
                          official_source=official, official_docker=docker, proof_error=proof_error)
            if status != previous:
                stamp("monitoring_exact_v1", **status)
                previous = status
            if terminal and inv["status"] == "no_outputs" and not inv["listing_stale"]:
                empty_terminal_checks += 1
            else:
                empty_terminal_checks = 0
            preserved_failure_without_files = saved["status"] != "COMPLETE" and empty_terminal_checks >= 2
            if terminal and (inv["backup_complete"] or preserved_failure_without_files):
                frozen = work / "terminal_deployment_01.json"
                if not frozen.exists():
                    with frozen.open("xb") as stream:
                        stream.write(state_path.read_bytes())
                require(read(frozen)["jobs"][job["job"]]["status"] == saved["status"], "Terminal snapshot differs")
                inventory = bind(work / "artifact_inventory" / (job["job"] + ".json"))
                quota_path = work / "terminal_account_quota_observation_01.json"
                if not quota_path.exists():
                    before = saved["quota_at_dispatch"]
                    try:
                        after = query(ACCOUNT, ACCOUNT)
                        used_difference = after["used_hours"] - before["used_hours"]
                        kaggle.write_json(quota_path, dict(before=before, after=after,
                                          observed_account_used_hours_difference=used_difference,
                                          attribution="Account-wide observation; not exact notebook billing."))
                    except Exception as exc:
                        kaggle.write_json(quota_path, dict(before=before, error=kaggle.error_info(exc)))
                stamp("preserved_terminal", terminal_deployment=bind(frozen), inventory=inventory,
                      account_quota=bind(quota_path), **status)
                return int(saved["status"] != "COMPLETE" or proof_error is not None)
        except Exception as exc:
            stamp("observation_recheck", error=kaggle.error_info(exc), ref=saved["ref"], version=1)
        sleep(25)
    stamp("observation_window_elapsed", ref=saved["ref"], version=1, status=saved["status"])
    return 2


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--action", choices=("check", "submit-monitor", "monitor"), required=True)
    args = parser.parse_args()
    jobs_path = args.jobs.resolve(strict=True)
    job, fingerprint, state_path, state = context(jobs_path)
    if args.action == "check":
        print(json.dumps(dict(status="checked_offline", ref=job["kernel_slug"], source_fingerprint=fingerprint)))
        return 0
    controller = state_path.parent / "exact_extraction_controller.json"

    def stamp(phase, **fields):
        value = dict(phase=phase, pid=os.getpid(), run_id=state["run_id"], updated_at=kaggle.now(), **fields)
        kaggle.write_json(controller, value)
        print(json.dumps(value), flush=True)

    with kaggle.state_lock(controller), kaggle.state_lock(state_path):
        # Reload state after acquiring ownership to prevent a second dispatch.
        state = read(state_path)
        if args.action == "submit-monitor":
            try:
                submit(jobs_path, job, state_path, state, stamp)
            except Exception as exc:
                stamp("dispatch_reconciliation_required", error=kaggle.error_info(exc))
                raise
        return monitor(jobs_path, job, fingerprint, state_path, state, stamp)


if __name__ == "__main__":
    raise SystemExit(main())

