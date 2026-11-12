"""Submit once and preserve the one registered private K3 t11 repeat extension."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
from shutil import disk_usage
import time

from tools import kaggle_parallel_vision as kaggle
from tools.backup_vision_outputs import one as backup
from tools.kaggle_account_quota import query
from tools.protected_kinetic_api import bind, read
from tools.upload_private_wang_bundles import upload, validate
from tools.verify_private_gpu_submission import pinned_runtime, verify


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work/kaggle_parallel_vision"
PREFIX = "goal41-k3-t11-focal-r10-"
NAME = "wang-g41-k3-t11-r10"
ACCOUNT = "yasharrs"
PIN = "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435"
TERMINAL = {"COMPLETE", "ERROR", "CANCELLED", "CANCEL_ACKNOWLEDGED"}
RESERVE = 800 * 2**20


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bound(ref):
    require(bind(ref["path"]) == ref, "Bound preparation file changed")
    return read(ref["path"])


def context(manifest_path):
    manifest = read(manifest_path)
    run = manifest["run_id"]
    require(re.fullmatch(PREFIX + r"\d{8}t\d{6}z", run) and manifest_path.parent.name == run
            and manifest["schema"] == "parallel_vision_jobs_v1", "Unexpected run manifest")
    work = WORK / run
    preparation = read(work / "preparation.json")
    cold = bound(preparation["cold_source_preflight"])
    require(preparation["schema"] == "goal41_k3_t11_focal_r10_preparation_v1"
            and preparation["status"] == "prepared_offline_not_submitted"
            and preparation["jobs_manifest"] == cold["jobs_manifest"] == bind(manifest_path)
            and cold["status"] == "verified_offline_before_submission"
            and preparation["new_native_image_paths"] == cold["new_native_image_paths"] == 70
            and cold["exact_original_schedules"] is True and cold["source_target_rows_included"] is False
            and cold["fresh_seed_count"] == 7 and cold["technical_anchor_batches"] == 1,
            "Exact offline repeat preparation and its cold source proof required")
    bound(preparation["registration"])
    job, = manifest["jobs"]
    require(job["job"] == NAME and job["account"] == job["profile"] == ACCOUNT
            and job["kernel_slug"].split("/")[0] == ACCOUNT and job["tasks"] == ["3class"]
            and job["expected_version_number"] == 1 and job["human_data_uploaded"] is False,
            "Expected one private K3 repeat job owned by the registered account")
    validate(job)
    metadata, _, fingerprint = kaggle.prepare_job(job)
    runtime = pinned_runtime(job)
    account = read(WORK / "account_gpu_qualification.json")["accounts"][ACCOUNT]
    require(metadata["is_private"] is True and metadata["enable_gpu"] is True
            and metadata["machine_shape"] == "NvidiaTeslaT4" and metadata["docker_image"] == PIN
            and runtime["requested_docker_image"] == PIN and runtime["required_nvcc_version"] == "12.8.93"
            and account["status"] == "passed" and account["devices"] >= 2 and account["profile"] == ACCOUNT,
            "Expected qualified private T4 account and exact pinned environment")
    state_path = work / "deployment.json"
    require(read(state_path)["run_id"] == run, "Deployment belongs to another run")
    return work, state_path, job, fingerprint


def publish_manifest(manifest_path, work):
    portal = ROOT.parent / "Multichoice_model/dist/kaggle_parallel_vision" / work.name / "jobs_manifest.json"
    portal.parent.mkdir(parents=True, exist_ok=True)
    if not portal.exists():
        with portal.open("xb") as stream:
            stream.write(manifest_path.read_bytes())
    require(bind(portal)["sha256"] == bind(manifest_path)["sha256"], "Portal manifest changed")
    return bind(portal)


def launch(manifest_path, work, state_path, job, stamp):
    state = read(state_path)
    saved = state["jobs"].setdefault(NAME, dict(job=NAME, account=ACCOUNT, profile=ACCOUNT, ref=job["kernel_slug"]))
    require(not saved.get("version_number") and not (work / "submission_intents").exists()
            and not (work / "source_publication").exists(), "Prior dispatch requires reconciliation")
    free = disk_usage(work).free
    require(free >= RESERVE, "Insufficient storage to preserve repeat outputs")
    quota = query(ACCOUNT, ACCOUNT)
    require(quota["remaining_hours"] is not None and quota["remaining_hours"] > 0., "No measured remaining GPU quota")
    state["jobs_manifest"] = str(manifest_path)
    state["parallelism"] = dict(local_workers=1, jobs=1, accounts=1, scope="One pinned two-device native notebook")
    saved["quota_at_dispatch"] = quota
    kaggle.write_json(state_path, state)
    portal = publish_manifest(manifest_path, work)
    stamp("publishing_private_code", portal_manifest=portal, free_bytes=free, preserved_reserve_bytes=RESERVE)
    source = work / "source_publication"
    source.mkdir()
    receipt = upload(job, source / (NAME + ".json"))
    require(receipt["status"] == "ready_private_v1" and receipt["is_private"] is True,
            "Exact private v1 code bundle must be verified before notebook submission")
    preflight = kaggle.preflight_one(job, saved, state_path)
    require(preflight["ok"] is True and all(item["is_private"] for item in preflight["datasets"].values()),
            "Exact private source preflight failed")
    saved["preflight"] = preflight
    kaggle.write_json(state_path, state)
    stamp("submitting_once", portal_manifest=portal)
    saved.update(kaggle.submit_one(job, saved, state_path))
    require(saved["version_number"] == 1 and saved["ref"] == job["kernel_slug"], "Unexpected server identity")
    state["updated_at"] = kaggle.now()
    kaggle.write_json(state_path, state)
    print(json.dumps(dict(ref=saved["ref"], version=1, status=saved["status"])), flush=True)


def monitor(manifest_path, work, state_path, job, fingerprint, stamp):
    state = read(state_path)
    saved = state["jobs"][NAME]
    require(saved["version_number"] == 1 and saved["ref"] == job["kernel_slug"]
            and saved["source_fingerprint"] == fingerprint, "Monitor requires exact submitted version and source")
    official = work / "server_submission_validation_01.json"
    last, empty_terminal = None, 0
    while True:
        proof_error = None
        try:
            if not official.exists():
                verify(manifest_path, state_path, official)
            proof = read(official)
            server, = proof["jobs"]
            require(proof["status"] == "verified" and proof["jobs_manifest_sha256"] == bind(manifest_path)["sha256"]
                    and server["version"] == 1 and server["ref"] == saved["ref"]
                    and server["source_fingerprint"] == fingerprint
                    and server["is_private"] is True and server["enable_gpu"] is True
                    and server["requested_docker_image"] == PIN and server["required_nvcc_version"] == "12.8.93",
                    "Official server proof does not match this private pinned version")
        except Exception as exc:
            proof_error = kaggle.error_info(exc)
        try:
            saved.update(kaggle.status_one(job, saved, state_path))
            state["updated_at"] = kaggle.now()
            kaggle.write_json(state_path, state)
            inv = backup(job, saved, work)
            terminal = saved["status"] in TERMINAL and inv["session_status"] == saved["status"]
            status = dict(ref=saved["ref"], version=1, status=saved["status"],
                          artifacts_available=inv["currently_published_files"], artifacts_downloaded=inv["downloaded_files"])
            if status != last:
                print(json.dumps(status), flush=True)
                last = status
            stamp("exact_version_monitoring", official_proof_error=proof_error, **status)
            if terminal and inv["status"] == "no_outputs" and not inv["listing_stale"]:
                empty_terminal += 1
            else:
                empty_terminal = 0
            if terminal and (inv["backup_complete"] or (saved["status"] != "COMPLETE" and empty_terminal >= 2)):
                terminal_file = work / "terminal_deployment_01.json"
                if not terminal_file.exists():
                    with terminal_file.open("xb") as stream:
                        stream.write(state_path.read_bytes())
                require(read(terminal_file)["jobs"][NAME]["ref"] == saved["ref"]
                        and read(terminal_file)["jobs"][NAME]["status"] == saved["status"],
                        "Preserved terminal deployment differs from the verified version")
                stamp("preserved_terminal", terminal_deployment=bind(terminal_file), official_proof_error=proof_error,
                      inventory=bind(work / "artifact_inventory" / (NAME + ".json")), **status)
                return int(saved["status"] != "COMPLETE" or proof_error is not None)
        except Exception as exc:
            stamp("observation_requires_recheck", error=kaggle.error_info(exc))
        time.sleep(30)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--action", choices=("check", "submit-monitor", "monitor"), required=True)
    args = parser.parse_args()
    manifest_path = args.jobs.resolve(strict=True)
    work, state_path, job, fingerprint = context(manifest_path)
    if args.action == "check":
        print(json.dumps(dict(status="ready_offline", planned_paths=70, source_fingerprint=fingerprint)))
        return 0
    controller = work / "exact_repeat_controller.json"

    def stamp(phase, **fields):
        kaggle.write_json(controller, dict(phase=phase, pid=os.getpid(), run_id=work.name,
                                          updated_at=kaggle.now(), **fields))

    with kaggle.state_lock(controller), kaggle.state_lock(state_path):
        if args.action == "submit-monitor":
            try:
                launch(manifest_path, work, state_path, job, stamp)
            except Exception as exc:
                stamp("dispatch_requires_reconciliation", error=kaggle.error_info(exc))
                raise
        return monitor(manifest_path, work, state_path, job, fingerprint, stamp)


if __name__ == "__main__":
    raise SystemExit(main())
