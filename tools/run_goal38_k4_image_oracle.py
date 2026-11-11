"""Operate the sealed Goal38 K4 image oracle after the exact K3 oracle backup."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

from tools.column_joint_source import verify_notebook_job
from tools.kaggle_account_quota import query as quota
from tools.kaggle_parallel_vision import (
    account_client, adopt_existing, get_existing, prepare_job, safe_message, state_lock, write_json,
)
from tools.protected_kinetic_api import bind, read, sha
from tools.queue_goal38_descriptive_native import process_matches
from tools.run_goal37_recurrence_native import TERMINAL, WEIGHTS
from tools.run_goal37_temporal import complete_inventory
from tools.run_goal38_k3_image_oracle import (
    PRESERVED, ROOT, WORK, SCHEMA as K3_CONTROLLER, active_goal, checked, require, utc,
)
from tools.upload_private_wang_bundles import validate as validate_private_source


MODULE = "tools.run_goal38_k4_image_oracle"
K3_MODULE = "tools.run_goal38_k3_image_oracle"
SCHEMA = "goal38_K4_image_oracle_controller_v1"
PREPARATION = "goal38_K4_image_oracle_notebook_preparation_v1"
REVIEW = "goal38_K4_image_oracle_package_validation_v1"
SCOPE = "same_cohort_target_informed_K4_R0_diagnostic_only"
OBSERVATION_SECONDS = 24 * 3600
SOURCES = (
    "tools/run_goal38_k4_image_oracle.py", "tools/run_goal38_k3_image_oracle.py",
    "tools/kaggle_parallel_vision.py", "tools/kaggle_account_quota.py", "tools/column_joint_source.py",
    "tools/protected_kinetic_api.py", "tools/upload_private_wang_bundles.py", "tools/verify_private_gpu_submission.py",
    "tools/backup_vision_outputs.py", "tools/vision_artifacts.py", "tools/queue_goal38_descriptive_native.py",
    "tools/run_goal37_temporal.py",
)


def check_package(preparation, digest):
    preparation = preparation.resolve(strict=True)
    require(preparation.is_relative_to(WORK / "kaggle_parallel_vision"), "Oracle preparation escaped managed work")
    ref = bind(preparation)
    require(ref["sha256"] == digest, "Exact immutable K4 oracle preparation required")
    execution = active_goal()
    registration = execution["K4_input_oracle_package"]
    require(registration["preparation"] == ref, "K4 oracle is outside the active Goal38 registry")
    prep = read(preparation)
    package_review = registration["independent_package_validation"]
    review_path = checked(package_review)
    review = read(review_path)
    inputs = read(checked(prep["input_preparation"]))
    offline = read(checked(prep["offline_worker_verification"]))
    require(prep["schema"] == PREPARATION and prep["status"] == "prepared_not_submitted"
            and prep["task"] == "4class" and prep["native_paths_planned"] == 80
            and prep["native_candidate_batches"] == prep["technical_packed_batches"] == 8
            and prep["expected_version"] == 1 and prep["raw_human_data_included"] is False
            and prep["derived_coarse_behavior_included"] is True and prep["archive_manifest_audited"] is True
            and review_path == preparation.with_name("package_validation_01.json") == Path(prep["package_validation_path"])
            and review["schema"] == REVIEW and review["status"] == "verified_offline_not_submitted"
            and review["preparation"] == ref and review["archive"] == prep["source_bundle"]
            and review["notebook"] == prep["notebook"] and review["source_manifest_sha256"] == prep["source_manifest_sha256"]
            and review["source_hashes_verified"] is True and review["portable_imports"] is True
            and review["isolated_zip_import"] is True and review["cpu_fixture_cases"] == 3
            and review["raw_human_data_included"] is False and review["derived_coarse_behavior_included"] is True
            and review["actual_cuda_checked"] is False and review["remote_actions"] == 0
            and review["prior_offline_verification"] == prep["offline_worker_verification"] == registration["offline_runtime_verification"]
            and prep["input_preparation"] == registration["offline_preparation"]
            and inputs["schema"] == "goal38_K4_image_oracle_offline_preparation_v1" and inputs["planned_candidate_paths"] == 80
            and inputs["packed_groups"] == 8 and inputs["scope"]["eligible_as_final_model"] is False
            and inputs["held_generalization_established"] is False and inputs["new_native_paths"] == 0
            and offline["preparation"] == prep["input_preparation"] and offline["paired_batches"] == 8
            and offline["exact_schedule_paths"] == 80 and offline["actual_CUDA_packed_parity"] is False,
            "K4 oracle package or independent offline review differs")
    checked(prep["pinned_parent"])
    jobs_path = checked(prep["jobs_manifest"])
    manifest = read(jobs_path)
    job, = manifest["jobs"]
    state = Path(prep["state"]["path"]).resolve()
    require(state == preparation.parent / "deployment.json" and prep["state"] == prep["initial_state"]
            and manifest["schema"] == "parallel_vision_jobs_v1" and manifest["run_id"] == job["run_id"]
            and job["tasks"] == ["4class"] and job["n_choices"] == 4
            and job["account"] == job["profile"] == "yasharrs" and job["kernel_slug"] == prep["expected_kernel_ref"]
            and job["bundle_input"]["ref"] == prep["source_ref"] and job["expected_version_number"] == 1
            and job["new_native_image_paths"] == job["native_technical_packed_paths"] == 80
            and job["native_full_anchor_replays"] == 3 and job["required_GPU_workers"] == 2
            and job["same_cohort_target_informed"] is True and job["contains_coarse_aggregate_behavior"] is True
            and all(job[key] is False for key in ("raw_human_records_included", "human_data_uploaded", "human_fitting",
                                                  "snn_training", "connector_weights_changed", "candidate_eligible_as_final_model"))
            and job["no_automatic_retry"] is True and job["no_automatic_next_stage"] is True
            and prep["source_bundle"] == {"path": job["bundle_path"], "sha256": job["bundle_sha256"]},
            "Exact private K4 diagnostic job required")
    metadata, _, fingerprint = prepare_job(job)
    require(checked(prep["kernel_metadata"][job["job"]]) == Path(job["directory"]) / "kernel-metadata.json"
            and metadata["is_private"] is True and metadata["enable_gpu"] is True
            and metadata["machine_shape"] == "NvidiaTeslaT4" and metadata["docker_image"] == job["required_docker_image"]
            and metadata["docker_image_pinning_type"] == "original" and job["required_nvcc_version"] == "12.8.93"
            and metadata["kernel_sources"] == metadata["competition_sources"] == []
            and metadata["dataset_sources"] == [prep["source_ref"]] and fingerprint == prep["notebook_source_fingerprint"],
            "K4 oracle private pinned GPU metadata differs")
    verify_notebook_job(checked(prep["notebook"]), job)
    validate_private_source(job)
    return dict(preparation=ref, prep=prep, jobs=jobs_path, job=job, state=state, package_review=package_review)


def score_authority(context):
    execution = active_goal()
    registration = execution["K4_input_oracle_package"].get("descriptive_score_registration")
    require(registration is not None, "Prospective K4 oracle score registration is missing")
    record = read(checked(registration))
    require(record["schema"] == "goal38_K4_image_oracle_score_registration_v1" and record["scope"] == SCOPE
            and record["preparation"] == context["preparation"] and record["package_validation"] == context["package_review"]
            and record["full_score_registration"] == execution["native_score_registration"]
            and record["original_stimuli"] == 80 and record["original_observations"] == 1600
            and record["new_observer_fits"] == 0 and record["candidate_outcomes_read"] is False
            and record["candidate_eligible_as_final_model"] is False, "Exact preregistered K4 oracle scoring scope differs")
    checked(record["source"])
    checked(record["frozen_observer"])
    checked(record["archived_endpoint"])
    checked(record["full_score_registration"])
    return registration


def verified_submission(path, preparation, job, saved):
    official = read(path)
    proof, = official["jobs"]
    ref = job["kernel_slug"]
    fingerprint = preparation["notebook_source_fingerprint"]
    require(official["schema"] == "official_private_GPU_exact_submission_review_v1" and official["status"] == "verified"
            and official["jobs_manifest_sha256"] == preparation["jobs_manifest"]["sha256"]
            and proof["ref"] == saved["ref"] == ref and proof["version"] == saved["version_number"] == 1
            and proof["is_private"] is True and proof["enable_gpu"] is True and proof["requested_machine"] == "NvidiaTeslaT4"
            and proof["source_fingerprint"] == saved["source_fingerprint"] == fingerprint
            and proof["requested_docker_image"] == job["required_docker_image"]
            and proof["docker_image_pinning_type"] == "original" and proof["required_nvcc_version"] == job["required_nvcc_version"],
            "Exact private source-pinned v1 submission proof differs")
    return bind(path)


def prior_authority():
    oracle = active_goal()["K3_input_oracle_package"]
    preparation = checked(oracle["preparation"])
    work = preparation.parent
    controller_path = work / "image_oracle_controller.json"
    record = read(controller_path)
    require(record["schema"] == K3_CONTROLLER and record["preparation"] == oracle["preparation"]
            and record["status"] in PRESERVED and all(a["status"] == "terminal" for a in record["attempts"])
            and not process_matches(record.get("pid"), K3_MODULE, "--preparation", preparation),
            "Exact K3 oracle must finish preservation and its controller exit")
    require(checked(oracle["controller"]) == ROOT / "tools/run_goal38_k3_image_oracle.py"
            and record["execution_sources"]["tools/run_goal38_k3_image_oracle.py"] == oracle["controller"]["sha256"],
            "The preserved K3 controller source differs from its authority")
    prep = read(preparation)
    jobs = read(checked(prep["jobs_manifest"]))
    job, = jobs["jobs"]
    terminal = checked(record["terminal"])
    official = checked(record["official_server_audit"])
    saved_state = read(terminal)
    saved = saved_state["jobs"][job["job"]]
    require(terminal == work / "terminal_deployment_01.json" and official == work / "server_submission_validation_01.json"
            and prep["task"] == "3class" and saved_state["run_id"] == jobs["run_id"] == job["run_id"]
            and record["ref"] == job["kernel_slug"] and record["version"] == 1
            and job["account"] == job["profile"] == "yasharrs" and record["submission_intent"] is True
            and saved["status"] in (TERMINAL | {"FAILED"}) and saved["status"] == record["exact_status"]
            and (saved["status"] == "COMPLETE") == (record["status"] == "native_artifacts_preserved")
            and complete_inventory(work, job, saved), "Exact K3 oracle terminal inventory or authority differs")
    require(verified_submission(official, prep, job, saved) == record["official_server_audit"],
            "K3 oracle official submission proof differs")
    inventory = work / "artifact_inventory" / f"{job['job']}.json"
    document = read(inventory)
    require(document["input_weights"]["backup_complete"] is True
            and all(row["backup_status"] in ("downloaded", "verified") for row in document["files"]),
            "Exact K3 oracle outputs and frozen weights must be preserved")
    return dict(preparation=oracle["preparation"], controller=bind(controller_path),
                terminal=record["terminal"], official_server_audit=record["official_server_audit"], inventory=bind(inventory))


def local_readiness(context):
    job, state = context["job"], context["state"]
    work = state.parent
    saved = read(state)["jobs"][job["job"]]
    control = work / "image_oracle_controller.json"
    record = read(control) if control.is_file() else None
    blockers = []
    authority = {}
    for name, check in (("prior_authority", prior_authority), ("score_registration", lambda: score_authority(context))):
        try:
            authority[name] = check()
        except (KeyError, ValueError, OSError, RuntimeError, psutil.Error) as exc:
            blockers.append(safe_message(str(exc)))
    free = shutil.disk_usage(work).free
    need = context["prep"]["remaining_forecast_bytes_including_512MiB_save_reserve"]
    if free < need and not (record and record.get("submission_intent")):
        blockers.append("Free space is below the standalone K4 forecast after the K3 backup")
    intent = work / "submission_intents" / (job["job"] + ".json")
    if record is not None:
        if record.get("schema") != SCHEMA or record.get("preparation") != context["preparation"]:
            blockers.append("Existing controller belongs to another package")
        elif (process_matches(record.get("pid"), MODULE, "--preparation", Path(context["preparation"]["path"]))
              or any(attempt["status"] != "terminal" for attempt in record["attempts"])):
            blockers.append("Observe or reconcile the existing exact K4 controller")
        elif record["status"] in PRESERVED:
            blockers.append("Exact K4 oracle already has a preserved terminal")
    elif saved["version_number"] is not None or intent.exists() or bind(state) != context["prep"]["initial_state"]:
        blockers.append("Oracle version, save intent or changed state exists outside this controller")
    mode = "reconcile_exact_version" if record and record.get("submission_intent") else "first_submission"
    return dict(package_verified=True, execution_ready=not blockers, mode=mode, blockers=blockers,
                target_ref=job["kernel_slug"], version_number=saved["version_number"], scope=SCOPE,
                candidate_images=80, native_repeats=1, original_observations=1600, new_observer_fits=0,
                candidate_eligible_as_final_model=False, measured_free_bytes=free, required_before_first_submit_bytes=need,
                current_headroom_bytes=free-need, prior_authority=authority.get("prior_authority"),
                score_registration=authority.get("score_registration"),
                remote_quota_checked=False, new_remote_actions=0)


def run(preparation,digest):
    context = check_package(preparation,digest)
    jobs,state,job = (context[key] for key in ("jobs","state","job"))
    prep = context["prep"]
    work = state.parent
    control = work / "image_oracle_controller.json"
    hashes = {name:sha(ROOT / name) for name in SOURCES}
    with state_lock(work.parent / "goal38_primary_GPU_dispatch"), state_lock(control):
        report = local_readiness(context)
        require(report["execution_ready"], "Oracle cannot proceed: " + "; ".join(report["blockers"]))
        authority = report["prior_authority"]
        score = report["score_registration"]
        if control.exists():
            record = read(control)
            require(record["preparation"] == context["preparation"] and record["execution_sources"] == hashes
                    and record["package_review"] == context["package_review"]
                    and record["score_registration"] == score
                    and record["prior_authority"] == authority
                    and all(a["status"] == "terminal" for a in record["attempts"]),
                    "Resume only the same exact oracle controller after reconciling its child")
        else:
            require(bind(state) == prep["initial_state"], "Initial oracle deployment changed")
            record = dict(schema=SCHEMA,preparation=context["preparation"],package_review=context["package_review"],
                          score_registration=score,execution_sources=hashes,
                          prior_authority=authority,attempts=[],submission_intent=False,started_at=utc(),goal_complete=False)

        def stamp(status,**fields):
            record.update(status=status,updated_at=utc(),pid=os.getpid(),**fields)
            write_json(control,record)
            print(json.dumps(dict(status=status,**fields)),flush=True)

        def call(label,module,*args,allow_error=False):
            require(all(sha(ROOT/name) == digest for name,digest in hashes.items()),"Bound operational source changed")
            log = work / f"execution-{len(record['attempts'])+1:04d}-{label}.log"
            attempt = dict(action=label,status="started",log=str(log),started_at=utc())
            record["attempts"].append(attempt)
            write_json(control,record)
            started = time.monotonic()
            with log.open("x",encoding="utf-8") as stream:
                child = subprocess.Popen([sys.executable,"-B","-X","utf8","-m","tools."+module,*map(str,args)],
                    cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
                attempt["pid"] = child.pid
                write_json(control,record)
                try:
                    code = child.wait(timeout=1800)
                except subprocess.TimeoutExpired:
                    attempt.update(status="child_requires_reconciliation",wall_seconds=time.monotonic()-started)
                    write_json(control,record)
                    raise RuntimeError("Observe the exact active child before any new action") from None
            attempt.update(status="terminal",exit_code=code,wall_seconds=time.monotonic()-started)
            write_json(control,record)
            if code and not allow_error:
                raise RuntimeError("Preserved " + label + " failure requires reconciliation")
            return code

        args = ("--jobs",jobs,"--state",state)
        key = job["job"]
        try:
            stamp("checking_exact_state")
            deployment = read(state)
            if not record["submission_intent"]:
                require(deployment["jobs"][key]["version_number"] is None,"An exact submitted oracle version already exists")
                need = prep["remaining_forecast_bytes_including_512MiB_save_reserve"]
                free = shutil.disk_usage(work).free
                require(free >= need,"Storage is below the fresh registered forecast")
                allowance = quota(job["account"],job["profile"])
                write_json(work/"account_quota_before_submission.json",allowance)
                require(allowance.get("status") == "available" and allowance.get("remaining_hours") is not None
                        and allowance["remaining_hours"] > 0., "Verified positive remaining Kaggle quota is required")
                with account_client(job) as client:
                    require(get_existing(client,job) is None,"Existing exact ref requires reconciliation, not a new submission")
                stamp("private_source_upload")
                call("private-source","upload_private_wang_bundles","--jobs",jobs,"--state-root",work/"source_uploads")
                call("account-preflight","kaggle_parallel_vision",*args,"--action","preflight")
                require(prior_authority() == authority and score_authority(context) == score,
                        "Exact predecessor or prospective score changed before submit")
                require(shutil.disk_usage(work).free >= need,"Storage dropped below forecast before submission")
                stamp("submitting_once",submission_intent=True)
                call("submit-once","kaggle_parallel_vision",*args,"--action","submit")
            elif deployment["jobs"][key]["version_number"] is None:
                with account_client(job) as client:
                    existing = get_existing(client,job)
                    require(existing is not None,"Prior save intent remains unresolved; no automatic duplicate")
                    adopted = adopt_existing(client,job,existing,prepare_job(job)[2])
                    require(adopted is not None and adopted["version_number"] == 1,"Cannot reconcile the same exact v1")
                deployment["jobs"][key].update(adopted)
                write_json(state,deployment)
            saved = read(state)["jobs"][key]
            require(saved["version_number"] == 1 and saved["ref"] == job["kernel_slug"],"Exact registered v1 required")
            server = work/"server_submission_validation_01.json"
            if not server.exists():
                call("official-audit","verify_private_gpu_submission",*args,"--output",server)
            official = verified_submission(server, prep, job, saved)
            stamp("official_submission_verified", official_server_audit=official)
            deadline = time.monotonic() + OBSERVATION_SECONDS
            polls, last = 0,None
            while time.monotonic() < deadline:
                code = call("exact-status","kaggle_parallel_vision",*args,"--action","status",allow_error=True)
                saved = read(state)["jobs"][key]
                status = saved["status"]
                if not code and status != last:
                    stamp("monitoring_exact_version",ref=job["kernel_slug"],version=1,exact_status=status)
                    last = status
                if not code and status in (TERMINAL | {"FAILED"}):
                    break
                polls += 1
                if not code and polls % 3 == 0:
                    call("published-output-backup","backup_vision_outputs",*args,
                         "--input-weights-root",WEIGHTS,allow_error=True)
                time.sleep(30)
            else:
                call("watchdog-output-backup", "backup_vision_outputs", *args,
                     "--input-weights-root", WEIGHTS, allow_error=True)
                stamp("observation_watchdog_preserved_remote_work")
                return 2
            call("terminal-output-backup","backup_vision_outputs",*args,"--input-weights-root",WEIGHTS)
            require(complete_inventory(work,job,saved),"Resume only the incomplete exact-version backup")
            terminal = work/"terminal_deployment_01.json"
            if terminal.exists():
                previous_terminal = read(terminal)
                previous_job = previous_terminal["jobs"][key]
                require(previous_terminal["run_id"] == job["run_id"]
                        and all(previous_job[name] == saved[name] for name in (
                            "ref","version_number","status","source_fingerprint")),
                        "Preserve the original terminal state; reconcile differences")
            else:
                write_json(terminal,read(state))
            phase = "native_artifacts_preserved" if status == "COMPLETE" else "technical_failure_preserved"
            stamp(phase,terminal=bind(terminal),official_server_audit=official,score_registration=score)
            return 0 if status == "COMPLETE" else 2
        except Exception as exc:
            stamp("needs_reconciliation",error=safe_message(str(exc)))
            return 2


def wait_for_preservation(preparation, digest):
    context = check_package(preparation, digest)
    predecessor = checked(active_goal()["K3_input_oracle_package"]["preparation"])
    journal = predecessor.parent/"image_oracle_controller.json"
    initial = read(journal)
    require(initial["schema"] == K3_CONTROLLER and initial["preparation"] == bind(predecessor),
            "Use the registered exact K3 oracle controller")
    previous = None
    pending = "Exact K3 oracle must finish preservation and its controller exit"
    disk = "Free space is below the standalone K4 forecast after the K3 backup"
    with state_lock(context["state"].parent/"image_oracle_wait_for_preservation"):
        cutoff = time.monotonic()+75*60
        while time.monotonic() < cutoff:
            report = local_readiness(context)
            require(report["mode"] == "first_submission", "Schedule only the first exact K4 oracle submission")
            if report["execution_ready"]:
                return run(preparation,digest)
            blockers = report["blockers"]
            require(pending in blockers and all(reason in (pending,disk) for reason in blockers),
                    "K4 oracle readiness requires reconciliation: " + "; ".join(blockers))
            current = read(journal)
            require(current["preparation"] == initial["preparation"] and current["pid"] == initial["pid"],
                    "Observe the original exact K3 oracle controller")
            if not process_matches(current["pid"],K3_MODULE,"--preparation",predecessor):
                final = local_readiness(context)
                require(final["mode"] == "first_submission" and final["execution_ready"],
                        "K3 controller exited; K4 readiness requires reconciliation: " + "; ".join(final["blockers"]))
                return run(preparation,digest)
            if blockers != previous:
                print(json.dumps(dict(status="waiting_for_preserved_K3_oracle",blockers=blockers,new_remote_actions=0)),flush=True)
                previous = blockers
            time.sleep(15)
    raise TimeoutError("K3 oracle preservation wait ended before any K4 submission")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify local package and readiness without remote actions")
    mode.add_argument("--wait-for-preservation", action="store_true", help="Submit once after exact K3 oracle preservation")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(local_readiness(check_package(args.preparation, args.sha256))))
        return
    if args.wait_for_preservation:
        raise SystemExit(wait_for_preservation(args.preparation,args.sha256))
    raise SystemExit(run(args.preparation, args.sha256))


if __name__ == "__main__":
    main()
