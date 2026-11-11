"""Operate the exact Goal38 K3 image-oracle package after the primary GPU queue."""

from argparse import ArgumentParser
from datetime import datetime, timezone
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
from tools.upload_private_wang_bundles import validate as validate_private_source


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
EXECUTION = ROOT / "research/GOAL38_EXECUTION_20261111.json"
POINTER = ROOT / "research/CURRENT_HUMAN_FIT_GOAL.json"
SCHEMA = "goal38_K3_image_oracle_controller_v1"
PREPARATION = "goal38_K3_image_oracle_notebook_preparation_v1"
REVIEW = "goal38_K3_image_oracle_offline_package_verification_v1"
PREDECESSOR_CONTROLLER = "tools.run_goal38_descriptive_native"
PRESERVED = {"native_artifacts_preserved", "technical_failure_preserved"}
SOURCES = (
    "tools/run_goal38_k3_image_oracle.py", "tools/kaggle_parallel_vision.py", "tools/kaggle_account_quota.py",
    "tools/upload_private_wang_bundles.py", "tools/verify_private_gpu_submission.py",
    "tools/backup_vision_outputs.py", "tools/vision_artifacts.py",
    "tools/queue_goal38_descriptive_native.py", "tools/run_goal37_temporal.py",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def checked(ref):
    path = Path(ref["path"]).resolve(strict=True)
    require(bind(path) == ref, "Immutable dependency changed: " + path.name)
    return path


def active_goal():
    execution, pointer = read(EXECUTION), read(POINTER)
    require(execution["schema"] == "goal38_full_corpus_prototype_execution_v1"
            and execution["status"] == "active_unachieved" and pointer["revision"] == 38
            and execution["goal"] == pointer["goal"], "Active Goal38 authority is required")
    checked(pointer["goal"])
    return execution


def check_package(preparation, digest):
    preparation = preparation.resolve(strict=True)
    require(preparation.is_relative_to(WORK / "kaggle_parallel_vision"), "Oracle preparation escaped managed work")
    ref = bind(preparation)
    require(ref["sha256"] == digest, "Use the exact immutable oracle preparation")
    goal = active_goal()
    lock = goal["K3_input_oracle_package"]
    require(lock["preparation"] == ref, "Oracle package is not the active Goal38 registration")
    prep = read(preparation)
    review_path = checked(lock["independent_package_validation"])
    review = read(review_path)
    score_path = checked(lock["descriptive_score_registration"])
    score = read(score_path)
    require(prep["schema"] == PREPARATION and prep["status"] == "prepared_not_submitted"
            and prep["task"] == "3class" and prep["goal"] == goal["goal"]
            and prep["native_paths_planned"] == 60 and prep["native_candidate_batches"] == prep["technical_packed_batches"] == 6
            and prep["expected_version"] == 1 and prep["no_raw_human_data_or_exact_targets_included"] is True
            and review_path == preparation.with_name("package_validation_01.json")
            and review["schema"] == REVIEW and review["status"] == "verified_prepared_not_submitted"
            and review["preparation"] == ref and review["archive"] == prep["source_bundle"]
            and review["manifest_sha256"] == prep["source_manifest_sha256"]
            and review["source_fingerprint"] == prep["notebook_source_fingerprint"]
            and type(review["all_member_bytes_rehashed"]) is int and review["all_member_bytes_rehashed"] > 0
            and review["zip_CRC_verified"] is True
            and review["portable_worker_preflight_replayed"] is True
            and review["no_raw_human_trials_or_exact_targets"] is True and review["actual_CUDA"] is False
            and score["schema"] == "goal38_K3_image_oracle_score_registration_v1"
            and score["scope"] == "same_cohort_target_informed_K3_R0_diagnostic_only"
            and score["preparation"] == ref and score["package_review"] == lock["independent_package_validation"]
            and score["full_score_registration"] == goal["native_score_registration"]
            and score["original_stimuli"] == 60 and score["original_observations"] == 1200
            and score["new_observer_fits"] == 0 and score["candidate_outcomes_read"] is False
            and score["candidate_eligible_as_final_model"] is False,
            "Oracle package, prior validation, or locked score scope changed")
    checked(score["source"])
    checked(score["frozen_observer"])
    checked(prep["preflight"])
    jobs = checked(prep["jobs_manifest"])
    manifest = read(jobs)
    job, = manifest["jobs"]
    state = Path(prep["state"]["path"]).resolve()
    require(state == preparation.parent / "deployment.json" and prep["state"] == prep["initial_state"]
            and manifest["schema"] == "parallel_vision_jobs_v1" and manifest["run_id"] == job["run_id"]
            and job["tasks"] == ["3class"] and job["n_choices"] == 3
            and job["account"] == job["profile"] == "yasharrs" and job["kernel_slug"] == prep["expected_kernel_ref"]
            and job["bundle_input"]["ref"] == prep["source_ref"] and job["expected_version_number"] == 1
            and job["new_native_image_paths"] == 60 and job["no_automatic_retry"] is True
            and job["candidate_eligible_as_final_model"] is False and job["same_cohort_target_informed"] is True
            and job["raw_human_records_included"] is False and job["human_data_uploaded"] is False
            and prep["source_bundle"] == {"path": job["bundle_path"], "sha256": job["bundle_sha256"]},
            "Exact private isolated-account diagnostic job required")
    metadata, _, fingerprint = prepare_job(job)
    require(checked(prep["kernel_metadata"][job["job"]]) == Path(job["directory"]) / "kernel-metadata.json"
            and metadata["is_private"] is True and metadata["enable_gpu"] is True
            and metadata["machine_shape"] == "NvidiaTeslaT4" and metadata["docker_image"] == job["required_docker_image"]
            and metadata["docker_image_pinning_type"] == "original" and job["required_nvcc_version"] == "12.8.93"
            and metadata["kernel_sources"] == metadata["competition_sources"] == []
            and metadata["dataset_sources"] == [prep["source_ref"]] and fingerprint == prep["notebook_source_fingerprint"],
            "Pinned T4 notebook or private source metadata differs")
    verify_notebook_job(checked(prep["notebook"]), job)
    validate_private_source(job)
    return dict(preparation=ref, prep=prep, jobs=jobs, job=job, state=state,
                package_review=lock["independent_package_validation"], score_registration=lock["descriptive_score_registration"])


def preserved_predecessor(task, package_ref, receipt):
    path = checked(package_ref)
    prep = read(path)
    job, = read(checked(prep["jobs_manifest"]))["jobs"]
    work = path.parent
    control_path = work / "descriptive_native_controller.json"
    controller = read(control_path)
    require(prep["task"] == task and controller["schema"] == "goal38_descriptive_native_controller_v1"
            and controller["preparation"] == package_ref and controller["status"] in PRESERVED
            and receipt["status"] == controller["status"] and controller["terminal"] == receipt["terminal"]
            and controller["official_server_audit"] == receipt["server"] and all(a["status"] == "terminal" for a in controller["attempts"])
            and not process_matches(controller.get("pid"), PREDECESSOR_CONTROLLER, "--preparation", path),
            f"{task} exact controller must be terminal, preserved and exited")
    terminal = checked(receipt["terminal"])
    server = checked(receipt["server"])
    saved = read(terminal)["jobs"][job["job"]]
    proof, = read(server)["jobs"]
    require(terminal == work / "terminal_deployment_01.json" and server == work / "server_submission_validation_01.json"
            and saved["ref"] == proof["ref"] == job["kernel_slug"]
            and saved["version_number"] == proof["version"] == 1 and saved["status"] in TERMINAL
            and (saved["status"] == "COMPLETE") == (controller["status"] == "native_artifacts_preserved")
            and complete_inventory(work,job,saved), f"{task} exact predecessor preservation differs")
    inventory = work / "artifact_inventory" / f"{job['job']}.json"
    value = read(inventory)
    require(value["input_weights"]["backup_complete"] is True
            and all(row["backup_status"] in ("downloaded","verified") for row in value["files"]),
            f"{task} prior published outputs or frozen weights are not fully preserved")
    return dict(receipt, controller=bind(control_path), inventory=bind(inventory))


def prior_authority():
    execution = active_goal()
    queue = execution["native_dispatch_queue"]
    registration = checked(queue["registration"])
    plan = read(registration)
    journal_path = Path(queue["journal_path"]).resolve()
    require(journal_path.is_relative_to(WORK) and journal_path == Path(plan["output"]).resolve() / "queue.json"
            and plan["schema"] == "goal38_sequential_native_registration_v1" and plan["goal"] == execution["goal"]
            and plan["packages"] == execution["native_preparations"] and queue["order"] == plan["order"] == ["4class","3class"],
            "Current exact Goal38 queue registration differs")
    journal = read(journal_path)
    require(journal["schema"] == "goal38_sequential_native_execution_v1" and journal["registration"] == queue["registration"]
            and set(journal["terminal"]) == {"3class","4class"}, "The exact K4 and K3 queue terminals are not both preserved")
    prior = {task:preserved_predecessor(task,plan["packages"][task],journal["terminal"][task]) for task in plan["order"]}
    return dict(queue_registration=queue["registration"], queue_terminal_observation=bind(journal_path), predecessors=prior)




def local_readiness(context):
    state = read(context["state"])
    job = context["job"]
    saved = state["jobs"][job["job"]]
    work = context["state"].parent
    intent = work / "submission_intents" / (job["job"] + ".json")
    controller_path = work / "image_oracle_controller.json"
    controller = read(controller_path) if controller_path.is_file() else None
    blockers = []
    try:
        authority = prior_authority()
    except (KeyError, ValueError, OSError, RuntimeError, psutil.Error) as exc:
        authority = None
        blockers.append(safe_message(str(exc)))
    free = shutil.disk_usage(work).free
    need = context["prep"]["remaining_forecast_bytes_including_512MiB_save_reserve"]
    if free < need and not (controller and controller.get("submission_intent")):
        blockers.append("Free space is below the registered remaining forecast")
    if controller is not None:
        if controller.get("preparation") != context["preparation"] or controller.get("schema") != SCHEMA:
            blockers.append("Existing controller belongs to another preparation")
        elif any(row["status"] != "terminal" for row in controller["attempts"]):
            blockers.append("Existing controller has a child or unresolved operation to reconcile")
        elif controller["status"] in PRESERVED:
            blockers.append("Exact oracle execution is already terminal")
    elif (saved["version_number"] is not None or intent.exists()
          or bind(context["state"]) != context["prep"]["initial_state"]):
        blockers.append("Oracle deployment or save intent already exists outside this controller")
    mode = "reconcile_exact_version" if controller and controller.get("submission_intent") else "first_submission"
    return dict(package_verified=True,execution_ready=not blockers,mode=mode,blockers=blockers,
                target_ref=job["kernel_slug"], version_number=saved["version_number"],
                measured_free_bytes=free,required_before_first_submit_bytes=need,
                prior_authority=authority,remote_quota_checked=False,new_remote_actions=0)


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
        if control.exists():
            record = read(control)
            require(record["preparation"] == context["preparation"] and record["execution_sources"] == hashes
                    and record["package_review"] == context["package_review"]
                    and record["score_registration"] == context["score_registration"]
                    and record["prior_authority"]["predecessors"] == authority["predecessors"]
                    and all(a["status"] == "terminal" for a in record["attempts"]),
                    "Resume only the same exact oracle controller after reconciling its child")
        else:
            require(bind(state) == prep["initial_state"], "Initial oracle deployment changed")
            record = dict(schema=SCHEMA,preparation=context["preparation"],package_review=context["package_review"],
                          score_registration=context["score_registration"],execution_sources=hashes,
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
                prior_authority()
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
            deadline = time.monotonic()+24*3600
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
            stamp(phase,terminal=bind(terminal),official_server_audit=bind(server),score_registration=context["score_registration"])
            return 0 if status == "COMPLETE" else 2
        except Exception as exc:
            stamp("needs_reconciliation",error=safe_message(str(exc)))
            return 2


def wait_for_preservation(preparation, digest):
    context = check_package(preparation, digest)
    execution = active_goal()
    queue = execution["native_dispatch_queue"]
    registration = checked(queue["registration"])
    journal_path = Path(queue["journal_path"]).resolve()
    require(journal_path == Path(read(registration)["output"]).resolve()/"queue.json", "Exact native queue required")
    previous = None
    with state_lock(context["state"].parent/"image_oracle_wait_for_preservation"):
        cutoff = time.monotonic()+15*60
        while time.monotonic() < cutoff:
            report = local_readiness(context)
            require(report["mode"] == "first_submission", "Only one new exact oracle submission may follow preservation")
            if report["execution_ready"]:
                return run(preparation, digest)
            blockers = report["blockers"]
            pending = "The exact K4 and K3 queue terminals are not both preserved"
            require(pending in blockers and all(reason in (pending,"Free space is below the registered remaining forecast")
                                                for reason in blockers), "Oracle waits for preservation: " + "; ".join(blockers))
            journal = read(journal_path)
            require(journal["registration"] == queue["registration"] and process_matches(
                journal["pid"],"tools.queue_goal38_descriptive_native","--registration",registration),
                "Observe the exact native queue before scheduling the oracle")
            if blockers != previous:
                print(json.dumps(dict(status="waiting_for_preserved_K3",blockers=blockers,new_remote_actions=0)),flush=True)
                previous = blockers
            time.sleep(15)
    raise TimeoutError("Preservation wait ended before any oracle submission")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preparation",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true",help="Verify local package and readiness without remote actions")
    mode.add_argument("--wait-for-preservation",action="store_true",help="Start once after the exact predecessor backups")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(local_readiness(check_package(args.preparation,args.sha256))))
        return
    if args.wait_for_preservation:
        raise SystemExit(wait_for_preservation(args.preparation,args.sha256))
    raise SystemExit(run(args.preparation,args.sha256))


if __name__ == "__main__":
    main()

