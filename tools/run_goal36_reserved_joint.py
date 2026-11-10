"""Gate and finish one reserved Goal 36 joint TRAIN screen. Default is offline."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.column_joint_source import verify_notebook_job
from tools.continue_goal36_after_smoke import NUMERICAL, TERMINAL, WORK, checked, compiler_bytes, read, sha
from tools.kaggle_parallel_vision import account_client, get_existing, prepare_job, safe_message, state_lock, write_json
from tools.upload_column_joint_sources import EXPECTED

AX = WORK / "goal33_ax_runtime/Scripts/python.exe"
TASKS = {"3class", "4class"}
COMPILER_FILES = ("decision/cuda_toolchain.py", "decision/protected_kinetic_validation.py")
WAIT_INTERVAL = 60
WAIT_WINDOW = 6 * 3600


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def binding(path):
    return dict(path=str(path.resolve()), sha256=sha(path))


def rows_by(rows, key):
    indexed = {row[key]: row for row in rows}
    require(len(rows) == len(indexed), "Duplicate registered " + key)
    return indexed


def complete_inventory(work, job, saved):
    path = work / "artifact_inventory" / (job["job"] + ".json")
    if not path.is_file():
        return False
    inv = read(path)
    return (inv.get("backup_complete") is True and inv.get("listing_stale") is not True
            and inv.get("ref") == saved["ref"] == job["kernel_slug"]
            and inv.get("version_number") == saved["version_number"] == 1
            and inv.get("session_status") == saved["status"])


def smoke_proof(original):
    spec = original["smoke"]
    job, = read(checked(spec["jobs"]))["jobs"]
    checked(spec["server_submission"])
    controller = Path(spec["finite_controller"])
    work = controller.parent
    path = work / "independent_smoke_review_01.json"
    if not path.is_file():
        return None
    proof, record = read(path), read(controller)
    terminal = work / "terminal_deployment_01.json"
    require(proof["schema"] == "independent_Wang_CXX17_smoke_review_v1"
            and proof["status"] == "technical_smoke_verified" and proof["rollout_eligible"] is True
            and proof["jobs"] == spec["jobs"] and proof["server"] == spec["server_submission"]
            and proof["ref"] == spec["ref"] == job["kernel_slug"]
            and proof["version"] == spec["version"] == 1
            and proof["deployment"] == binding(terminal)
            and proof["kaggle_status"] == record["exact_status"] == "COMPLETE"
            and record["status"] == "terminal_preserved" and record["backup_complete"] is True
            and record["terminal_sha256"] == sha(terminal)
            and proof["new_candidate_measurements"] == proof["Ax_observations"] == 0,
            "Independent, preserved exact-version smoke did not pass")
    require(checked(proof["artifact_inventory"]) == work / "artifact_inventory" / (job["job"] + ".json")
            and complete_inventory(work, job, read(terminal)["jobs"][job["job"]]),
            "Exact smoke artifact archive differs")
    return binding(path)


def matched_proof(original, original_sha256):
    matched = original["matched"]
    work = Path(read(checked(matched["preparation"]))["state"]).parent
    controller = work / "goal36_continuation.json"
    if not controller.is_file():
        return None
    record = read(controller)
    if record["status"] != "matched_TRAIN_pilot_review_ready":
        return None
    score_path = work / "ownTRAIN_choices_01.json"
    observer_path = work / "ownTRAIN_observers_01/result.json"
    bank_path = work / "verified_01/comparison.json"
    terminal = work / "terminal_deployment_01.json"
    score, observer, bank, saved = map(read, (score_path, observer_path, bank_path, terminal))
    manifest = read(checked(matched["manifest"]))
    jobs = manifest["jobs"]
    scorer = original["cached_choice_screen"]["registration"]
    require(record["registration_sha256"] == original_sha256
            and Path(record["choice_screen"]).resolve() == score_path
            and Path(record["observer_review"]).resolve() == observer_path
            and len(jobs) == 2 and saved["run_id"] == manifest["run_id"]
            and set(saved["jobs"]) == {j["job"] for j in jobs}
            and all(j["operation"] == "actual_native_matched_control" for j in jobs)
            and all(saved["jobs"][j["job"]]["status"] == "COMPLETE"
                    and complete_inventory(work, j, saved["jobs"][j["job"]]) for j in jobs)
            and bank["schema"] == "verified_precontrast_column_joint_ownTRAIN_R1_v1"
            and bank["status"] == "verified" and bank["native_data_paths"] == 700
            and len(bank["candidates"]) == 4 and bank["jobs_manifest"] == matched["manifest"]
            and bank["terminal_state"] == binding(terminal)
            and bank["official_submission"] == binding(work / "server_submission_validation_01.json")
            and bank["design"] == manifest["native_measurement_design"]
            and checked(bank["collector"]) == ROOT / "tools/collect_column_joint_native.py"
            and score["schema"] == "goal36_native_choice_screen_result_v1"
            and score["status"] == "verified_TRAIN_choice_screen" and score["registration"] == scorer
            and score["native_bank"] == observer["native_bank"] == binding(bank_path)
            and observer["schema"] == "goal36_matched_TRAIN_observers_v1"
            and observer["status"] == "terminal_TRAIN_calibration_review"
            and observer["choice_screen"] == binding(score_path)
            and set(score["tasks"]) == set(observer["tasks"]) == TASKS
            and all(x["held_human_outcomes_read"] is False for x in (bank, score, observer)),
            "Both exact matched pilots need a complete independent ownTRAIN review")
    for task, observation in observer["tasks"].items():
        eligible = {p["evaluation_key"] for p in score["tasks"][task]["candidates"]
                    if p["eligible_for_matched_observer_fit"] and not p["reused_cache"]}
        status = observation["status"]
        attempts = rows_by(observation.get("candidates", []), "evaluation_key")
        require((not eligible and status == "no_new_choice_qualified_candidate")
                or (eligible and status == "invalid_reference_fit" and observation.get("reason") and not attempts)
                or (eligible and status == "TRAIN_calibrations_reviewed" and set(attempts) == eligible
                    and all(row["status"] == "valid" or (row["status"] == "invalid_objective"
                            and row.get("reason") and row.get("J_reg") is None)
                            for row in attempts.values())),
                "Matched observer review has incomplete eligible calibrations: " + task)
    return {p.stem: binding(p) for p in (bank_path, score_path, observer_path)}


def gate(registration):
    reg = read(registration)
    require(reg["schema"] == "goal36_offline_joint_execution_v1", "Exact joint execution registration required")
    original = read(checked(reg["original_execution"]))
    manifest_path = checked(reg["jobs_manifest"])
    manifest = read(manifest_path)
    state = Path(reg["state"]).resolve()
    work = state.parent
    prep = read(checked(reg["preparation"]))
    proof = read(checked(reg["independent_preflight"]))
    costs = read(checked(reg["prior_costs"]))
    design = read(checked(manifest["native_measurement_design"]))
    rows = rows_by(proof["checked_jobs"], "job")
    jobs = rows_by(manifest["jobs"], "job")
    saved = read(state)
    require(proof["status"] == "prepared_for_later_gate_review" and proof["executable_spec_failures"] == [],
            "Independent preparation audit blocked this notebook bundle")
    checked(proof["source"])
    smoke_job, = read(checked(original["smoke"]["jobs"]))["jobs"]
    smoke_compiler = dict(zip(COMPILER_FILES, compiler_bytes(smoke_job), strict=True))
    attempts = rows_by(costs["additional_deduplicated_terminal_attempts"], "ref")
    require(original["schema"] == "goal36_execution_20261110_v1"
            and manifest["schema"] == "parallel_vision_jobs_v1"
            and manifest["run_id"] == reg["run_id"] == work.name == saved["run_id"] == proof["run_id"]
            and state == Path(prep["state"]).resolve() == checked(proof["deployment"])
            and work.parent == WORK / "kaggle_parallel_vision"
            and prep["status"] == "prepared_not_submitted"
            and prep["jobs_manifest"] == reg["jobs_manifest"] == proof["new_jobs"]
            and prep["proof"] == proof["input_preflight"] and checked(prep["proof"]).is_file()
            and proof["schema"] == "goal36_offline_joint_preflight_audit_v1"
            and proof["smoke_jobs"] == original["smoke"]["jobs"]
            and proof["smoke_server_audit"] == original["smoke"]["server_submission"]
            and proof["smoke_compiler_hashes"] == smoke_compiler
            and proof["matched_preparation"] == original["matched"]["preparation"]
            and proof["design"] == manifest["native_measurement_design"]
            and proof["human_outcome_files_read"] is proof["held_human_outcomes_read"] is False
            and proof["new_submissions"] == proof["new_uploads"] == proof["scores_created"] == 0
            and len(jobs) == proof["prepared_not_submitted"] == 6
            and set(jobs) == set(saved["jobs"]) == set(rows) == set(design["jobs"])
            and {(j["tasks"][0], j["account"]) for j in jobs.values()} == EXPECTED
            and costs["schema"] == "retained_account_costs_v1" and costs["all_prior_charges_retained"] is True
            and costs["remaining_quota_not_inferred_from_costs"] is True and len(attempts) == 18
            and all(a["version"] == 1 and a["status"] == "ERROR" for a in attempts.values()),
            "Offline proof, exact deployment, or original cost closure differs")
    reservations = {task: rows_by(read(checked(proof["reservations"][task]))["records"], "evaluation_key")
                    for task in TASKS}
    collected = {task: {} for task in TASKS}
    for name, job in jobs.items():
        task, = job["tasks"]
        row, initial = rows[name], saved["jobs"][name]
        metadata, _, fingerprint = prepare_job(job)
        verify_notebook_job(Path(job["directory"]) / metadata["code_file"], job)
        requests = rows_by(job["column_joint_requests"], "evaluation_key")
        require(len(requests) == 2 and not (set(requests) & set(collected[task]))
                and design["jobs"][name]["point_requests"] == job["column_joint_requests"]
                and job["operation"] == "actual_native_Ax_evaluation"
                and job["native_execution"] == "two_gpu_precontrast_column_joint_v1"
                and job["raw_human_records_included"] is job["human_data_uploaded"] is False
                and job["required_GPU_workers"] == 2 and job["expected_version_number"] == 1
                and job["new_native_image_paths"] == row["planned_r1_paths"] == (300 if task == "3class" else 400)
                and initial["status"] == "PREPARED_NOT_SUBMITTED" and initial["version_number"] is None
                and initial["ref"] == row["private_notebook"] == job["kernel_slug"]
                and row["private_source"] == job["bundle_input"]["ref"] and row["owner"] == job["account"]
                and row["profile"] == initial["profile"] == job["profile"]
                and metadata["enable_gpu"] is True and metadata["machine_shape"] == "NvidiaTeslaT4"
                and metadata["dataset_sources"] == [row["private_source"]] and not metadata["kernel_sources"]
                and not metadata["competition_sources"] and fingerprint == row["notebook_fingerprint"]
                and checked(row["bundle"]) == Path(job["bundle_path"]).resolve()
                and row["bundle"]["sha256"] == job["bundle_sha256"] == job["bundle_input"]["sha256"],
                "Unbound joint job, changed capsule or wrong reserved request: " + name)
        collected[task].update(requests)
    require(collected == reservations and sum(map(len, reservations.values())) == proof["exact_reserved_requests"] == 12
            and proof["planned_native_r1_paths"] == 2100
            and all(r["status"] == "pending" and r["method"] == "Ax_Sobol_native_initialization"
                    for trials in reservations.values() for r in trials.values()), "The twelve pending R1 requests differ")
    storage = reg["storage"]
    floor = storage["minimum_free_before_joint_submit_bytes"]
    quota = reg["minimum_gpu_hours_per_account"]
    require(type(floor) is int and floor >= storage["reserve_bytes"] + storage["projected_joint_artifact_bytes"] > 0
            and math.isfinite(quota) and quota > 0, "Registered disk and GPU needs required")
    occupied = [name for name in ("joint_controller.json", "joint_runner_logs", "submission_intents", "private_sources",
                                  "source_upload_controller.json", "server_submission_validation_01.json",
                                  "artifact_inventory", "terminal_deployment_01.json", "exact_monitor_deployment_01.json")
                if (work / name).exists()]
    require(not occupied, "Reconcile prior local joint execution or intent: " + ", ".join(occupied))
    smoke = smoke_proof(original)
    matched = matched_proof(original, reg["original_execution"]["sha256"])
    free = shutil.disk_usage(work).free
    gates = dict(independent_smoke=smoke is not None, matched_TRAIN_review=matched is not None, disk=free >= floor)
    report = dict(status="eligible_for_fresh_account_checks" if all(gates.values()) else "offline_waiting_on_gates",
                  gates=gates, free_bytes=free, minimum_free_bytes=floor, exact_reserved_requests=12,
                  planned_native_r1_paths=2100, smoke=smoke, matched=matched)
    return reg, original, manifest_path, state, jobs, report


def fresh_account(job, minimum_hours):
    with account_client(job) as client:
        require(get_existing(client, job) is None, "Existing or ambiguous notebook: " + job["kernel_slug"])
        gpu = client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
        remaining = ((gpu.total_time_allowed - (gpu.time_used or timedelta())).total_seconds() / 3600
                     if gpu and gpu.total_time_allowed else None)
        require(remaining is not None and remaining >= minimum_hours,
                "Official quota missing or below the registered need: " + job["account"])
        return remaining


def execute(registration):
    _, _, _, state, _, gates = gate(registration)
    require(all(gates["gates"].values()), "Independent smoke, matched TRAIN review and disk must pass")
    work = state.parent
    record = work / "joint_controller.json"
    with state_lock(record):
        reg, original, manifest, state, jobs, gates = gate(registration)
        require(all(gates["gates"].values()), "Independent smoke, matched TRAIN review and disk must pass")
        record_data = dict(schema="finite_goal36_reserved_joint_v1", registration=binding(registration),
                           preceding_gates=gates, prior_costs=reg["prior_costs"], goal_complete=False)
        logs = work / "joint_runner_logs"

        def stamp(status, **extra):
            record_data.update(status=status, updated_at=datetime.now().astimezone().isoformat(), **extra)
            write_json(record, record_data)
            print(json.dumps(dict(status=status, **extra)), flush=True)

        def invoke(label, script, args, python=sys.executable):
            with (logs / (label + ".txt")).open("x", encoding="utf-8") as stream:
                return subprocess.run([str(python), "-B", "-u", str(ROOT / "tools" / script), *map(str, args)],
                                      cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode

        def step(label, *args):
            if invoke(label, *args):
                raise RuntimeError("Review preserved stage log: " + label)

        def accounts():
            with ThreadPoolExecutor(max_workers=6) as pool:
                remaining = list(pool.map(lambda j: fresh_account(j, reg["minimum_gpu_hours_per_account"]), jobs.values()))
            return {j["account"]: hours for j, hours in zip(jobs.values(), remaining, strict=True)}

        args = ["--jobs", manifest, "--state", state]
        upload = work / "source_upload_controller.json"
        logs.mkdir()
        stamp("account_and_absence_checks")
        try:
            stamp("private_source_stage", initial_gpu_hours_remaining=accounts())
            step("private-sources", "upload_column_joint_sources.py", ["--jobs", manifest, "--state", upload])
            step("source-preflight", "kaggle_parallel_vision.py", [*args, "--action", "preflight"])
            current = read(state)
            require(all(entry["preflight"]["ok"] is True and entry["version_number"] is None
                        and entry["preflight"]["datasets"]
                        and all(row["is_private"] is True for row in entry["preflight"]["datasets"].values())
                        for entry in current["jobs"].values()), "All exact private sources must be preflighted")
            remaining = accounts()
            free = shutil.disk_usage(work).free
            checked(reg["jobs_manifest"])
            require(free >= gates["minimum_free_bytes"] and not (work / "submission_intents").exists(),
                    "Fresh storage or submission-intent gate failed")
            stamp("single_submission_attempt", gpu_hours_remaining=remaining, free_before_submit_bytes=free)
            submit_code = invoke("submit-once", "kaggle_parallel_vision.py", [*args, "--action", "submit"])
            deployment = read(state)
            submitted = deployment["jobs"]
            known = {name: entry for name, entry in submitted.items() if entry.get("version_number") == 1
                     and entry.get("ref") == jobs[name]["kernel_slug"]
                     and entry.get("source_fingerprint") == prepare_job(jobs[name])[2]}
            ambiguous = [name for name, entry in submitted.items() if entry.get("version_number") and name not in known]
            monitor_state = state
            if ambiguous:
                monitor_state = work / "exact_monitor_deployment_01.json"
                write_json(monitor_state, dict(deployment, jobs={name: submitted[name] for name in known}))
            monitor_args = ["--jobs", manifest, "--state", monitor_state]
            official = work / "server_submission_validation_01.json"
            audited = (len(known) == len(jobs) and not submit_code
                       and all(entry.get("request_sha256") for entry in known.values())
                       and not invoke("official-submission", "verify_private_gpu_submission.py",
                                      [*args, "--output", official]))
            stamp("observing_exact_submissions", submitted_refs={name: row["ref"] for name, row in known.items()},
                  all_submissions_verified=audited, ambiguous_entries=ambiguous, submit_exit_code=submit_code)
            deadline = time.monotonic() + max(j["platform_notebook_limit_seconds"] for j in jobs.values()) + 7200
            check = 0
            while known and time.monotonic() < deadline:
                check += 1
                invoke(f"status-{check:03d}", "kaggle_parallel_vision.py", [*monitor_args, "--action", "status"])
                current = read(monitor_state)
                statuses = {name: current["jobs"][name]["status"] for name in known}
                if all(value in TERMINAL for value in statuses.values()):
                    break
                time.sleep(60)
            backup = invoke("terminal-artifact-backup", "backup_vision_outputs.py",
                            [*monitor_args, "--input-weights-root", read(checked(reg["preparation"]))["input_weight_backup_root"]])
            current = read(monitor_state)
            if (not known or not all(current["jobs"][name]["status"] in TERMINAL for name in known)
                    or backup or not all(complete_inventory(work, jobs[name], current["jobs"][name]) for name in known)):
                stamp("needs_artifact_or_submission_reconciliation")
                return 2
            terminal = work / "terminal_deployment_01.json"
            require(not terminal.exists(), "Preserve prior terminal snapshot")
            write_json(terminal, current)
            stamp("terminal_exact_outputs_preserved", terminal=binding(terminal),
                  terminal_attempts=[{field: current["jobs"][name].get(field) for field in
                                      ("ref", "version_number", "submitted_at", "checked_at", "status")}
                                     for name in known],
                  terminal_inventories={name: binding(work / "artifact_inventory" / (name + ".json")) for name in known})
            if not audited or any(current["jobs"][name]["status"] != "COMPLETE" for name in jobs):
                stamp("terminal_failure_or_unreconciled_submission_preserved")
                return 2
            verified, scores = work / "verified_01", work / "ownTRAIN_choices_01.json"
            observers, ax = work / "ownTRAIN_observers_01", work / "ax_ingestion_01"
            step("independent-collection", "collect_column_joint_native.py",
                 ["--jobs", manifest, "--state", terminal, "--server", official, "--output", verified], NUMERICAL)
            step("ownTRAIN-choices", "score_column_joint_owntrain.py",
                 ["--registration", checked(original["cached_choice_screen"]["registration"]), "--bank",
                  verified / "comparison.json", "--output", scores], NUMERICAL)
            step("ownTRAIN-observers", "calibrate_column_joint_owntrain.py", ["--screen", scores, "--output", observers], NUMERICAL)
            step("reserved-Ax-observations", "ingest_goal36_joint_ax.py",
                 ["--screen", scores, "--observer", observers / "result.json", "--output", ax], AX)
            stamp("joint_TRAIN_screen_review_ready", choice_screen=binding(scores),
                  observer_review=binding(observers / "result.json"), fresh_ax_directory=str(ax))
            return 0
        except Exception as exc:
            stamp("needs_cause_review", error=safe_message(str(exc)))
            return 2


def dependency_progress(original, original_sha256):
    smoke_spec = original["smoke"]
    smoke_path = Path(smoke_spec["finite_controller"])
    matched_prep = read(checked(original["matched"]["preparation"]))
    matched_path = Path(matched_prep["state"]).parent / "goal36_continuation.json"
    smoke, matched = read(smoke_path), read(matched_path)
    require(smoke["schema"] == "column_joint_cuda_smoke_controller_v1"
            and smoke["ref"] == smoke_spec["ref"] and smoke["version"] == smoke_spec["version"] == 1
            and smoke["jobs_manifest_sha256"] == smoke_spec["jobs"]["sha256"]
            and smoke["server_audit_sha256"] == smoke_spec["server_submission"]["sha256"]
            and matched["schema"] == "finite_goal36_smoke_to_matched_v1"
            and matched["registration_sha256"] == original_sha256,
            "Unknown smoke or matched controller receipt")
    active_or_complete = {"SUBMITTED", "QUEUED", "RUNNING", "COMPLETE"}
    native, smoke_status, matched_status = smoke.get("exact_status"), smoke["status"], matched["status"]
    require(smoke_status in {"monitoring", "terminal_preserved"} and native in active_or_complete,
            f"Exact smoke controller stopped or has unknown state: {smoke_status}/{native}")
    if smoke_status == "terminal_preserved":
        require(native == "COMPLETE" and smoke.get("backup_complete") is True,
                "Exact terminal smoke was not successfully preserved")
    require(matched_status in {"waiting_for_unique_smoke_controller", "smoke_verified",
                              "monitoring_two_exact_matched_jobs", "matched_TRAIN_pilot_review_ready"},
            "Exact matched controller stopped or has unknown state: " + matched_status)
    statuses = matched.get("exact_statuses")
    require(statuses is None or (len(statuses) == 2 and all(status in active_or_complete for status in statuses)),
            "Exact matched native job stopped or has unknown state: " + str(statuses))
    independent_smoke = smoke_status == "terminal_preserved" and smoke_proof(original) is not None
    matched_ready = matched_status == "matched_TRAIN_pilot_review_ready"
    require(not matched_ready or independent_smoke, "Matched receipt has no independent terminal smoke review")
    return dict(smoke_exact_status=native, smoke_controller_status=smoke_status,
                matched_controller_status=matched_status, matched_exact_statuses=statuses,
                dependency_receipts_ready=independent_smoke and matched_ready)


def wait_and_execute(registration):
    spec = binding(registration)
    reg = read(checked(spec))
    work = Path(reg["state"]).resolve().parent
    require(reg["schema"] == "goal36_offline_joint_execution_v1" and work.parent == WORK / "kaggle_parallel_vision"
            and work.name == reg["run_id"] and work.is_dir(), "Exact existing joint work directory required")
    receipt = work / "joint_dispatch_wait_01.json"
    with state_lock(receipt):
        if receipt.exists():
            raise FileExistsError("Reconcile the prior joint dispatch waiter before any action")
        clock = datetime.now().astimezone()
        record = dict(schema="finite_goal36_joint_dispatch_wait_v1", registration=spec, pid=os.getpid(),
                      started_at=clock.isoformat(), wait_deadline=(clock + timedelta(seconds=WAIT_WINDOW)).isoformat(),
                      poll_seconds=WAIT_INTERVAL, dispatch_attempted=False, goal_complete=False)

        def stamp(status, *, announce=True, **fields):
            record.update(status=status, updated_at=datetime.now().astimezone().isoformat(), **fields)
            write_json(receipt, record)
            if announce:
                print(json.dumps(dict(status=status, **fields)), flush=True)

        deadline = time.monotonic() + WAIT_WINDOW
        stamp("waiting_for_exact_dependency_reviews")
        try:
            _, original, _, _, _, _ = gate(checked(spec))
            previous = None
            while time.monotonic() < deadline:
                progress = dependency_progress(original, reg["original_execution"]["sha256"])
                if progress["dependency_receipts_ready"]:
                    report = gate(checked(spec))[-1]
                    require(all(report["gates"].values()), "Fresh independent reviews or storage gate failed")
                    stamp("executing_once", dispatch_attempted=True, dependencies=progress, gate_report=report)
                    code = execute(checked(spec))
                    stamp("execution_returned", execution_exit_code=code)
                    return code
                stamp("waiting_for_exact_dependency_reviews", announce=previous != progress, dependencies=progress)
                previous = progress
                time.sleep(max(0, min(WAIT_INTERVAL, deadline - time.monotonic())))
            stamp("wait_window_elapsed")
        except Exception as exc:
            stamp("execution_needs_reconciliation" if record["dispatch_attempted"] else "dependency_or_gate_blocked",
                  error=safe_message(str(exc)))
        return 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Launch once only after the offline and live gates pass")
    mode.add_argument("--wait-and-execute", action="store_true", help="Wait locally up to six hours before a single gated launch")
    args = parser.parse_args()
    if args.wait_and_execute:
        raise SystemExit(wait_and_execute(args.registration.resolve()))
    if args.execute:
        raise SystemExit(execute(args.registration.resolve()))
    report = gate(args.registration.resolve())[-1]
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if all(report["gates"].values()) else 2)
