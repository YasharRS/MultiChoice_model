"""Observe future exact jobs -> preserve -> verify -> score -> route; never submit.

Usage: --plan plan.json --prepared prepared.json --base-repo APPROVED
       --output NEW_CONTROLLER --api-python PY313 --numerical-python NUMPYTHON
Plan JSON is a list of 1–2 objects whose deployment, prior_history and
expected_request values are immutable {path, sha256} receipts.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "adaptive_filtered_wang_observer_controller_v1"
PLAN_SCHEMA = "adaptive_filtered_wang_monitor_plan_v1"
TERMINAL_FAILURE = {"ERROR", "FAILED", "CANCELLED", "CANCELED", "CANCEL_ACKNOWLEDGED"}
DONE = {"policy_routed", "terminal_failure_preserved_requires_cause_review",
        "local_stage_failure_preserved_requires_review"}


class SourceChanged(RuntimeError):
    pass


class LocalStageError(RuntimeError):
    pass


class OperationalWatchdog(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path))


def checked(receipt):
    if not isinstance(receipt, dict) or set(receipt) - {"path", "sha256", "bytes"}:
        raise ValueError("An immutable path/SHA256 receipt is required")
    if sha(receipt["path"]) != receipt["sha256"]:
        raise ValueError("Pinned monitor input changed: " + receipt["path"])
    return read(receipt["path"])


def require(value, message):
    if not value:
        raise ValueError(message)


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(temporary, path)


def safe_log(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    value = re.sub(r"https?://[^\s\"'<>]+", "[URL omitted]", str(value or ""))
    value = re.sub(r"\bKGAT_[A-Za-z0-9_]+\b", "[credential omitted]", value)
    return re.sub(r"(?i)(bearer|token|password|api[_ -]?key)([\s:=]+)[^\s,;]+", r"\1\2[redacted]", value)


def execute(command, cwd, log, *, timeout):
    environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    environment.update({name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS")})
    try:
        result = subprocess.run([str(x) for x in command], cwd=cwd, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=timeout, env=environment)
    except subprocess.TimeoutExpired as error:
        Path(log).write_text(safe_log(error.stdout)+"\n"+safe_log(error.stderr)+"\nLocal stage timed out.\n", encoding="utf-8")
        raise LocalStageError("Local stage timed out; preserved log: " + str(log)) from None
    Path(log).write_text(safe_log(result.stdout)+"\n"+safe_log(result.stderr), encoding="utf-8")
    if result.returncode:
        raise LocalStageError(f"Local stage exited {result.returncode}; preserved log: {log}")


def bounded_child(command, cwd, log, *, timeout, deadline):
    remaining = deadline-time.monotonic()
    if remaining <= 0:
        raise OperationalWatchdog("Operational watchdog reached before another local child")
    try:
        execute(command, cwd, log, timeout=min(timeout, remaining))
    except LocalStageError:
        if time.monotonic() >= deadline:
            raise OperationalWatchdog("Operational watchdog reached; partial local output is preserved") from None
        raise


def load_plan(plan_path, prepared_path):
    plan_pin, prepared_pin = pin(plan_path), pin(prepared_path)
    value = read(plan_path)
    # A named wrapper is optional; the list form is the primary CLI contract.
    if isinstance(value, dict):
        require(value.get("schema") == PLAN_SCHEMA, "Unknown adaptive monitor plan schema")
        if value.get("prepared"):
            require(value["prepared"]["sha256"] == prepared_pin["sha256"], "Monitor plan preparation differs")
        value = value["jobs"]
    require(isinstance(value, list) and 1 <= len(value) <= 2, "Choose one or two exact future jobs")
    jobs, tasks, refs = [], set(), set()
    prepared = read(prepared_path)
    for entry in value:
        require(isinstance(entry, dict) and set(entry) == {"deployment", "prior_history", "expected_request"},
                "Every plan job needs deployment/prior_history/expected_request pins")
        doc, history, request = (checked(entry[key]) for key in ("deployment", "prior_history", "expected_request"))
        task, job, submission = doc["task"], doc["job"], doc["submission"]
        require(task in ("3class", "4class") and task not in tasks and job["kernel_slug"] not in refs,
                "Plan must contain distinct task/notebook identities")
        require(doc["schema"] == "wang_accuracy_dt_private_deployment_v1" and doc["status"] == "exact_private_v1"
                and doc["adaptive_next_request"]["sha256"] == entry["expected_request"]["sha256"]
                and submission["version_number"] == job["expected_version_number"] == 1
                and submission["ref"] == job["kernel_slug"] and submission["machine_shape"] == "NvidiaTeslaT4"
                and job["kernel_slug"].split("/")[0] == job["account"], "Require an exact submitted future adaptive private GPU version")
        require(history["schema"] == "filtered_wang_actual_native_history_v1" and history["task"] == task
                and history["prepared_run"]["sha256"] == prepared_pin["sha256"]
                and history["next_request"]["sha256"] == entry["expected_request"]["sha256"]
                and request["schema"] == "filtered_wang_next_native_request_v1" and request["task"] == task
                and request["native_request"] == doc["request"]
                and request["target_sha256"] == history["target_sha256"]
                and request["actual_native_measurements_required"] is True and request["accepted"] is False
                and request["final_identity_locked"] is False and request["remote_submissions"] == 0
                and history["accepted"] is False,
                "Future monitor cannot replace its immutable measured-history request")
        require(task in prepared["tasks"], "The submitted task is absent from preparation")
        attestation_path = Path(entry["deployment"]["path"]).with_name("official_start_attestation.json")
        attestation = read(attestation_path)
        require(attestation["ref"] == job["kernel_slug"] and attestation["version_number"] == 1
                and attestation["is_private"] is True and attestation["machine_shape"] == "NvidiaTeslaT4"
                and attestation["source_fingerprint"] == doc["source_fingerprint"] == submission["source_fingerprint"],
                "Official future private-source attestation differs")
        tasks.add(task)
        refs.add(job["kernel_slug"])
        jobs.append(dict(entry, task=task, ref=job["kernel_slug"], version=1, attestation=pin(attestation_path),
                         notebook=doc["notebook"], paired_plan=doc["plan"]))
    return plan_pin, prepared_pin, jobs


def source_paths(base_repo):
    local = [ROOT/"tools"/name for name in (
        "monitor_adaptive_filtered_wang.py", "adaptive_filtered_wang_gpu.py", "adaptive_filtered_wang_hosted_entry.py",
        "filtered_wang_gpu.py", "filtered_wang_native.py", "filtered_wang_hosted_entry.py",
        "advance_filtered_native_wang.py", "run_filtered_native_wang.py", "route_filtered_wang_bayesian.py")]
    local += [ROOT/"behavioral/research"/name for name in (
        "filtered_wang_target.py", "targeted_wang_search.py", "filtered_wang_bayesian.py")]
    local += [Path(base_repo)/name for name in (
        "tools/deploy_wang_accuracy_dt.py", "tools/review_wang_accuracy_dt_native.py", "tools/review_sized_wang_hosted.py",
        "tools/final_wang_kaggle_gpu.py", "tools/staged_wang_native_runner.py", "tools/sized_wang_hosted_entry.py",
        "tools/wang_staged_cache.py", "tools/kaggle_parallel_vision.py", "tools/backup_vision_outputs.py",
        "tools/watch_continuous_wang_hosted.py", "tools/private_artifact_archive.py", "tools/vision_artifacts.py",
        "tools/vision_gpu_telemetry.py",
        "tools/windows_artifact_inventory.py", "tools/collect_kaggle_wang_results.py", "tools/propose_final_wang_fit.py",
        "decision/config.py", "decision/inputs.py", "decision/readout.py", "decision/synaptic_precision.py",
        "decision/synaptic_precision_graph.py", "decision/standalone_argument_readback.py", "decision/sized_kinetic_validation.py",
        "behavioral/research/roshan_native_protocol.py", "behavioral/research/wang_accuracy_dt_stage.py",
        "behavioral/research/control_eligibility.py", "behavioral/research/final_wang_native.py")]
    return local


def bindings(args, jobs):
    paths = [args.plan, args.prepared, *source_paths(args.base_repo)]
    for job in jobs:
        paths += [Path(job[key]["path"]) for key in ("deployment", "prior_history", "expected_request",
                                                     "attestation", "notebook", "paired_plan")]
    return {str(Path(path).resolve()): sha(path) for path in paths}


def assert_bound(state):
    for path, digest in state["bindings"].items():
        if sha(path) != digest:
            raise SourceChanged("A bound monitor/source/input changed: " + path)


def retained_signals(watch, deployment):
    """Read only the exact log already preserved by this job's one observer."""
    from tools.vision_gpu_telemetry import validate_telemetry
    from tools.vision_artifacts import _io_path
    doc = read(deployment)
    inventory = read(_io_path(Path(watch["inventory"])))
    require(inventory["ref"] == watch["ref"] and inventory["version_number"] == watch["version"],
            "Telemetry inventory differs from the observed exact version")
    entry = inventory.get("live_log_backup", {})
    manifest = entry.get("manifest_path")
    result = dict(gpu_fresh=False, gpu_telemetry=None, native_progress=None)
    if not manifest:
        return result
    path = Path(manifest).resolve()
    require(path.is_relative_to(Path(deployment).resolve().parent), "Retained log escaped its submitted job")
    logs = read(_io_path(path))
    require(logs.get("schema") == "vision_live_log_backup_v1" and logs.get("source") == "kaggle_exact_version_log_stream"
            and logs.get("ref") == watch["ref"] and logs.get("version_number") == watch["version"]
            and len(logs["events"]) == entry["events"], "Retained exact-version log identity changed")
    clock = datetime.now(timezone.utc)
    for event in logs["events"]:
        for line in event["data"].splitlines():
            if not line.startswith(("VISION_GPU ", "WANG_PROGRESS ")):
                continue
            try:
                payload = json.loads(line.split(" ", 1)[1])
                if line.startswith("VISION_GPU "):
                    sample = validate_telemetry(payload, doc["job"], doc["submission"], now=clock)
                    prior = result["gpu_telemetry"]
                    if sample["identity_validated"] and (prior is None or sample["measured_at"] >= prior["measured_at"]):
                        result["gpu_telemetry"] = sample
                elif (payload.get("ref") == watch["ref"] and payload.get("version_number") == watch["version"]
                      and payload.get("task") == doc["task"] and isinstance(payload.get("measured_at"), str)):
                    previous = result["native_progress"]
                    if previous is None or payload["measured_at"] >= previous["measured_at"]:
                        result["native_progress"] = payload
            except (ValueError, TypeError, KeyError):
                continue
    result["gpu_fresh"] = bool(watch["status"] == "RUNNING" and result["gpu_telemetry"]
                               and result["gpu_telemetry"]["available"])
    return result


def immutable_stage(folder, marker, command, cwd, log, timeout, state, deadline):
    marker = folder/marker
    if marker.is_file():
        return pin(marker)
    require(not folder.exists(), "An incomplete stage is preserved; use a new reviewed controller output: " + str(folder))
    assert_bound(state)
    bounded_child(command, cwd, log, timeout=timeout, deadline=deadline)
    assert_bound(state)
    require(marker.is_file(), "Local stage did not produce its immutable result: " + str(marker))
    return pin(marker)


def process_job(args, job, row, state, controller_path):
    folder = args.output.resolve()/job["task"]
    folder.mkdir(exist_ok=True)
    attempts = row.get("observation_attempts", 0)+1
    row.update(stage="observing", observation_attempts=attempts, ref=job["ref"], version=1)
    state["updated_at"] = now()
    save(controller_path, state)
    deployment = Path(job["deployment"]["path"])
    try:
        assert_bound(state)
        bounded_child([args.api_python, "-B", "-m", "tools.deploy_wang_accuracy_dt", "observe", deployment],
                args.base_repo, folder/f"observation_{attempts:05d}.log", timeout=args.observe_timeout, deadline=args._deadline)
        assert_bound(state)
    except LocalStageError as error:
        assert_bound(state)
        row.update(stage="observation_failure_preserved_retry_pending", error=str(error), last_failure_at=now())
        return
    watch = read(deployment.parent/"watch.json")
    require(watch["ref"] == job["ref"] and watch["version"] == 1, "Observer returned a different notebook/version")
    row.update(status=watch["status"], checked_at=watch["checked_at"], watch=str(deployment.parent/"watch.json"),
        available_files=watch.get("available_files"), downloaded_files=watch.get("downloaded_files"),
        backup_complete=watch.get("backup_complete"), gpu_samples=watch.get("gpu_samples", []))
    row.update(retained_signals(watch, deployment))
    row.pop("error", None)
    if watch["status"] in TERMINAL_FAILURE:
        row["stage"] = ("terminal_failure_preserved_requires_cause_review" if watch.get("backup_complete")
                        else "preserving_failed_outputs")
        return
    if watch["status"] != "COMPLETE" or not watch.get("backup_complete"):
        return
    stage = "native_review"
    try:
        review_dir = folder/"native_review_01"
        review = immutable_stage(review_dir, "verified_bank.json", [args.numerical_python, "-B",
            ROOT/"tools/adaptive_filtered_wang_gpu.py", "--base-repo", args.base_repo, "--collect", deployment,
            "--inventory", watch["inventory"], "--output", review_dir], ROOT, folder/"native_review_01.log", 1800, state, args._deadline)
        stage = "actual_cost_and_advance"
        advance_dir = folder/"cost_and_next_request_01"
        advance = immutable_stage(advance_dir, "advance.json", [args.numerical_python, "-B",
            ROOT/"tools/advance_filtered_native_wang.py", "--prepared", args.prepared, "--bank", review["path"],
            "--history", job["prior_history"]["path"], "--expected-request", job["expected_request"]["path"],
            "--output", advance_dir], ROOT, folder/"cost_and_next_request_01.log", 600, state, args._deadline)
        stage = "authenticated_Bayesian_policy"
        policy_dir = folder/"policy_01"
        route = immutable_stage(policy_dir, "route.json", [args.numerical_python, "-B",
            ROOT/"tools/route_filtered_wang_bayesian.py", "--prepared", args.prepared, "--advance", advance["path"],
            "--output", policy_dir, "--gp-max-seconds", args.gp_max_seconds], ROOT, folder/"policy_01.log", 600, state, args._deadline)
        policy = checked(route)
        require(policy["schema"] == "filtered_wang_authenticated_Bayesian_route_v1" and policy["task"] == job["task"]
                and policy["source_advance"]["sha256"] == advance["sha256"]
                and policy["remote_submissions"] == 0 and policy["accepted"] is False,
                "Policy output is not the authenticated unaccepted local continuation")
        checked(policy["actual_history"])
        if policy["next_request"] is not None:
            checked(policy["next_request"])
        row.update(stage="policy_routed", native_review=review, actual_advance=advance, route=route,
                   policy_history=policy["actual_history"], next_request=policy["next_request"],
                   decision=policy["decision"], accepted=False)
    except (SourceChanged, OperationalWatchdog):
        raise
    except (LocalStageError, ValueError, OSError, KeyError) as error:
        row.update(stage="local_stage_failure_preserved_requires_review", failed_stage=stage,
                   error=str(error), failure_preserved_at=now())


def run(args):
    plan_pin, prepared_pin, jobs = load_plan(args.plan, args.prepared)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.base_repo.resolve()))
    from tools import kaggle_parallel_vision as kaggle
    with ExitStack() as locks:
        locks.enter_context(kaggle.state_lock(args.output/"controller"))
        # The deployment-local lock prevents another output/controller from
        # observing/backing up the same future job concurrently.
        for job in sorted(jobs, key=lambda x: x["ref"]):
            locks.enter_context(kaggle.state_lock(Path(job["deployment"]["path"]).parent/"adaptive_observer_controller"))
        controller_path = args.output/"controller.json"
        runtime = {name: str(Path(getattr(args, name)).resolve()) for name in ("base_repo", "api_python", "numerical_python")}
        if controller_path.is_file():
            state = read(controller_path)
            require(state["schema"] == SCHEMA and state["plan"] == plan_pin and state["prepared"] == prepared_pin,
                    "Controller output belongs to another immutable plan/preparation")
            require(state["runtime"] == runtime, "Resume must use the same bound API/numerical/base runtime")
            assert_bound(state)
            if state["status"] in ("adaptive_round_routed", "action_required"):
                return state
            state.update(pid=os.getpid(), resumed_at=now())
        else:
            state = dict(schema=SCHEMA, pid=os.getpid(), started_at=now(), plan=plan_pin, prepared=prepared_pin,
                bindings=bindings(args, jobs), status="observing_exact_adaptive_submissions", tasks={},
                runtime=runtime,
                poll_seconds=args.poll_seconds, submissions_performed=0, accepted=False)
        save(controller_path, state)
        started = time.monotonic()
        args._deadline = started+args.max_seconds
        for observation in range(args.max_polls):
            assert_bound(state)
            if time.monotonic()-started >= args.max_seconds:
                break
            for job in jobs:
                row = state["tasks"].setdefault(job["task"], {})
                if row.get("stage") in DONE:
                    continue
                try:
                    process_job(args, job, row, state, controller_path)
                except OperationalWatchdog:
                    state.update(status="operational_watchdog_reached_not_scientific_stop", finished_at=now())
                    save(controller_path, state)
                    return state
                except SourceChanged:
                    raise
                except (ValueError, OSError, KeyError) as error:
                    row.update(stage="local_stage_failure_preserved_requires_review", failed_stage="exact_observation",
                               error=str(error), failure_preserved_at=now())
                state["updated_at"] = now()
                save(controller_path, state)
            if len(state["tasks"]) == len(jobs) and all(row.get("stage") in DONE for row in state["tasks"].values()):
                state.update(status="adaptive_round_routed" if all(row["stage"] == "policy_routed" for row in state["tasks"].values())
                             else "action_required", finished_at=now())
                save(controller_path, state)
                return state
            if observation+1 < args.max_polls:
                time.sleep(min(args.poll_seconds, max(0., args.max_seconds-(time.monotonic()-started))))
        state.update(status="operational_watchdog_reached_not_scientific_stop", finished_at=now())
        save(controller_path, state)
        return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--base-repo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--api-python", type=Path, default=Path("C:/Users/YRS/AppData/Local/Programs/Python/Python313/python.exe"))
    parser.add_argument("--numerical-python", required=True, type=Path)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--max-polls", type=int, default=720)
    parser.add_argument("--max-seconds", type=float, default=43200.)
    parser.add_argument("--observe-timeout", type=float, default=240.)
    parser.add_argument("--gp-max-seconds", type=float, default=5.)
    args = parser.parse_args()
    if not (30 <= args.poll_seconds <= 3600 and 1 <= args.max_polls <= 2880
            and 30 <= args.max_seconds <= 86400 and 30 <= args.observe_timeout <= 600
            and 0 < args.gp_max_seconds <= 60):
        parser.error("Use bounded positive watchdog, polling and local-stage limits")
    try:
        result = run(args)
    except Exception as error:
        args.output.mkdir(parents=True, exist_ok=True)
        result = dict(schema=SCHEMA, status="bound_source_or_controller_failure_preserved", error=str(error),
                      pid=os.getpid(), finished_at=now(), submissions_performed=0, accepted=False)
        # The live controller snapshot and any failed scientific stages remain.
        failure = args.output/f"controller_failure_{time.time_ns()}.json"
        save(failure, result)
        print(json.dumps(result, ensure_ascii=False))
        raise
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
