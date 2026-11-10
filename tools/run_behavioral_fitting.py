"""Run and resume a hash-bound fitting plan without an interactive agent.

Each plan invokes registered scientific programs. Native programs retain their
own exact-version submission, collection, scoring and optimizer checkpoints.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import safe_message, state_lock, write_json

WORK = ROOT.parent / "work"
INTERPRETERS = {
    "api": Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "Programs/Python/Python313/python.exe",
    "numerical": WORK / "vision_runtime/Scripts/python.exe",
    "ax": WORK / "goal33_ax_runtime/Scripts/python.exe",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def checked(binding):
    path = Path(binding["path"]).resolve(strict=True)
    if sha(path) != binding["sha256"]:
        raise ValueError("Registered dependency changed: " + path.name)
    return path


def managed(path):
    result = Path(path).resolve()
    if not result.is_relative_to(WORK.resolve()) or result == WORK.resolve():
        raise ValueError("Execution output must be inside the project work directory")
    return result


def validate_plan(path):
    plan = read(path)
    if plan.get("schema") != "reproducible_behavioral_fitting_plan_v1":
        raise ValueError("Registered fitting plan required")
    checked(plan["goal"])
    for binding in plan["dependencies"]:
        checked(binding)
    ids = [step["id"] for step in plan["steps"]]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Unique nonempty fitting steps required")
    seen = set()
    for step in plan["steps"]:
        if not step["id"].replace("-", "").replace("_", "").isalnum():
            raise ValueError("Invalid step identifier")
        source = checked(step["program"])
        if not source.is_relative_to(ROOT / "tools") or source.suffix != ".py":
            raise ValueError("Only registered repository programs may execute")
        if step["interpreter"] not in INTERPRETERS or not INTERPRETERS[step["interpreter"]].is_file():
            raise ValueError("Assigned interpreter is unavailable")
        if not isinstance(step["arguments"], list) or not all(isinstance(arg, str) for arg in step["arguments"]):
            raise ValueError("Program arguments must be an explicit string array")
        if not set(step.get("requires", [])).issubset(seen):
            raise ValueError("Prerequisites must precede their dependent steps")
        if not step.get("outputs") or step.get("timeout_seconds", 0) <= 0:
            raise ValueError("Each stage needs outputs and an operational watchdog")
        seen.add(step["id"])
    if plan.get("max_parallel", 2) not in (1, 2):
        raise ValueError("At most two fitting workers are permitted")
    return plan


def expand(value, output, run_stamp):
    return value.replace("{output}", str(output)).replace("{run_stamp}", run_stamp)


def pointer(value, path):
    for key in path.strip("/").split("/"):
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def output_proofs(step, output, run_stamp):
    proofs = []
    for spec in step["outputs"]:
        path = managed(expand(spec["path"], output, run_stamp))
        if not path.is_relative_to(output):
            raise ValueError("A stage output cannot borrow another execution's result")
        proof = dict(path=str(path), sha256=sha(path))
        if spec.get("statuses") and pointer(read(path), spec.get("status_pointer", "/status")) not in spec["statuses"]:
            raise ValueError("Unrecognized scientific result status: " + path.name)
        proofs.append(proof)
    return proofs


def condition_met(step, output, run_stamp):
    condition = step.get("when")
    if not condition:
        return True
    path = managed(expand(condition["path"], output, run_stamp))
    return pointer(read(path), condition["pointer"]) == condition["equals"]


def _execute(step, output, run_stamp):
    folder = output / step["id"]
    folder.mkdir(parents=True, exist_ok=False)
    command = [str(INTERPRETERS[step["interpreter"]]), "-B", "-X", "utf8", str(checked(step["program"]))]
    command.extend(expand(arg, output, run_stamp) for arg in step["arguments"])
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       NUMEXPR_NUM_THREADS="1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    started = time.monotonic()
    record = dict(schema="registered_fitting_step_attempt_v1", id=step["id"], command=command,
                  started_at=stamp(), status="starting", scientific_acceptance=False)
    receipt = folder / "attempt.json"
    write_json(receipt, record)
    with (folder / "process.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                   shell=False, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
        record.update(status="running", pid=process.pid)
        write_json(receipt, record)
        try:
            code = process.wait(timeout=step["timeout_seconds"])
        except subprocess.TimeoutExpired:
            # Preserve the live child and any remote work for reconciliation.
            # Its scientific program owns remote cancellation and retry policy.
            record.update(status="watchdog_needs_reconciliation", elapsed_seconds=time.monotonic() - started,
                          updated_at=stamp(), child_stopped=False)
            write_json(receipt, record)
            return record
    record.update(exit_code=code, elapsed_seconds=time.monotonic() - started, updated_at=stamp())
    try:
        record["outputs"] = output_proofs(step, output, run_stamp)
        record["status"] = "complete" if code in step.get("terminal_exit_codes", [0]) else "needs_cause_review"
    except (OSError, KeyError, ValueError, TypeError) as exc:
        record.update(status="needs_cause_review", error=safe_message(exc))
    write_json(receipt, record)
    return record


def run(plan_path, output):
    plan_path = Path(plan_path).resolve()
    plan = validate_plan(plan_path)
    output = managed(output)
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "pipeline.json"
    binding = dict(path=str(plan_path), sha256=sha(plan_path))
    with state_lock(state_path):
        if state_path.is_file():
            state = read(state_path)
            if state["plan"] != binding:
                raise ValueError("Resume requires the byte-identical registered plan")
        else:
            if any(path.name != "pipeline.json.lock" for path in output.iterdir()):
                raise FileExistsError("Preserve partial files and choose a fresh execution output")
            state = dict(schema="reproducible_behavioral_fitting_execution_v1", plan=binding,
                         run_stamp=datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz"),
                         started_at=stamp(), steps={}, goal_complete=False)
        state.update(pid=os.getpid(), updated_at=stamp())
        for step in plan["steps"]:
            previous = state["steps"].get(step["id"])
            if previous and previous["status"] == "complete":
                for proof in previous["outputs"]:
                    checked(proof)
            elif previous and previous["status"] not in ("skipped_by_registered_gate",):
                attempt = output / step["id"] / "attempt.json"
                saved = read(attempt) if attempt.is_file() else previous
                if saved.get("status") == "complete":
                    for proof in saved["outputs"]:
                        checked(proof)
                    state["steps"][step["id"]] = saved
                else:
                    state.update(status="needs_prior_attempt_reconciliation", updated_at=stamp())
                    write_json(state_path, state)
                    return 2
        state["status"] = "running"
        write_json(state_path, state)
        running = {}
        with ThreadPoolExecutor(max_workers=plan.get("max_parallel", 2)) as pool:
            while True:
                changed = False
                for step in plan["steps"]:
                    key = step["id"]
                    if key in state["steps"] or key in running:
                        continue
                    required = [state["steps"].get(name, {}).get("status") for name in step.get("requires", [])]
                    if "skipped_by_registered_gate" in required:
                        state["steps"][key] = dict(status="skipped_by_registered_gate", updated_at=stamp())
                        changed = True
                        continue
                    if not all(status == "complete" for status in required):
                        continue
                    if not condition_met(step, output, state["run_stamp"]):
                        state["steps"][key] = dict(status="skipped_by_registered_gate", updated_at=stamp())
                        changed = True
                        continue
                    if len(running) >= plan.get("max_parallel", 2):
                        break
                    future = pool.submit(_execute, step, output, state["run_stamp"])
                    running[key] = future
                    state["steps"][key] = dict(status="running", updated_at=stamp())
                    changed = True
                if changed:
                    state["updated_at"] = stamp()
                    write_json(state_path, state)
                if not running:
                    break
                finished, _ = wait(running.values(), timeout=1, return_when=FIRST_COMPLETED)
                for key, future in list(running.items()):
                    if future not in finished:
                        continue
                    try:
                        state["steps"][key] = future.result()
                    except Exception as exc:
                        state["steps"][key] = dict(status="needs_cause_review", error=safe_message(exc), updated_at=stamp())
                    del running[key]
                    state["updated_at"] = stamp()
                    write_json(state_path, state)
        complete = len(state["steps"]) == len(plan["steps"]) and all(
            row["status"] in ("complete", "skipped_by_registered_gate") for row in state["steps"].values())
        state.update(status="registered_stages_finished" if complete else "awaiting_review_or_dependency",
                     updated_at=stamp(), goal_complete=False)
        write_json(state_path, state)
        return 0 if complete else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--inspect", action="store_true")
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--resume", action="store_true")
    actions.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    if args.status:
        print(json.dumps(read(managed(args.output) / "pipeline.json"), ensure_ascii=False, indent=2))
        return 0
    if args.inspect:
        plan = validate_plan(args.plan)
        print(json.dumps(dict(status="plan_verified", goal=plan["goal"], steps=[s["id"] for s in plan["steps"]],
                              new_submissions=0, new_fits=0), ensure_ascii=False, indent=2))
        return 0
    return run(args.plan, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
