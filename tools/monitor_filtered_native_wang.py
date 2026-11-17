"""One bounded observer: exact Kaggle versions -> all backups -> review -> cost.

No submission is performed here. An uncertain submission, cancellation, scientific
failure, or failed independent review is never turned into an automatic duplicate.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def now():
    return datetime.now(timezone.utc).isoformat()


def execute(command, cwd, log, *, timeout):
    # A timeout leaves a recorded technical failure. subprocess.run terminates
    # its own child; it never stops an unrelated job or guesses a Kaggle state.
    environment = dict(os.environ, PYTHONIOENCODING="utf-8")
    environment.update({name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                               "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
    result = subprocess.run([str(v) for v in command], cwd=cwd, capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=timeout, env=environment)
    Path(log).write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Local stage exited {result.returncode}; preserved log: {log}")


def run(args):
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.base_repo.resolve()))
    from tools import kaggle_parallel_vision as kaggle

    with kaggle.state_lock(output / "controller"):
        controller_path = output / "controller.json"
        if controller_path.exists() and read(controller_path).get("status") == "native_round_scored":
            return read(controller_path)
        source_paths = [root / "tools" / name for name in (
            "monitor_filtered_native_wang.py", "filtered_wang_gpu.py", "filtered_wang_native.py",
            "filtered_wang_hosted_entry.py", "advance_filtered_native_wang.py", "run_filtered_native_wang.py")]
        source_paths += [root / "behavioral/research" / name for name in (
            "filtered_wang_target.py", "targeted_wang_search.py")]
        source_paths += [args.base_repo / name for name in (
            "tools/deploy_wang_accuracy_dt.py", "tools/review_wang_accuracy_dt_native.py",
            "tools/review_sized_wang_hosted.py", "tools/final_wang_kaggle_gpu.py",
            "tools/sized_wang_hosted_entry.py", "decision/readout.py",
            "behavioral/research/control_eligibility.py")]
        sources = {str(path): sha(path) for path in source_paths}
        state = dict(schema="filtered_native_Wang_controller_v1", pid=os.getpid(), started_at=now(),
                     status="observing_exact_submissions", prepared=str(args.prepared.resolve()),
                     deployments=[str(p.resolve()) for p in args.deployment], sources=sources,
                     tasks={}, poll_seconds=args.poll_seconds, submissions_performed=0)
        save(controller_path, state)
        for observation in range(args.max_polls):
            for path, expected in sources.items():
                if sha(path) != expected:
                    raise RuntimeError("A bound local observer/reviewer source changed: " + path)
            for deployment in args.deployment:
                doc = read(deployment)
                task = doc["task"]
                previous = state["tasks"].get(task, {})
                if previous.get("stage") in ("scored", "terminal_failure_preserved_requires_cause_review"):
                    continue
                folder = output / task
                folder.mkdir(exist_ok=True)
                execute([args.api_python, "-B", "-m", "tools.deploy_wang_accuracy_dt",
                         "observe", deployment], args.base_repo, folder / "last_observation.log", timeout=240)
                watch = read(deployment.parent / "watch.json")
                row = dict(stage="observing", ref=watch["ref"], version=watch["version"],
                           status=watch["status"], checked_at=watch["checked_at"],
                           available_files=watch.get("available_files"),
                           downloaded_files=watch.get("downloaded_files"),
                           backup_complete=watch.get("backup_complete"),
                           watch=str(deployment.parent / "watch.json"))
                state["tasks"][task] = row
                state["updated_at"] = now()
                save(controller_path, state)
                if row["status"] in ("ERROR", "CANCELLED", "CANCELED", "FAILED"):
                    row["stage"] = ("terminal_failure_preserved_requires_cause_review" if row["backup_complete"]
                                    else "preserving_failed_outputs")
                    save(controller_path, state)
                    continue
                if row["status"] != "COMPLETE" or not row["backup_complete"]:
                    continue
                review_output = folder / "native_review_01"
                if not (review_output / "verified_bank.json").is_file():
                    if review_output.exists():
                        raise RuntimeError("An incomplete review is preserved; use a fresh reviewed attempt, not overwrite")
                    execute([args.numerical_python, "-B", root / "tools/filtered_wang_gpu.py",
                             "--base-repo", args.base_repo, "--collect", deployment,
                             "--inventory", watch["inventory"], "--output", review_output],
                            root, folder / "native_review_01.log", timeout=1200)
                score_output = folder / "cost_and_next_request_01"
                if not (score_output / "advance.json").is_file():
                    execute([args.numerical_python, "-B", root / "tools/advance_filtered_native_wang.py",
                             "--prepared", args.prepared, "--bank", review_output / "verified_bank.json",
                             "--output", score_output], root, folder / "cost_and_next_request_01.log", timeout=300)
                row.update(stage="scored", native_review=str(review_output / "verified_bank.json"),
                           cost_and_next_request=str(score_output / "advance.json"))
                save(controller_path, state)
            if len(state["tasks"]) == len(args.deployment) and all(
                    item.get("stage") in ("scored", "terminal_failure_preserved_requires_cause_review")
                    for item in state["tasks"].values()):
                successful = all(item.get("stage") == "scored" for item in state["tasks"].values())
                state.update(status="native_round_scored" if successful else "action_required", finished_at=now(), accepted=False)
                save(controller_path, state)
                return state
            time.sleep(args.poll_seconds)
        state.update(status="operational_watchdog_reached_not_scientific_stop", finished_at=now())
        save(controller_path, state)
        return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--deployment", type=Path, action="append", required=True)
    parser.add_argument("--base-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--api-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--numerical-python", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--max-polls", type=int, default=720)
    args = parser.parse_args()
    if args.poll_seconds < 30 or args.max_polls < 1 or len(args.deployment) != 2:
        parser.error("Exactly two tasks and a bounded polling interval >=30s are required")
    try:
        result = run(args)
    except Exception as exc:
        result = dict(schema="filtered_native_Wang_controller_failure_v1", status="local_stage_failure_preserved",
                      error=str(exc), pid=os.getpid(), finished_at=now())
        args.output.mkdir(parents=True, exist_ok=True)
        save(args.output / "controller_failure.json", result)
        print(json.dumps(result, ensure_ascii=False))
        raise
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
