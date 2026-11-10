"""Resumable, finite native ask/measure/review/tell loop for one registered block."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.kaggle_parallel_vision import safe_message, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha

WORK = ROOT.parent / "work"
INTERPRETERS = dict(api=Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "Programs/Python/Python313/python.exe",
                    numerical=WORK / "vision_runtime/Scripts/python.exe", ax=WORK / "goal33_ax_runtime/Scripts/python.exe")
TASKS = ("3class", "4class")


def now():
    return datetime.now(timezone.utc).isoformat()


def checked(binding):
    path = Path(binding["path"]).resolve(strict=True)
    if bind(path) != binding:
        raise ValueError("Immutable dependency changed: " + path.name)
    return path


def managed(path):
    path = Path(path).resolve()
    if not path.is_relative_to(WORK.resolve()) or path == WORK.resolve():
        raise ValueError("The loop output must remain inside project work")
    return path


def registration(path):
    value = read(path)
    if value.get("schema") != "goal37_recurrence_interaction_registration_v1" or value.get("context") != "source_0":
        raise ValueError("The registered recurrence block is required")
    for name in ("goal", "protocol", "original_actual_objective", "prior_costs"):
        checked(value[name])
    if value["execution"]["maximum_waves"] != 2 or value["execution"]["requests_per_task_per_wave"] != 3:
        raise ValueError("Exactly the registered two-wave operational extent is permitted")
    for task in TASKS:
        checked(value["anchors"][task]["measurement"])
        checked(value["anchors"][task]["independent_review"])
    for name, digest in value["source_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Registered source changed: " + name)
    return value


class Loop:
    def __init__(self, path, output):
        self.path, self.output = Path(path).resolve(), managed(output)
        self.reg = registration(self.path)
        self.state_path = self.output / "recurrence_loop.json"
        self.state = None
        self._lock = threading.RLock()

    def save(self, status=None, **fields):
        with self._lock:
            if status:
                self.state["status"] = status
            self.state.update(pid=os.getpid(), updated_at=now(), **fields)
            write_json(self.state_path, self.state)
            self.publish_portal()

    def publish_portal(self, preparation=None):
        value = self.reg.get("portal_execution_path")
        if not value:
            return
        path = Path(value).resolve()
        if path != ROOT / "research/GOAL37_EXECUTION_20261111.json":
            raise ValueError("The loop may update only its registered current portal pointer")
        execution = read(path)
        execution["portal_stage"] = "Goal37 | برازش بیزیِ رقابت ونگ با اتصال ثابت"
        execution["recurrence_loop"] = dict(path=str(self.state_path), status=self.state["status"],
                                            stage=self.state.get("stage"), updated_at=now())
        execution.setdefault("stages", {})["Wang_BO"] = self.state["status"] + ": " + self.state.get("stage", "initialization")
        if preparation is not None:
            execution["native_preparation"] = bind(preparation)
        execution["updated_at"] = now()
        write_json(path, execution)

    def save_attempt(self, key, attempt, **fields):
        with self._lock:
            self.state["steps"][key] = dict(attempt)
            self.save(**fields)

    def step(self, key, module, arguments, *, interpreter="api", outputs=(), watchdog=1800):
        """A previous incomplete call is reconciled explicitly, never repeated blindly."""
        previous = self.state["steps"].get(key)
        if previous:
            if previous["status"] != "complete":
                raise RuntimeError("Reconcile preserved prior step before resuming: " + key)
            for proof in previous["outputs"]:
                checked(proof)
            return
        registration(self.path)
        folder = self.output / "steps" / key
        folder.mkdir(parents=True, exist_ok=False)
        command = [str(INTERPRETERS[interpreter]), "-B", "-X", "utf8", "-m", "tools." + module]
        command.extend(map(str, arguments))
        attempt = dict(status="starting", program=module, command=command, started_at=now(), log=str(folder / "process.log"))
        self.save_attempt(key, attempt, stage=key)
        start = time.monotonic()
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                           NUMEXPR_NUM_THREADS="1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
        with (folder / "process.log").open("x", encoding="utf-8") as stream:
            child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                                     shell=False, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
            attempt.update(status="running", pid=child.pid)
            self.save_attempt(key, attempt)
            try:
                code = child.wait(timeout=watchdog)
            except subprocess.TimeoutExpired:
                attempt.update(status="watchdog_needs_reconciliation", elapsed_seconds=time.monotonic() - start,
                               child_stopped=False)
                self.save_attempt(key, attempt)
                raise RuntimeError("Keep observing the existing child; no duplicate stage is allowed")
        attempt.update(exit_code=code, elapsed_seconds=time.monotonic() - start, completed_at=now())
        if code != 0:
            attempt["status"] = "needs_cause_review"
            self.save_attempt(key, attempt)
            raise RuntimeError("A preserved child step needs cause review: " + key)
        try:
            attempt["outputs"] = [bind(Path(p)) for p in outputs]
        except OSError:
            attempt["status"] = "needs_cause_review"
            self.save_attempt(key, attempt)
            raise
        attempt["status"] = "complete"
        self.save_attempt(key, attempt)

    def score_one(self, wave, bank, task, candidate):
        trial = candidate["trial_index"]
        identifier = candidate.get("candidate_id", "ri-" + candidate["parameter_key"][:12])
        folder = self.output / f"wave_{wave:02d}" / "scores" / task / f"trial_{trial}"
        result = folder / "result.json"
        key = f"score-{wave:02d}-{task}-{trial}"
        self.step(key, "score_goal37_recurrence_point",
                  ["--registration", self.path, "--bank", bank, "--task", task, "--candidate", identifier, "--output", folder],
                  interpreter="numerical", outputs=[result], watchdog=1800)
        review_folder = folder.with_name(folder.name + "_review")
        review = review_folder / "review.json"
        self.step(key + "-review", "review_goal37_recurrence_point",
                  ["--fits", folder, "--registration", self.path, "--output", review_folder],
                  interpreter="numerical", outputs=[review], watchdog=1800)
        return dict(task=task, trial_index=trial, measurement=bind(result), independent_review=bind(review))

    def run(self):
        self.output.mkdir(parents=True, exist_ok=True)
        with state_lock(self.state_path):
            if self.state_path.exists():
                self.state = read(self.state_path)
                if self.state.get("registration") != bind(self.path):
                    raise ValueError("Cannot resume another registered block")
                if self.state.get("status") == "finite_block_complete":
                    for proof in self.state.get("measurements", []):
                        checked(proof["measurement"])
                        checked(proof["independent_review"])
                    return 0
            else:
                self.state = dict(schema="goal37_finite_native_recurrence_loop_v1", registration=bind(self.path),
                                  steps={}, waves=[], measurements=[], started_at=now(), goal_complete=False,
                                  prior_costs=self.reg["prior_costs"], new_native_objective_observations=0,
                                  new_native_point_reviews=0)
            self.save("running")
            try:
                optimizer = self.output / "optimizer"
                self.step("initialize", "goal37_recurrence_optimizer",
                          ["initialize", "--registration", self.path, "--output", optimizer],
                          interpreter="ax", outputs=[optimizer / "initialization.json"], watchdog=300)
                states = [optimizer / task / "state.json" for task in TASKS]
                for wave in (1, 2):
                    folder = self.output / f"wave_{wave:02d}"
                    folder.mkdir(exist_ok=True)
                    requests_path = folder / "requests.json"
                    self.step(f"ask-{wave:02d}", "goal37_recurrence_optimizer",
                              ["ask", "--states", *states, "--count", 3, "--output", requests_path],
                              interpreter="ax", outputs=[requests_path], watchdog=600)
                    requests = read(requests_path)
                    points = [(task, p) for task, group in requests.get("tasks", {}).items() for p in group.get("candidates", [])]
                    if not points:
                        self.save("finite_block_complete", stop_reason="no_additional_registered_actual_request",
                                  last_requests=bind(requests_path))
                        return 0
                    if wave > len(self.state["waves"]):
                        run_id = "goal37-recurrence-" + datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz")
                        self.state["waves"].append(dict(wave=wave, run_id=run_id, requests=bind(requests_path)))
                        self.save(stage=f"prepare-wave-{wave:02d}")
                    saved_wave = self.state["waves"][wave - 1]
                    native_work = WORK / "kaggle_parallel_vision" / saved_wave["run_id"]
                    prep = native_work / "preparation.json"
                    self.step(f"prepare-{wave:02d}", "build_goal37_recurrence_jobs",
                              ["--requests", requests_path, "--registration", self.path, "--run-id", saved_wave["run_id"]],
                              interpreter="numerical", outputs=[prep], watchdog=1800)
                    proof = native_work / "secondary_offline_input_review_01.json"
                    self.step(f"input-review-{wave:02d}", "review_goal37_recurrence_preparation",
                              ["--preparation", prep, "--output", proof], interpreter="numerical", outputs=[proof], watchdog=900)
                    self.publish_portal(preparation=prep)
                    # The immutable builder product points to this predetermined independent proof.
                    bank = native_work / "verified_01/comparison.json"
                    self.step(f"native-{wave:02d}", "run_goal37_recurrence_native",
                              ["--preparation", prep, "--execute"], outputs=[bank], watchdog=25 * 3600)
                    saved_wave.update(preparation=bind(prep), native_bank=bind(bank))
                    self.save(stage=f"score-wave-{wave:02d}")
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        rows = list(pool.map(lambda item: self.score_one(wave, bank, *item), points))
                    measured_path = folder / "reviewed_measurements.json"
                    payload = dict(schema="goal37_recurrence_actual_measurements_v1", status="verified", registration=bind(self.path),
                                   requests=bind(requests_path), native_bank=bind(bank), measurements=rows,
                                   score_is_surrogate_prediction=False, held_human_outcomes_read=False)
                    if measured_path.exists():
                        if read(measured_path) != payload:
                            raise ValueError("Preserve mismatching prior reviewed measurement list")
                    else:
                        write_json(measured_path, payload)
                    for task, state in zip(TASKS, states):
                        if not any(row["task"] == task for row in rows):
                            continue
                        receipt = folder / (task + "_tell.json")
                        self.step(f"tell-{wave:02d}-{task}", "goal37_recurrence_optimizer",
                                  ["tell", "--state", state, "--measurements", measured_path, "--output", receipt],
                                  interpreter="ax", outputs=[receipt], watchdog=300)
                    saved_wave["measurements"] = bind(measured_path)
                    for row in rows:
                        if row not in self.state["measurements"]:
                            self.state["measurements"].append(row)
                    finite = sum(read(checked(row["measurement"])).get("objective") is not None
                                 for row in self.state["measurements"])
                    self.save(new_native_point_reviews=len(self.state["measurements"]),
                              new_native_objective_observations=finite)
                self.save("finite_block_complete", stop_reason="registered_two_waves_measured_and_reviewed")
                return 0
            except Exception as exc:
                self.save("needs_cause_review", error=safe_message(exc))
                return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run", action="store_true")
    action.add_argument("--resume", action="store_true")
    action.add_argument("--inspect", action="store_true")
    action.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        state = read(managed(args.output) / "recurrence_loop.json")
        print(json.dumps({k: state.get(k) for k in ("status", "stage", "updated_at", "pid", "new_native_objective_observations")}))
    elif args.inspect:
        reg = registration(args.registration)
        print(json.dumps(dict(status="registered_finite_loop_verified", maximum_waves=2,
                              requests_per_task_per_wave=3, output=str(managed(args.output)),
                              source_files=len(reg["source_sha256"]), new_submissions=0)))
    else:
        raise SystemExit(Loop(args.registration, args.output).run())


if __name__ == "__main__":
    main()
