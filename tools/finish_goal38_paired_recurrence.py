"""Collect and score a complete Goal 38 paired recurrence batch with frozen TRAIN locks."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import sys

from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import GOAL_WORK, checked, require


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("3class", "4class")


def readiness(registration):
    spec = read(checked(registration))
    preparation = read(checked(spec["preparation"]))
    manifest = read(checked(preparation["jobs_manifest"]))
    work = Path(spec["preparation"]["path"]).parent
    state = read(work / "deployment.json")
    require(state["run_id"] == manifest["run_id"] == spec["run_id"] and len(manifest["jobs"]) == 6,
            "Exact six-job recurrence deployment required")
    frozen = work / "terminal_deployment_01.json"
    selected = read(frozen) if frozen.exists() else state
    rows = []
    for job in manifest["jobs"]:
        name = job["job"]
        entry = selected["jobs"][name]
        require(entry["ref"] == job["kernel_slug"] and entry["version_number"] == 1,
                "Paired recurrence versions differ")
        inventory = work / "artifact_inventory" / (name + ".json")
        archive = read(inventory) if inventory.exists() else {}
        rows.append(dict(job=name, account=job["account"], ref=job["kernel_slug"], status=entry["status"],
                         backed_up=archive.get("backup_complete") is True))
    ready = frozen.exists() and all(row["status"] == "COMPLETE" and row["backed_up"] for row in rows)
    return dict(ready=ready, rows=rows, work=work, jobs=checked(preparation["jobs_manifest"]))


def finish(registration, output):
    output = output.resolve()
    require(output.is_relative_to(GOAL_WORK.resolve()) and output.parent.is_dir() and not output.exists(),
            "Choose a fresh output under the Goal 38 fitting work directory")
    state = readiness(registration)
    if not state["ready"]:
        print(json.dumps({"status": "waiting_for_exact_terminal_backups", "jobs": state["rows"]}))
        return 3

    with state_lock(output):
        output.mkdir()
        logdir = output / "logs"
        logdir.mkdir()

        def invoke(stage, module, *args):
            logfile = logdir / (stage + ".log")
            command = [sys.executable, "-u", "-m", module, *map(str, args)]
            with logfile.open("x", encoding="utf-8") as stream:
                result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
            require(result.returncode == 0, f"{stage} failed, see {logfile}")
            print(stage, flush=True)

        bank = output / "native"
        invoke("native_collection", "tools.collect_goal38_paired_recurrence",
               "--jobs", state["jobs"], "--work", state["work"], "--output", bank)
        native = bind(bank / "comparison.json")
        runtime = output / "runtime_review.json"
        invoke("independent_runtime_review", "tools.review_goal38_paired_recurrence_runtime",
               "--registration", registration["path"], "--bank", native["path"], "--output", runtime)
        runtime_ref = bind(runtime)
        native_args = ("--registration", registration["path"], "--registration-sha256", registration["sha256"])
        primary = "tools.score_goal38_paired_recurrence_choice"
        secondary = "tools.fit_goal38_paired_recurrence_observers"
        choice_lock = output / "choice_TRAIN_lock.json"
        invoke("choice_TRAIN", primary, "prepare", *native_args, "--bank", native["path"],
               "--bank-sha256", native["sha256"], "--output", choice_lock)

        def train_observer(task):
            task_dir = output / task
            invoke(task + "_observer_TRAIN", secondary, "fit", *native_args, "--native-proof", native["path"],
                   "--native-sha256", native["sha256"], "--task", task, "--output-dir", task_dir)
            return task, bind(task_dir / "TRAIN_lock.json")

        with ThreadPoolExecutor(max_workers=2) as pool:
            observation = dict(pool.map(train_observer, TASKS))
        choices = bind(choice_lock)
        locks = dict(choice=choices, observers=observation)
        freeze = output / "TRAIN_frozen.json"
        write_json(freeze, dict(schema="goal38_paired_recurrence_all_TRAIN_locks_v1",
                                recorded_at=now(), registration=registration, native_bank=native,
                                runtime=runtime_ref, locks=locks, held_outcomes_read=False))
        held_choice = output / "choice_held.json"
        invoke("choice_held", primary, "score", "--TRAIN-lock", choices["path"],
               "--TRAIN-lock-sha256", choices["sha256"], "--output", held_choice)

        def score_observer(item):
            task, ref = item
            held = output / (task + "_observers_held.json")
            invoke(task + "_observer_held", secondary, "evaluate", "--TRAIN-lock", ref["path"],
                   "--TRAIN-sha256", ref["sha256"], "--output", held)
            return task, bind(held)

        with ThreadPoolExecutor(max_workers=2) as pool:
            held_observers = dict(pool.map(score_observer, observation.items()))
        uncertainty = output / "choice_uncertainty.json"
        held_choice_ref = bind(held_choice)
        invoke("choice_uncertainty", "tools.uncertainty_goal38_paired_recurrence_choice",
               "--held", held_choice_ref["path"], "--held-sha256", held_choice_ref["sha256"], "--output", uncertainty)
        continuous = output / "continuous_uncertainty.json"
        invoke("continuous_uncertainty", "tools.uncertainty_goal38_paired_recurrence_observers",
               "--review-directory", output, "--output", continuous)
        result = dict(schema="goal38_paired_recurrence_full_review_v1", status="paired_R3_endpoints_reported",
                      registration=registration, TRAIN_freeze=bind(freeze), choice=bind(held_choice),
                      observers=held_observers, choice_uncertainty=bind(uncertainty), continuous_uncertainty=bind(continuous),
                      final_R10=False, human_fit_accepted=False, goal_complete=False, recorded_at=now())
        write_json(output / "comparison.json", result)
    return 0


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", required=True, type=Path)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raise SystemExit(finish(dict(path=str(args.registration.resolve()), sha256=args.registration_sha256), args.output))
