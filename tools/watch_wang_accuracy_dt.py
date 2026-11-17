"""Run one local observer for exact native Wang stage backups and independent review."""

from argparse import ArgumentParser
from pathlib import Path
import json
import os
import subprocess
import time

from tools import kaggle_parallel_vision as kaggle
from tools.deploy_wang_accuracy_dt import checked, observe
from tools.watch_continuous_wang_hosted import bind, read, require


ROOT = Path(__file__).resolve().parents[1]


def review(deployment, state, python):
    doc = checked(bind(deployment))
    destination = deployment.parent / "verified_01"
    if (destination / "review.json").is_file():
        final = read(destination / "review.json")
        require(final["requests"] == bind(deployment) and final["inventory"] == bind(state["inventory"]),
                "The independent result or retained inventory changed")
        return bind(destination / "review.json")
    require(not destination.exists(), "A previous verification attempt must be preserved before a repair")
    command = [str(python), "-m", "tools.review_wang_accuracy_dt_native",
               "--preflight", doc["preflight"]["path"], "--task", doc["task"],
               "--archive-root", str(deployment.parent), "--requests", str(deployment),
               "--inventory", state["inventory"], "--output", str(destination)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    with (deployment.parent / "independent_review.log").open("ab") as log:
        subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
    return bind(destination / "review.json")


def monitor(paths, controller, python, interval):
    paths = tuple(Path(path).resolve() for path in paths)
    require(paths and len(paths) == len(set(paths)) and interval >= 30, "Require exact distinct notebook manifests")
    controller = Path(controller).resolve()
    with kaggle.state_lock(controller):
        prior = read(controller) if controller.is_file() else {}
        bindings = [bind(path) for path in paths]
        require(not prior or prior["deployments"] == bindings, "Observer previously bound to other exact notebooks")
        records = dict(prior.get("records", {}))
        last_signals = {}
        finished = {"verified", "technical_review_required", "terminal_failure_preserved", "terminal_partial_preserved"}
        while True:
            for path in paths:
                doc = checked(bind(path))
                task = doc["task"]
                old = records.get(str(path), {})
                if old.get("state") in finished:
                    continue
                try:
                    state = observe(path)
                except Exception as exc:
                    records[str(path)] = dict(state="waiting_for_status", error=kaggle.error_info(exc), **{
                        "ref": doc["job"]["kernel_slug"], "checked_at": kaggle.now()})
                    continue
                row = dict(state="observing", **state)
                terminal = state["status"] in kaggle.TERMINAL
                if terminal and state["backup_complete"]:
                    if state["status"] == "COMPLETE" and state["published_stage_result"]:
                        try:
                            row.update(state="verified", review=review(path, state, python))
                        except Exception as exc:
                            row.update(state="technical_review_required", review_error=kaggle.error_info(exc))
                    elif state["status"] == "COMPLETE":
                        row["state"] = "terminal_partial_preserved"
                    else:
                        row["state"] = "terminal_failure_preserved"
                records[str(path)] = row
                sample = row.get("gpu_samples", [])
                signal = (row["state"], row["status"], row["available_files"], row["backup_complete"], bool(sample))
                if last_signals.get(task) != signal:
                    print(json.dumps(dict(task=task, **row)), flush=True)
                    last_signals[task] = signal
                kaggle.write_json(controller, dict(schema="wang500_native_observer_v1", pid=os.getpid(),
                    deployments=bindings, checked_at=kaggle.now(), records=records))
            if len(records) == len(paths) and all(row["state"] in finished for row in records.values()):
                return 0 if all(row["state"] == "verified" for row in records.values()) else 1
            kaggle.write_json(controller, dict(schema="wang500_native_observer_v1", pid=os.getpid(),
                deployments=bindings, checked_at=kaggle.now(), records=records))
            time.sleep(interval)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--deployments", type=Path, nargs="+", required=True)
    p.add_argument("--controller", type=Path, required=True)
    p.add_argument("--numerical-python", type=Path,
                   default=ROOT.parent / "work/vision_runtime/Scripts/python.exe")
    p.add_argument("--interval", type=int, default=45)
    args = p.parse_args()
    raise SystemExit(monitor(args.deployments, args.controller, args.numerical_python.resolve(strict=True), args.interval))


if __name__ == "__main__":
    main()
