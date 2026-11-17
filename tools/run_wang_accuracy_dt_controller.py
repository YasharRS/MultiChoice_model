"""Advance the authorized two-task 500 ms Wang study from its exact GPU outputs."""

from argparse import ArgumentParser
from pathlib import Path
import json
import os
import subprocess
import time

from tools import kaggle_parallel_vision as kaggle
from tools.deploy_wang_accuracy_dt import checked, exact_version, observe, submit
from tools.watch_continuous_wang_hosted import bind, read, require
from tools.watch_wang_accuracy_dt import review


REPO = Path(__file__).resolve().parents[1]
WORK = REPO.parent / "work"
VISION = WORK / "vision_runtime/Scripts/python.exe"
BAYES = WORK / "goal33_ax_runtime/Scripts/python.exe"


def numeric(module, options, out, *, python=VISION, timeout=900):
    command = [str(python), "-m", f"tools.{module}", *map(str, options)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    with out.open("a", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True,
                                encoding="utf-8", timeout=timeout)
        log.write(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f"{module} returned {result.returncode}; details in {out}")
    return result.stdout.strip().splitlines()[-1]


def save_read(path, content):
    kaggle.write_json(path, content)
    return bind(path)


def first_result(reference_state, path):
    row = read(reference_state).get("records", {}).get(str(path), {}) if reference_state.is_file() else {}
    return row


def readiness(state):
    if state["status"] not in kaggle.TERMINAL:
        return "observing"
    if not state["backup_complete"]:
        if (state["status"] == "CANCEL_ACKNOWLEDGED" and state.get("inventory_status") == "no_outputs"
                and state.get("available_files") == state.get("downloaded_files") == 0
                and state.get("published_stage_result") is False and state.get("backup_error") is None
                and state.get("checked_at") and state.get("ref")
                and type(state.get("version")) is int and state["version"] >= 1):
            # The backup layer deliberately leaves backup_complete false for an empty inventory.
            # Only a successful exact-version listing from this terminal check establishes emptiness.
            try:
                inventory = read(state["inventory"])
            except (KeyError, OSError, ValueError):
                return "observing"
            timestamp = "terminal_status_checked_at" if state["version"] == 1 else "checked_at"
            if (inventory.get("listing_source") == "exact_version_session_outputs"
                    and inventory.get(timestamp) == state["checked_at"]
                    and inventory.get("ref") == state["ref"] and inventory.get("version_number") == state["version"]
                    and inventory.get("session_status") == state["status"] and inventory.get("status") == "no_outputs"
                    and inventory.get("listing_stale") is False and inventory.get("errors") == []
                    and inventory.get("files") == [] and inventory.get("currently_published_files") == 0):
                return "terminal_failure_preserved"
        return "observing"
    if state["status"] == "COMPLETE" and state["published_stage_result"]:
        return "native_stage_complete"
    return "terminal_partial_preserved" if state["status"] == "COMPLETE" else "terminal_failure_preserved"


def promotion_lock(decision, state, work, preflight, task):
    pin = state.get("final_lock")
    if pin:
        checked(pin)
        return pin
    marker = checked(decision["train_lock"])
    path = work / "final_choice_lock.json"
    args = ["--task", task, "--preflight", preflight, "--plan", marker["plan"]["path"],
            "--target", decision["stage_targets"]["140"]["path"], "--output", path]
    if not path.is_file():
        if marker["selection"] is None:
            mode = "freeze-reference"
            args += ["--reference", marker["reference"]["path"]]
        else:
            mode = "freeze"
            measurement = save_read(work / "selected_train_R3.json", marker["selection"])
            args += ["--measurement", measurement["path"]]
        numeric("finalize_wang_accuracy_dt_held", [mode, *args], work / "held_review.log")
    return bind(path)


def dispatch(preflight, task, root, step, decision, previous_reviews, input_route=None):
    allocation = decision["dispatch"]
    trial_path = step / "requested_gpu_trials.json"
    if not trial_path.is_file():
        save_read(trial_path, allocation["trials"])
    else:
        require(read(trial_path) == allocation["trials"], "Saved GPU trial requests changed")
    args = ["prepare", "--preflight", preflight, "--task", task, "--root", root,
            "--phase", allocation["phase"], "--trials", trial_path,
            "--cache-reviews", *[pin["path"] for pin in previous_reviews]]
    if input_route:
        checked(input_route)
        args.extend(("--input-route", input_route["path"]))
    deployed = numeric("deploy_wang_accuracy_dt", args, step / "prepare_gpu.log")
    return Path(deployed)


def attach_adopted(root, task, state, deployment):
    pin = bind(deployment)
    doc = checked(pin)
    version = exact_version(doc)
    require(version > 1 and doc["task"] == task and Path(pin["path"]).is_relative_to(root),
            "Adoption must bind an exact version under the controller's own run root")
    history = state.setdefault("adopted_versions", [])
    if pin in [row["replacement"] for row in history]:
        return
    prior = bind(state["current"])
    previous = checked(prior)
    original = previous.get("adopted_from", prior)
    prior_version = exact_version(previous)
    prior_status = doc["official_attestation"]["earlier_statuses"].get(str(prior_version))
    require(doc["adopted_from"] == original and prior_version < version
            and state.get("pending_decision") and prior_status in kaggle.TERMINAL,
            "Adoption must target the pending trial and supersede only a terminal version")
    observed = read(Path(deployment).parent / "watch.json")
    require(observed["version"] == version and observed["ref"] == doc["job"]["kernel_slug"]
            and (observed["status"] not in kaggle.TERMINAL
                 or (observed["status"] == "COMPLETE" and observed["published_stage_result"])),
            "A partial or failed saved snapshot cannot replace the pending trial")
    history.append(dict(previous=prior, replacement=pin, previous_inventory=state.get("latest_backup")))
    state.update(current=pin["path"], remote=observed["status"], state="observing", error=None)


def episode(reference_state, ref, path, state):
    ref = Path(ref).resolve()
    doc = checked(bind(ref))
    task, preflight = doc["task"], Path(doc["preflight"]["path"])
    previous = state["verified"]
    if not previous:
        observed = first_result(reference_state, ref)
        stage = observed.get("state")
        if stage != "verified":
            state.update(state=stage or "awaiting_reference", remote=observed.get("status"))
            return
        previous.append(observed["review"])
        state.update(state="reference_verified", remote=None)
        save_read(path / "state.json", state)
    if state.get("current"):
        current = Path(state["current"])
        exact = checked(bind(current))
        if exact["status"] not in {"exact_private_v1", "exact_private_manual_version"}:
            state["state"] = "submitting_or_reconciling_exact_request"
            try:
                result = submit(current)
            except Exception as exc:
                state.update(state="submission_reconciliation_required", error=kaggle.error_info(exc))
                return
            state.update(remote=result["submission"]["status"], error=None)
            return
        observed = observe(current)
        state.update(state=readiness(observed), remote=observed["status"], gpu_samples=observed["gpu_samples"],
                     latest_backup=observed["inventory"], error=observed.get("backup_error"))
        if state["state"] != "native_stage_complete":
            return
        state["verified"].append(review(current, observed, VISION))
        state.update(current=None, state="native_stage_verified", remote=None, pending_decision=None)
        save_read(path / "state.json", state)

    if state.get("pending_decision"):
        step = Path(state["pending_decision"])
        decision = read(step / "next.json")
    else:
        index = len(state["decisions"]) + 1
        step = path / f"step_{index:02d}"
        if not (step / "next.json").is_file():
            args = ["--preflight", preflight, "--deployment", ref, "--output", step,
                    "--reviews", *[pin["path"] for pin in previous]]
            if state["decisions"]:
                args.extend(["--past-decisions", *[pin["path"] for pin in state["decisions"]]])
            numeric("advance_wang_accuracy_dt", args, path / "advance.log", python=BAYES)
        pin = bind(step / "next.json")
        decision = checked(pin)
        state["decisions"].append(pin)
        state.update(pending_decision=str(step), state=decision["action"])
        save_read(path / "state.json", state)

    if decision["action"] in {"measure_locked_R10", "verify_locked_R10_and_held"}:
        state["final_lock"] = promotion_lock(decision, state, path, preflight, task)
        save_read(path / "state.json", state)
    if decision["action"] == "verify_locked_R10_and_held":
        banks = decision["final_banks"]
        baseline, selected = banks[0], banks[-1]
        raw = numeric("finalize_wang_accuracy_dt_held",
            ["evaluate", "--lock", state["final_lock"]["path"], "--reference", baseline["path"],
             "--candidate", selected["path"], "--output", path / "held"], path / "held_review.log",
             timeout=1500)
        state["final"] = json.loads(raw)
        state["state"] = checked(state["final"])["status"]
        return
    if decision["dispatch"]:
        state["current"] = str(dispatch(preflight, task, path.parent.parent, step, decision, previous,
                                        state.get("input_route")))
        state.update(state="prepared_next_exact_notebook", previous_action=decision["action"])
        return
    state["state"] = decision["action"]


CONTINUE = frozenset({
    "awaiting_reference", "observing", "reference_verified", "submitting_or_reconciling_exact_request",
    "prepared_next_exact_notebook", "native_stage_complete", "native_stage_verified",
    "submission_reconciliation_required", "waiting_for_status",
})


def run(root, reference_state, references, interval, adopted=()):
    root = Path(root).resolve()
    references = [Path(x).resolve() for x in references]
    require(len(references) == 2 and {checked(bind(r))["task"] for r in references} == {"3class", "4class"}
            and interval >= 30 and VISION.is_file() and BAYES.is_file(),
            "Use the two task-bound exact references and local numerical environments")
    adopted_by_task = {checked(bind(path))["task"]: Path(path).resolve() for path in adopted}
    require(len(adopted_by_task) == len(adopted), "Use at most one replacement version per task")
    monitor_path = root / "fit_controller.json"
    with kaggle.state_lock(monitor_path):
        while True:
            states = {}
            for ref in references:
                task = checked(bind(ref))["task"]
                work = root / "controller_stages" / task
                work.mkdir(parents=True, exist_ok=True)
                statefile = work / "state.json"
                state = read(statefile) if statefile.is_file() else dict(task=task, reference=bind(ref),
                              state="awaiting_reference", verified=[], decisions=[], current=None, pending_decision=None)
                require(state["reference"] == bind(ref), "Existing optimizer stage belongs to another reference")
                if task in adopted_by_task:
                    attach_adopted(root, task, state, adopted_by_task[task])
                    save_read(statefile, state)
                before = (state["state"], state.get("remote"), state.get("current"))
                if state["state"] in CONTINUE:
                    try:
                        episode(reference_state, ref, work, state)
                    except Exception as exc:
                        error = kaggle.error_info(exc)
                        if error.get("http") == 429:
                            state.update(state="waiting_for_status", error=error)
                        else:
                            state.update(state="technical_review_required", error=error)
                after = (state["state"], state.get("remote"), state.get("current"))
                if before != after:
                    print(json.dumps({"task": task, "status": after[0], "remote": after[1], "current": after[2]}), flush=True)
                states[task] = save_read(statefile, state)
            kaggle.write_json(monitor_path, dict(schema="wang_accuracy_dt_live_controller_v1", pid=os.getpid(),
                                                checked_at=kaggle.now(), tasks=states))
            if all(checked(pin)["state"] not in CONTINUE for pin in states.values()):
                return 0 if all(checked(pin)["state"] == "held_wang_fit_accepted" for pin in states.values()) else 1
            time.sleep(interval)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference-state", type=Path, required=True)
    parser.add_argument("--references", type=Path, nargs=2, required=True)
    parser.add_argument("--interval", type=int, default=45)
    parser.add_argument("--adopted", type=Path, nargs="*", default=())
    args = parser.parse_args()
    raise SystemExit(run(args.root, args.reference_state, args.references, args.interval, args.adopted))


if __name__ == "__main__":
    main()
