"""Ingest the verified twelve-arm Goal 36 joint TRAIN screen into fresh Ax snapshots."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.column_joint_ax import GUARDS

import numpy as np

from behavioral.pilot.common import fingerprint
from behavioral.research.column_joint import BACKEND, order
from behavioral.research.goal32_native_objective import bind, bound, choice_gate, joint_from_raw, read
from tools.kaggle_parallel_vision import write_json

BASE = ROOT.parent / "work/coupled_column_wang_20261106"
EXECUTION = ROOT / "research/GOAL36_EXECUTION_20261110.json"
ORIGINAL = {
    "3class": "4fe225e391966976b8d9c160747fe96935df3b2fd1c595d7a39589e7facb2560",
    "4class": "c92762885c6d3a85a2073a77df883f4f267bbf7f34f58de07896bffaf258c21f",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique_rows(rows, field):
    by_key = {row[field]: row for row in rows}
    require(len(by_key) == len(rows), f"Duplicate {field}")
    return by_key


def reservations(task):
    path = BASE / "optimizer" / task / "state.json"
    spec = dict(path=str(path.resolve()), sha256=ORIGINAL[task])
    state = bound(spec)
    require(state["schema"] == "native_precontrast_column_joint_Ax_v1"
            and state["task"] == task and state["context"] == "source_0"
            and state["noise_policy"] == "unknown_R1_SEM_is_None_not_zero"
            and Path(state["contract"]).resolve() == (BASE / "registration.json").resolve(),
            "The original reserved R1 snapshot is required")
    rows = unique_rows(state["records"], "evaluation_key")
    require(len(rows) == 6 and {r["trial_index"] for r in rows.values()} == set(range(6)),
            "Expected six reserved Sobol trials per task")
    for key, row in rows.items():
        require(row["status"] == "pending" and row["method"] == "Ax_Sobol_native_initialization"
                and key == fingerprint(dict(task=task, context="source_0",
                                            point=row["parameters"], contract=state["contract"])),
                "Original reserved evaluation identity differs")
    return state, spec, rows


def check_bank(screen, registration):
    bank = bound(screen["native_bank"])
    require(bank["schema"] == "verified_precontrast_column_joint_ownTRAIN_R1_v1"
            and bank["status"] == "verified" and bank["held_human_outcomes_read"] is False
            and bank["protocol"] == registration["protocol"] and bank["native_data_paths"] == 2100
            and bank["collector"] == bind(ROOT / "tools/collect_column_joint_native.py"),
            "Full independent twelve-arm R1 bank required")
    manifest = bound(bank["jobs_manifest"])
    deployment = bound(bank["terminal_state"])
    official = bound(bank["official_submission"])
    design = bound(bank["design"])
    require(re.fullmatch(r"column-joint-\d{8}t\d{6}z", manifest["run_id"])
            and deployment["run_id"] == design["run_id"] == manifest["run_id"]
            and manifest["native_measurement_design"] == bank["design"]
            and official["status"] == "verified"
            and official["jobs_manifest_sha256"] == bank["jobs_manifest"]["sha256"],
            "The joint wave needs its exact submitted and registered plan")
    jobs = unique_rows(manifest["jobs"], "job")
    proofs = unique_rows(bank["jobs"], "job")
    server = unique_rows(official["jobs"], "ref")
    require(len(jobs) == 6 and len(server) == 6
            and set(jobs) == set(proofs) == set(deployment["jobs"]) == set(design["jobs"]),
            "All six independently verified joint jobs must be accounted for")
    requests = {task: {} for task in ORIGINAL}
    for name, job in jobs.items():
        task, = job["tasks"]
        saved = deployment["jobs"][name]
        exact = server[job["kernel_slug"]]
        inventory = bound(proofs[name]["inventory"])
        require(job["operation"] == "actual_native_Ax_evaluation"
                and job["native_execution"] == BACKEND and job["human_data_uploaded"] is False
                and proofs[name]["status"] == "verified"
                and saved["status"] == "COMPLETE"
                and saved["version_number"] == exact["version"] == job["expected_version_number"] == 1
                and exact["is_private"] is True and exact["enable_gpu"] is True
                and saved["ref"] == inventory["ref"] == job["kernel_slug"]
                and saved["source_fingerprint"] == exact["source_fingerprint"]
                and inventory["backup_complete"] is True and inventory["session_status"] == "COMPLETE"
                and inventory["version_number"] == 1 and not inventory.get("listing_stale")
                and design["jobs"][name]["point_requests"] == job["column_joint_requests"]
                and len(job["column_joint_requests"]) == 2,
                "A control, unverified job, or incomplete archive cannot enter the joint history")
        for row in job["column_joint_requests"]:
            key = row["evaluation_key"]
            require(key not in requests[task] and type(row["trial_index"]) is int
                    and row.get("eligible_for_Ax_tell", True) is True,
                    "Only unique originally reserved requests are allowed")
            requests[task][key] = (name, row)
    return bank, requests


def verified_fit(folder, fit, task, margins, choice_metrics):
    require(fit["status"] == "independently_replayed_TRAIN_calibration"
            and fit["primary_confidence"] == {"3class": "M1", "4class": "parametric"}[task]
            and fit["result"] == bind(folder / "TRAIN_result.json")
            and read(folder / "independent_replay.json") == fit,
            "Expected the task's original observer and independently replayed artifacts")
    raw = fit["objective"]["raw"]
    expected = joint_from_raw(raw, margins)
    require(expected["status"] == "valid_complete_means" and fit["objective"] == expected
            and all(math.isclose(raw[name], choice_metrics[name], rel_tol=0, abs_tol=1e-10)
                    for name in ("choice_jsd", "accuracy_mae")),
            "Objective must be the original J on the same verified choice endpoints")
    return expected["total"]


def observations(task, rows, native, screen_task, observer, observer_dir, margins):
    native = unique_rows(native, "evaluation_key")
    screened = unique_rows([r for r in screen_task["candidates"] if not r["reused_cache"]], "evaluation_key")
    require(set(rows) == set(native) == set(screened), "Every reserved joint arm needs real verified R1 rows")
    fits = unique_rows(observer.get("candidates", []), "evaluation_key")
    eligible = {key for key, row in screened.items() if row["eligible_for_matched_observer_fit"]}
    status = observer["status"]
    if status == "TRAIN_calibrations_reviewed":
        require(bool(eligible) and set(fits) == eligible, "Qualified observer records are incomplete")
        verified_fit(observer_dir / "reference", observer["reference"], task,
                     margins, screen_task["reference"]["metrics"])
    else:
        require(not fits and ((status == "no_new_choice_qualified_candidate" and not eligible)
                              or (status == "invalid_reference_fit" and bool(eligible) and observer["reason"])),
                "Cannot treat an unfinished observer stage as a screened result")
    reference = screen_task["reference"]["metrics"]
    require(set(reference) == set(GUARDS), "Original reference guard support required")
    output = {}
    for key, record in rows.items():
        item, candidate = screened[key], native[key]
        n = 50 * int(task[0])
        require(candidate["context"] == "source_0" and candidate["native_repeats_per_image"] == 1
                and candidate["native_paths"] == n and screen_task["images"] == n
                and type(candidate["readout_eligible"]) is bool
                and screen_task["native_repeats"] == 1 and len(set(candidate["image_indices"])) == n
                and candidate["candidate"] == item["candidate"] == "cj-" + key[:14]
                and record["parameters"] == candidate["parameters"] == item["parameters"]
                and item["endpoint"] == dict(path=candidate["endpoint_path"], sha256=candidate["endpoint_sha256"])
                and item["endpoint"] == bind(candidate["endpoint_path"]),
                "R1 candidate, endpoint hash, or paired TRAIN support differs")
        gate = choice_gate(item["metrics"], reference, candidate["readout_eligible"])
        deltas = {name: item["metrics"][name] - reference[name] for name in GUARDS}
        choice_reduction = 0.5 * (-deltas["choice_jsd"] / margins["choice_jsd"]
                                  - deltas["accuracy_mae"] / margins["accuracy"])
        qualifies = gate["eligible"] and choice_reduction > 1e-12
        require(item["original_choice_gate"] == gate and item["constraint_deltas"] == deltas
                and math.isclose(item["choice_component_reduction"], choice_reduction, rel_tol=0, abs_tol=1e-12)
                and item["eligible_for_matched_observer_fit"] == qualifies,
                "Original matched choice eligibility or signed constraint deltas changed")
        reason = ("readout_control_not_eligible" if not gate["controls_eligible"] else
                  "choice_guard_failed" if not gate["eligible"] else "no_ownTRAIN_choice_gain")
        observation = dict(data=deltas, mode="choice_only", reason=reason,
                           endpoint=item["endpoint"], objective=None)
        if qualifies and key not in fits:
            observation["reason"] = "invalid_reference_fit"
        if key in fits:
            fit = fits[key]
            require(qualifies and fit["candidate"] == item["candidate"]
                    and fit["actual_native_objective"] is True and fit["held_human_outcomes_read"] is False,
                    "Observer proof is unrelated to the qualifying TRAIN arm")
            if fit["status"] == "valid":
                folder = observer_dir / key
                total = verified_fit(folder, fit["objective"], task, margins, item["metrics"])
                objective = folder / "objective.json"
                require(read(objective) == fit and fit["J_reg"] == total and fit["constraint_deltas"] == deltas,
                        "No objective penalty, imputation, or constraint change is registered")
                observation.update(data=dict(J=total, **deltas), mode="measured",
                                   reason="verified_complete_objective", objective=bind(objective))
            else:
                require(fit["status"] == "invalid_objective" and fit["reason"] and "J_reg" not in fit,
                        "Failed observer fits cannot carry a score")
                observation["reason"] = "invalid_observer_fit"
        output[key] = observation
    return output


def restore_exact_client(state):
    """Restore exact ledger floats after Ax's DataFrame JSON roundoff."""
    from ax.core.data_utils import DataLoaderConfig, extract_experiment_data
    from ax.service.ax_client import AxClient

    client = AxClient.from_json_snapshot(json.loads(json.dumps(state["ax_snapshot"])), verbose_logging=False)
    serialized = client.experiment.lookup_data().df
    terminal = {"measured": "COMPLETED", "choice_only": "EARLY_STOPPED"}
    for row in state["records"]:
        index = row["trial_index"]
        trial = client.experiment.trials[index]
        if row["status"] not in terminal:
            continue
        raw = row["data"]
        subset = serialized[serialized.trial_index == index]
        measured = dict(zip(subset.metric_name, subset["mean"]))
        require(trial.status.name == terminal[row["status"]] and trial.arm.parameters == row["parameters"]
                and len(subset) == len(raw) and set(measured) == set(raw)
                and all(math.isclose(measured[name], value, rel_tol=0, abs_tol=5.01e-11)
                        for name, value in raw.items()) and bool(subset["sem"].isna().all()),
                "Ax serialization changed a trial's status, measured support or unknown SEM")
        trial.update_trial_data(raw_data={name: (value, None) for name, value in raw.items()})
    loaded = extract_experiment_data(client.experiment, DataLoaderConfig()).observation_data
    for row in state["records"]:
        if row["status"] in terminal:
            model_rows = loaded.xs(row["trial_index"], level="trial_index")
            require(len(model_rows) == 1 and model_rows["mean"].iloc[0].dropna().to_dict() == row["data"],
                    "The BoTorch model must see only exact measured values, with absent J still absent")
    return client


def attach(state, observations, inputs):
    """Attach a complete verified screen in memory and retain only measured values."""
    from ax.service.ax_client import AxClient

    client = AxClient.from_json_snapshot(state["ax_snapshot"], verbose_logging=False)
    for row in state["records"]:
        index = row["trial_index"]
        observed = observations[row["evaluation_key"]]
        trial = client.experiment.trials[index]
        require(trial.status.name == "RUNNING" and trial.arm.parameters == row["parameters"],
                "Ax arm identity changed since reservation")
        data = observed["data"]
        require(observed["mode"] in ("measured", "choice_only")
                and set(data) == set(GUARDS) | ({"J"} if observed["mode"] == "measured" else set())
                and all(math.isfinite(value) for value in data.values()),
                "Incomplete guards or fabricated objective")
        raw_data = {name: (float(value), None) for name, value in data.items()}
        if observed["mode"] == "measured":
            client.complete_trial(index, raw_data=raw_data)
        else:
            client.update_running_trial_with_intermediate_data(index, raw_data=raw_data)
            client.stop_trial_early(index)
        objective = observed["objective"]
        row.update(status=observed["mode"], data=data, measurement=objective["path"] if objective else None,
                   measurement_provenance=dict(inputs, endpoint=observed["endpoint"], objective=objective,
                                               reason=observed["reason"]))
    state["ax_snapshot"] = client.to_json_snapshot()
    restore_exact_client(state)
    points = [row for row in state["records"] if row["status"] == "measured"]
    coordinates = np.array([[row["parameters"][name] for name in order(int(state["task"][0]))] for row in points])
    rank = int(np.linalg.matrix_rank(coordinates - coordinates[0])) if len(points) > 1 else 0
    feasible = sum(all(row["data"][name] <= 0 for name in GUARDS) for row in points)
    return dict(complete_objectives=len(points), guard_only=len(state["records"]) - len(points),
                full_objective_affine_rank=rank, strict_constraint_feasible_complete_objectives=feasible,
                qLogNEI_input_ready=rank == int(state["task"][0]) + 1 and feasible > 0)


def ingest(screen_path, observer_path, output):
    require(not output.exists(), "Use a fresh output directory. Keep the original optimizer states untouched")
    screen, observer = read(screen_path), read(observer_path)
    inputs = dict(choice_screen=bind(screen_path), observer_review=bind(observer_path), native_bank=screen["native_bank"])
    require(screen["schema"] == "goal36_native_choice_screen_result_v1"
            and screen["status"] == "verified_TRAIN_choice_screen" and screen["context"] == "source_0"
            and screen["held_human_outcomes_read"] is False
            and observer["schema"] == "goal36_matched_TRAIN_observers_v1"
            and observer["status"] == "terminal_TRAIN_calibration_review"
            and observer["held_human_outcomes_read"] is False
            and observer["native_bank"] == inputs["native_bank"] and observer["choice_screen"] == inputs["choice_screen"]
            and set(screen["tasks"]) == set(observer["tasks"]) == set(ORIGINAL)
            and screen["registration"] == read(EXECUTION)["cached_choice_screen"]["registration"],
            "Use the original Goal 36 TRAIN registration and its bound terminal observer review")
    registration = bound(screen["registration"])
    protocol = bound(registration["protocol"])
    bank, requests = check_bank(screen, registration)
    snapshots, report = {}, {}
    for task in ORIGINAL:
        state, spec, reserved = reservations(task)
        require({key: row for key, (_, row) in requests[task].items()} == reserved,
                "The joint run changed the original reserved Sobol arms")
        native = [row for row in bank["candidates"] if row["task"] == task]
        require(all(row["job"] == requests[task][row["evaluation_key"]][0] for row in native),
                "Native endpoints belong to a different trial job")
        fold = protocol["tasks"][task]["folds"]["source"][0]
        values = observations(task, reserved, native, screen["tasks"][task], observer["tasks"][task],
                              observer_path.parent / task, fold["human_human_margins"])
        report[task] = dict(reservation=spec, **attach(state, values, inputs))
        snapshots[task] = state
    require(len(bank["candidates"]) == 12, "No additional native arms are allowed")
    output.mkdir(parents=True, exist_ok=False)
    for task, state in snapshots.items():
        path = output / task / "state.json"
        write_json(path, state)
        report[task]["snapshot"] = bind(path)
    result = dict(schema="goal36_verified_joint_Ax_ingestion_v1", inputs=inputs, tasks=report,
                  original_snapshots_modified=False, new_ax_requests=0,
                  required_Ax_loader="tools.ingest_goal36_joint_ax.restore_exact_client",
                  J_observed_only_after_registered_choice_gate=True,
                  held_human_outcomes_read=False, goal_complete=False)
    write_json(output / "receipt.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("screen", "observer", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = ingest(args.screen.resolve(), args.observer.resolve(), args.output.resolve())
    print(json.dumps(result["tasks"]))
