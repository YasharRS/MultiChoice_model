"""Review measured Wang search progress from a single local controller snapshot."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from tools import control_final_wang_feedback as feedback
from tools.propose_final_wang_fit import (
    CHOICE_GUARDS, GUARD_TOLERANCE, SCHEMA, TASKS, checked, circuit, measurement_circuit, require, save,
)


CONTROLLER_SCHEMA = "continuous_wang_controller_v1"
REVIEW_SCHEMA = "continuous_wang_measured_progress_review_v1"
TASK_OBSERVATIONS = {"3class": 10800, "4class": 14400}
TASK_STIMULI = {"3class": 540, "4class": 720}
ENDPOINTS = {"choice_jsd": "choice_jsd", "accuracy_mae": "accuracy",
             "DT_mean_mae_s": "DT", "C_mean_mae": "C"}
WINDOW = 3
NUM_WINDOWS = 2
NOMINAL_FAILURE_REVIEW = 4
CONFIRMATION_ACTIVE = {
    "waiting_for_R3", "waiting_for_R3_capacity", "waiting_for_R3_verification",
    "waiting_for_R10", "waiting_for_R10_capacity", "waiting_for_R10_verification",
    "R3_ready_for_R10", "R1_nomination_available",
}
FEEDBACK_UNCONFIRMED = {"requires_confirmation_review", "requires_exact_confirmation_reconciliation"}
LOCALIZATION = {
    "3class": "Compare early Cow-to-Dog input rank and population leader dwell in the same matched trajectories. "
              "Consider an individually supported circuit change if these diverge.",
    "4class": "Compare early Cup/Pear rival input and recruitment on matched paths. "
              "Use the archived equal-total rival-input intervention to assess fixed-input limitations.",
}


def identity(parameters):
    return tuple(sorted(circuit(parameters).to_dict().items()))


def score_summary(score, objective, task, repeats):
    require(score["task"] == task and score["repeats"] == repeats and score["registration"] == objective
            and score["status"] == "scored" and score["complete_coverage"] is True
            and score["actual_native_objective"] is True and score["observer_refits"] == 0
            and score["RT_scored"] is False and score["original_observations"] == TASK_OBSERVATIONS[task],
            "Incompatible or incomplete full-corpus behavioral feedback")
    arm = score["arms"].get("candidate", score["arms"]["reference"])
    require(arm["native_paths"] == score["arms"]["reference"]["native_paths"] == TASK_STIMULI[task] * repeats,
            "Observed score does not cover all paired native paths")
    guards = score["matched_reference_choice_guards"]
    deltas = score["guard_deltas"]
    fits = score["endpoints_within_pooled_human_margins"]
    gains = score["joint_better_than"]
    require(set(guards) == set(deltas) == set(CHOICE_GUARDS) and set(fits) == set(ENDPOINTS)
            and set(gains) == {"no_image", "reference"}, "Missing registered acceptance constraint")
    require(math.isfinite(score["J"]) and score["J"] == arm["objective"]["J"]
            and all(math.isfinite(v) for v in deltas.values()), "Invalid observed objective or guard")
    require(all(guards[g] is (deltas[g] <= GUARD_TOLERANCE) for g in CHOICE_GUARDS)
            and all(gains[name] is (score["J"] < score["arms"][name]["objective"]["J"] - GUARD_TOLERANCE)
                    for name in gains), "The stored safeguards disagree with measured outcomes")
    ratios = {}
    for key, margin in ENDPOINTS.items():
        limit, error = score["margins"][margin], arm["metrics"][key]
        require(math.isfinite(limit) and limit > 0 and math.isfinite(error) and error >= 0
                and fits[key] is (error <= limit + GUARD_TOLERANCE), "A human-human criterion changed")
        ratios[key] = error / limit
    worst = max(ratios, key=ratios.get)
    return dict(J=score["J"], worst_endpoint=worst, max_endpoint_margin_excess=max(0., ratios[worst] - 1),
                endpoint_ratios=ratios, endpoint_acceptance=fits,
                choice_guard_failures=[name for name, passed in guards.items() if not passed],
                better_than_no_image=gains["no_image"], better_than_reference=gains["reference"])


def read_R1(row, objective, task):
    receipt = row["score"]
    score = checked(receipt)
    require(row["repeat_ids"] == [0] and measurement_circuit(score) == row["parameters"],
            "R1 score has a different physical identity or repeat")
    summary = score_summary(score, objective, task, 1)
    summary["receipt"] = receipt
    return score, summary


def read_R3(receipt, objective, task):
    review = checked(receipt)
    score = review["pooled_score"]
    summary = score_summary(score, objective, task, 3)
    bank = checked(review["bank"])
    parameters = measurement_circuit(score)
    require(review["status"] == "R3_reviewed_paired_full_corpus" and review["contributed_to_R1_BO"] is False
            and bank["status"] == "verified" and bank["task"] == task and bank["repeats_per_image"] == 3
            and bank["native_data_paths"] == TASK_STIMULI[task] * 3
            and bank["native_controls_eligible"] is True and bank["physical_parameters"] == parameters,
            "R3 result has no valid independently verified paired native bank")
    paired = review["per_repeat_comparisons"]
    require([item["repeat"] for item in paired] == [0, 1, 2],
            "R3 review must retain all three matched repeats")
    delta = [item["paired_J_delta"] for item in paired]
    require(all(v is None or math.isfinite(v) for v in delta), "Invalid paired repeat comparison")
    improved = sum(v is not None and v < -GUARD_TOLERANCE for v in delta)
    eligible = bool(improved >= 2 and not summary["choice_guard_failures"]
                    and summary["better_than_reference"] and summary["better_than_no_image"])
    require(review["improved_pairs"] == improved and review["eligible_to_lock"] is eligible,
            "R3 result does not reproduce registered paired checks")
    reference = score["arms"]["reference"]
    reference_excess = max(0., max(reference["metrics"][key] / score["margins"][margin] - 1
                                  for key, margin in ENDPOINTS.items()))
    summary.update(receipt=receipt, verified_paired_gains=improved, eligible_to_lock=eligible,
                   max_endpoint_margin_excess_improvement=reference_excess - summary["max_endpoint_margin_excess"])
    return identity(parameters), summary


def scientific_progress(result):
    return (result["eligible_to_lock"]
            and result["max_endpoint_margin_excess_improvement"] > GUARD_TOLERANCE)


def measure_windows(archive, recent):
    incumbent = min(archive, key=lambda row: row["max_endpoint_margin_excess"])
    windows = []
    for start in range(0, len(recent) - WINDOW + 1, WINDOW):
        current = recent[start:start + WINDOW]
        best = min([incumbent, *current], key=lambda row: row["max_endpoint_margin_excess"])
        windows.append(dict(R1_receipts=[row["receipt"] for row in current],
                            previous_best=incumbent["max_endpoint_margin_excess"],
                            updated_best=best["max_endpoint_margin_excess"],
                            R1_reduction=incumbent["max_endpoint_margin_excess"]
                                - best["max_endpoint_margin_excess"]))
        incumbent = best
    return windows


def job_observation(job, measured, nominal):
    status = job["status"]
    if status == "R1_cost_received":
        require(any(row["score"] == job["score"] and row["parameters"] == job["parameters"] for row in measured),
                "Recorded feedback does not match a received exact R1 measurement")
        score = checked(job["score"])
        require(score["bank"] == job["bank"], "Measured cost does not bind the worker's exact bank")
        feedback.validate_return(score, score["registration"], job["task"])
        return "verified_R1_cost"
    if status == "cancelled_verified":
        checked(job["withdrawal"])
        return "cancelled_verified"
    if status in ("native_controls_infeasible", "native_objective_unavailable"):
        bank = checked(job["bank"])
        require(bank["task"] == job["task"] and job.get("score") is None,
                "A missing cost cannot also be a measured behavioral result")
        if status == "native_controls_infeasible":
            require(bank["status"] == "verified" and bank["scientific_status"] == "native_control_infeasible"
                    and bank["native_controls_eligible"] is False
                    and any(row["parameters"] == job["parameters"] and row["receipt"] == job["bank"]
                            and row["passed"] is False for row in nominal),
                    "Nominal control failure has no exact feedback receipt")
            return "verified_nominal_failure"
        if bank["status"] == "verified_terminal_technical_failure":
            return "verified_technical_failure"
        require(bank["status"] == "verified", "Unavailable objective has no independently verified bank")
        return "native_objective_unavailable"
    if status == "needs_local_review":
        return "needs_local_review"
    return {
        "QUEUED": "queued", "RUNNING": "reported_running", "COMPLETE": "awaiting_verified_feedback",
    }.get(job.get("kaggle"), "awaiting_local_or_remote_state")


def classify(windows, paired_progress, needs_confirmation, nominal_tail, pending, confirmation_phase):
    if confirmation_phase == "R10_pooled_fit_accepted":
        return "controller_reports_R10_accepted"
    if paired_progress:
        return "verified_paired_constraint_improvement"
    if needs_confirmation or confirmation_phase in CONFIRMATION_ACTIVE | FEEDBACK_UNCONFIRMED:
        return "paired_confirmation_pending_or_available"
    if len(windows) >= NUM_WINDOWS:
        return "scientific_localization_review_due"
    if len(nominal_tail) == WINDOW * NUM_WINDOWS and nominal_tail.count(False) >= NOMINAL_FAILURE_REVIEW:
        return "native_operating_region_review_due"
    return "awaiting_verified_feedback" if pending else "insufficient_new_measured_feedback"


def task_review(task, boot, state, jobs, objective, guide, confirmation):
    archived_R1 = boot["measurements"]
    measured = state["measurements"]
    require(measured[:len(archived_R1)] == archived_R1 and bool(archived_R1),
            "The live history no longer preserves the verified R1 archive")
    scores = [read_R1(row, objective, task) for row in measured]
    archive_list = [summary for _, summary in scores[:len(archived_R1)]]
    recent = scores[len(archived_R1):]
    windows = measure_windows(archive_list, [summary for _, summary in recent])
    nominal, old_nominal = state.get("nominal_observations", []), boot.get("nominal_observations", [])
    require(nominal[:len(old_nominal)] == old_nominal, "The sealed nominal archive is missing")
    new_nominal = []
    for entry in nominal[len(old_nominal):]:
        bank = checked(entry["receipt"])
        passed = entry["passed"]
        require(type(passed) is bool and bank["status"] == "verified" and bank["task"] == task
                and bank["native_controls_eligible"] is passed
                and bank["scientific_status"] == ("native_paths_complete" if passed else "native_control_infeasible"),
                "An unknown control cannot be counted as pass or failure")
        new_nominal.append(passed)
    classified_jobs = [
        {"request_id": job["request_id"], "classification": job_observation(job, measured, nominal)}
        for job in jobs if job["task"] == task
    ]
    job_counts = dict(Counter(row["classification"] for row in classified_jobs))

    archived_R3, all_R3 = boot.get("paired_R3_reviews", []), state.get("paired_R3_reviews", [])
    require(all_R3[:len(archived_R3)] == archived_R3, "The sealed paired archive is missing")
    paired = dict(read_R3(receipt, objective, task) for receipt in all_R3)
    require(len(paired) == len(all_R3), "Duplicate paired R3 circuit")
    archived_ids = set(paired.keys()) if all_R3 == archived_R3 else {
        identity(measurement_circuit(checked(receipt)["pooled_score"])) for receipt in archived_R3
    }
    failed_confirmation = set()
    for entry in state.get("confirmation_evidence", []):
        if entry["tier"] != 3 or entry["status"] != "R3_native_controls_failed":
            continue
        report = checked(entry["receipt"])
        require(report["task"] == task and report["objective"] == objective and report["tier"] == 3
                and any(shard.get("eligible") is False and shard["status"] == "verified"
                        for shard in report["shards"]), "R3 nominal failure has no verified exact shard")
        failed_confirmation.add(identity(entry["parameters"]))
    r3_resolved = set(paired) | failed_confirmation
    new_R3 = [summary for ident, summary in paired.items() if ident not in archived_ids]
    n = WINDOW * NUM_WINDOWS
    review_span = {identity(measurement_circuit(score)) for score, _ in recent[-n:]}
    paired_progress = any(scientific_progress(paired[ident]) for ident in review_span & (set(paired) - archived_ids))
    unconfirmed = [(summary["receipt"], score) for score, summary in recent
                   if identity(measurement_circuit(score)) not in r3_resolved]
    shortlist = feedback.rank_for_R3(unconfirmed, guide)
    nominations = [row["score"] for row in shortlist if row["promote_to_R3"]]
    phase = confirmation.get("status", "no_confirmation_record")
    status = classify(windows, paired_progress, nominations, new_nominal[-n:], state.get("pending", []), phase)
    all_summaries = [summary for _, summary in scores]
    return dict(status=status, archived_R1_count=len(archive_list), new_scored_R1_count=len(recent),
                archived_R3_count=len(archived_R3), new_verified_paired_R3=new_R3,
                new_R3_nominal_failures=len(failed_confirmation), new_nominal_passes=new_nominal.count(True),
                new_nominal_failures=new_nominal.count(False), pending_R1_count=len(state.get("pending", [])),
                controller_confirmation=phase, job_counts=job_counts, jobs=classified_jobs,
                R1_windows=windows, pending_or_available_R3_nominations=nominations,
                best_R1_by_margin=min(all_summaries, key=lambda row: row["max_endpoint_margin_excess"]),
                reference_variability_guide=guide,
                next_diagnostic=LOCALIZATION[task] if status == "scientific_localization_review_due" else None)


def review(controller_state, *, preserve_snapshot=None):
    state_path = Path(controller_state).resolve(strict=True)
    raw = state_path.read_bytes()
    receipt = {"path": str(state_path), "sha256": hashlib.sha256(raw).hexdigest()}
    controller = json.loads(raw.decode("utf-8-sig"))
    require(controller["schema"] == CONTROLLER_SCHEMA, "Expected a continuous Wang controller state")
    archive, history = checked(controller["bootstrap"]), checked(controller["history"])
    objective = archive["objective_registration"]
    checked(objective)
    require(archive["schema"] == history["schema"] == SCHEMA and history["objective_registration"] == objective
            and archive["repeat_variability"] == history["repeat_variability"],
            "Controller history moved away from its frozen objective or variability")
    variation = checked(archive["repeat_variability"])
    require(variation["registration"] == objective and variation["schema"] == feedback.VARIABILITY_SCHEMA,
            "Reference variation belongs to another scoring contract")
    tasks = {task: task_review(task, archive["tasks"][task], history["tasks"][task], controller["jobs"],
                               objective, variation["tasks"][task]["absolute_difference_guide"],
                               controller["confirmation"].get(task, {})) for task in TASKS}
    result = dict(schema=REVIEW_SCHEMA, observed_controller_snapshot=receipt, immutable_history=controller["history"],
                  objective=objective, R1_scores_per_review_window=WINDOW, completed_R1_windows_for_review=NUM_WINDOWS,
                  nominal_failures_for_operating_region_review=NOMINAL_FAILURE_REVIEW,
                  tasks=tasks, advisory_only=True, made_remote_calls=False, changed_controller=False)
    if preserve_snapshot is not None:
        snapshot = Path(preserve_snapshot).resolve()
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        with snapshot.open("xb") as stream:
            stream.write(raw)
        result["preserved_controller_snapshot"] = {"path": str(snapshot), "sha256": receipt["sha256"]}
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--controller-state", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    snapshot = args.output.with_name(args.output.stem + ".state.json") if args.output else None
    if args.output and args.output.exists():
        raise FileExistsError("Keep each immutable progress review")
    result = review(args.controller_state, preserve_snapshot=snapshot)
    if args.output:
        result = save(args.output, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
