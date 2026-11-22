"""Read and evaluate the active descriptive fit policy without changing legacy proofs.

The file boundary authenticates real native evidence with the unchanged legacy
readers. Pure assessment functions consume that verified evidence; no file flag,
R1 plateau counter, surrogate, or bootstrap draw substitutes for native repeats.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, stdev

POINTER_SCHEMA = "current_filtered_native_wang_goal_pointer_v1"
INPUT_SCHEMA = "active_filtered_fit_evaluation_input_v1"
TASK_SCHEMA = "active_filtered_fit_task_evidence_v1"
UNCERTAINTY_SCHEMA = "filtered_fit_MAE_uncertainty_report_v1"
ROUND_SCHEMA = "active_filtered_fit_qualified_round_v1"
BUDGET_SCHEMA = "active_filtered_fit_stage_budget_v1"
RESULT_SCHEMA = "active_filtered_fit_policy_evaluation_v1"
METRICS = ("accuracy_mae", "DT_mean_mae_s")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pin(path):
    path = Path(path).resolve()
    body = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(body).hexdigest(), bytes=len(body))


def checked(receipt, root):
    require(isinstance(receipt, dict) and isinstance(receipt.get("path"), str), "A file pin is required")
    path = Path(receipt["path"])
    path = path if path.is_absolute() else Path(root) / path
    actual = pin(path)
    require(actual["sha256"] == receipt.get("sha256"), f"Pinned file changed: {path}")
    require("bytes" not in receipt or actual["bytes"] == receipt["bytes"], "Pinned file size changed")
    return json.loads(path.read_text(encoding="utf-8-sig")), actual


def _finite(value, name, *, positive=False):
    require(type(value) in (int, float) and math.isfinite(value), f"Finite {name} required")
    require(not positive or value > 0, f"Positive {name} required")
    return float(value)


def load_current_policy(root, pointer_path=None):
    root = Path(root).resolve()
    pointer = Path(pointer_path) if pointer_path else root / "research/CURRENT_FILTERED_NATIVE_WANG_GOAL.json"
    if not pointer.is_absolute():
        pointer = root / pointer
    doc = json.loads(pointer.read_text(encoding="utf-8-sig"))
    require(doc.get("schema") == POINTER_SCHEMA, "Current-policy pointer schema differs")
    goal, goal_pin = checked(doc["goal"], root)
    # The human-readable authority is pinned too, even though it is not executable.
    readable_path = Path(doc["readable"]["path"])
    readable_path = readable_path if readable_path.is_absolute() else root / readable_path
    readable_pin = pin(readable_path)
    require(readable_pin["sha256"] == doc["readable"]["sha256"], "Pinned readable policy changed")
    require(goal.get("policy_id") == doc.get("policy_id"), "Pointer and goal policy IDs differ")
    acceptance = goal["acceptance"]
    require(acceptance["all_stimuli_required"] is True and acceptance["both_tasks_required"] is True
            and acceptance["final_actual_repeats_per_image"] == 10, "Full-cohort actual R10 remains required")
    uncertainty = acceptance["uncertainty"]
    require(uncertainty["report_required"] is True
            and uncertainty["upper_one_sided_95_below_margin_required"] is False
            and uncertainty["strong_statistical_support_optional"] is True, "Approved uncertainty policy differs")
    require(goal["objective"]["confidence_in_cost"] is False, "Confidence is secondary under this policy")
    plateau = goal["search_stopping"]["plateau"]
    require(plateau["consecutive_qualified_rounds"] == 3 and plateau["minimum_actual_repeats"] >= 3
            and plateau["requires_paired_actual_run_noise_review"] is True, "Three noise-reviewed rounds required")
    require(goal["search_stopping"]["non_success_stop_is_acceptance"] is False, "Stopping cannot grant fit acceptance")
    require(set(goal["tasks"]) == {"3class", "4class"}, "Both registered tasks are required")
    for task in goal["tasks"].values():
        _finite(task["margin_accuracy"], "accuracy margin", positive=True)
        _finite(task["margin_DT_s"], "DT margin", positive=True)
    return dict(goal=goal, policy_id=goal["policy_id"], policy_pin=goal_pin,
                pointer_pin=pin(pointer), readable_pin=readable_pin, root=str(root))


def assess_verified_task(policy, task_name, evidence):
    """Assess already authenticated evidence. External JSON must use load_task_evidence."""
    task = policy["goal"]["tasks"][task_name]
    reasons = []
    if evidence.get("verified_native_proof") is not True:
        reasons.append("verified_final_native_R10_proof_required")
    if evidence.get("repeat_ids") != list(range(10)):
        reasons.append("ten_actual_repeats_required")
    if evidence.get("complete_coverage") is not True or evidence.get("images") != task["images"]:
        reasons.append("all_registered_images_required")
    if not isinstance(evidence.get("final_identity_sha256"), str) or len(evidence["final_identity_sha256"]) != 64:
        reasons.append("one_locked_identity_required")
    if evidence.get("guards_passed") is not True:
        reasons.append("valid_native_guard_review_required")
    if evidence.get("uncertainty_reported") is not True:
        reasons.append("uncertainty_report_required")
    margins = dict(accuracy_mae=task["margin_accuracy"], DT_mean_mae_s=task["margin_DT_s"])
    errors = evidence.get("metrics", {})
    bounds = {}
    for metric, margin in margins.items():
        value = errors.get(metric)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            reasons.append("finite_nonnegative_" + metric + "_required")
            continue
        bounds[metric] = dict(MAE=value, margin=margin, normalized=value / margin, within_bound=value <= margin)
        if value > margin:
            reasons.append(metric + "_above_bound")
    upper = evidence.get("upper_one_sided_95", {})
    strong = not reasons and all(type(upper.get(metric)) in (int, float)
        and math.isfinite(upper[metric]) and errors[metric] <= upper[metric] <= margin
        for metric, margin in margins.items())
    return dict(task=task_name, descriptive_fit_acceptable=not reasons,
        strong_statistical_support=strong, reasons=reasons, primary_bounds=bounds,
        upper_CI_is_mandatory=False, confidence_secondary=True,
        final_identity_sha256=evidence.get("final_identity_sha256"),
        source_pins=evidence.get("source_pins", {}), claim_scope="descriptive_same_cohort")


def load_task_evidence(receipt, policy):
    root = policy["root"]
    doc, receipt = checked(receipt, root)
    require(doc.get("schema") == TASK_SCHEMA, "Use a final native task-evidence manifest, not an R1 assessment")
    task_name = doc["task"]
    require(task_name in policy["goal"]["tasks"], "Unknown task")
    review, review_pin = checked(doc["final_review"], root)
    require(review.get("schema") == "filtered_wang_final_R10_review_v1" and review["task"] == task_name,
            "An original final R10 review is required")
    # This is read-only authentication of all pins, source identities, actual
    # seeds/slots, controls, fixed clocks and the actual R3 prefix.
    from tools import final_native_r10_wang as legacy
    verified = legacy.verify_final_bank(review["native_bank"], review["final_lock"])
    lock, target, records, roles = (verified[k] for k in ("lock", "target", "records", "role_map"))
    replay = legacy.exploratory.review_promotion(target, records[roles["finalist"]]["rows"],
        records[roles["original_reference"]]["rows"], records[roles["working_reference"]]["rows"], lock["DT_offset_s"])
    for key in ("aggregate_candidate", "both_HH_components_within_bounds", "dual_reference_all_promotion_guards_passed"):
        require(review[key] == replay[key], "Stored final review contradicts authenticated native outcomes")
    guards = replay["dual_reference_all_promotion_guards_passed"]
    require(review["native_R10_accuracy_DT_guards_passed"] == (guards and replay["both_HH_components_within_bounds"]),
            "Final native guard summary is inconsistent")
    require(review["final_identity_sha256"] == lock["final_identity_sha256"]
            and lock["task"] == task_name and target["target_sha256"] == policy["goal"]["tasks"][task_name]["target_sha256"],
            "Final task, identity or selected human target changed")
    ci, ci_pin = checked(doc["uncertainty_report"], root)
    require(ci.get("schema") == UNCERTAINTY_SCHEMA and ci["task"] == task_name
            and ci["final_identity_sha256"] == lock["final_identity_sha256"]
            and ci["native_bank"]["sha256"] == review["native_bank"]["sha256"]
            and ci["target_sha256"] == target["target_sha256"]
            and ci["repeat_ids"] == list(range(10)) and ci["confidence_level"] == .95
            and ci["includes_human_sampling"] is True and ci["includes_actual_neural_repeats"] is True
            and isinstance(ci.get("method"), str) and bool(ci["method"].strip()), "A matched human/native uncertainty report is required")
    score = replay["aggregate_candidate"]
    for metric in METRICS:
        interval = ci["intervals"][metric]
        require(isinstance(interval, list) and len(interval) == 2, "Two finite CI endpoints required")
        lo, hi = (_finite(v, "CI endpoint") for v in interval)
        require(0 <= lo <= score["metrics"][metric] <= hi, "CI must contain the corresponding actual MAE")
    upper = ci.get("upper_one_sided_95", {})
    if upper:
        require(ci.get("one_sided_confidence_level") == .95, "Optional strong support requires one-sided 95% bounds")
        for metric in METRICS:
            require(_finite(upper.get(metric), "one-sided upper bound") >= score["metrics"][metric], "Upper bound cannot fall below actual MAE")
    return task_name, dict(verified_native_proof=True, repeat_ids=score["repeats"],
        complete_coverage=score["complete_coverage"], images=target["images"],
        final_identity_sha256=lock["final_identity_sha256"], guards_passed=guards,
        uncertainty_reported=True, metrics={m:score["metrics"][m] for m in METRICS},
        upper_one_sided_95=upper, source_pins=dict(evidence=receipt, final_review=review_pin, uncertainty_report=ci_pin,
            final_lock=review["final_lock"], native_bank=review["native_bank"]),
        legacy_blanket_acceptance_is_not_descriptive_acceptance=True)


def load_qualified_round(receipt, policy):
    """Reauthenticate actual R3 history; do not reinterpret the old R1 counter."""
    doc, receipt = checked(receipt, policy["root"])
    require(doc.get("schema") == ROUND_SCHEMA and doc.get("complete") is True
            and doc.get("targeted") is True and doc.get("independent_round") is True,
            "A completed targeted independent round is required")
    require(isinstance(doc.get("stage_id"), str) and doc["stage_id"] and isinstance(doc.get("round_id"), str)
            and doc["round_id"] and type(doc.get("sequence")) is int and doc["sequence"] >= 0, "Explicit stage/round chronology required")
    advance, advance_pin = checked(doc["source_advance"], policy["root"])
    from tools import advance_intrinsic_filtered_wang as strict
    from tools import exploratory_intrinsic_wang as exploratory
    family = exploratory if advance.get("schema") == exploratory.STATE_SCHEMA else strict
    require(advance.get("schema") == family.STATE_SCHEMA and advance.get("accepted") is False,
            "A verified strict/exploratory intrinsic actual advance is required")
    key = "working_reference" if family is exploratory else "bridge_lock"
    lock_pin, lock, target, registry = family._read_lock(advance[key])
    _, history, collections = family._history(advance["actual_history"], lock_pin, lock, target, registry)
    require(target["target_sha256"] == policy["goal"]["tasks"][target["task"]]["target_sha256"], "Round belongs to another human target")
    collection = collections[advance["native_bank"]["sha256"]]
    by_key = {r["key"]:r for r in collection["records"]}
    expected = {r["key"] for r in collection["records"][1:]}
    require(set(doc["candidate_record_keys"]) == expected and expected, "A complete round must include every actual candidate in the bank")
    incumbent_key = doc["incumbent_record_key"]
    incumbents = [r for c in collections.values() for r in c["records"] if r["key"] == incumbent_key]
    require(incumbents, "An actual incumbent in the authenticated history is required")
    incumbent = incumbents[0]
    trials = []
    for candidate_key in doc["candidate_record_keys"]:
        require(candidate_key != incumbent_key, "A round must test a distinct candidate")
        candidate = by_key[candidate_key]
        require(candidate["repeat_ids"] == incumbent["repeat_ids"] == [0,1,2], "Actual paired R3 is required; R1 counters are not evidence")
        left = {(r["index"],r["repeat"]):(r["native_seed"],r["slot"]) for r in incumbent["rows"]}
        right = {(r["index"],r["repeat"]):(r["native_seed"],r["slot"]) for r in candidate["rows"]}
        require(left == right, "Actual incumbent/candidate seeds and slots must be paired")
        review = strict.paired_review(target, candidate["rows"], incumbent["rows"], lock["DT_offset_s"])
        gains = [-r["J_delta"] for r in review["per_repeat"]]
        noise = stdev(gains)/math.sqrt(len(gains))
        gain = -review["aggregate_J_delta"]
        improved = gain > max(1e-6, noise) and fmean(gains) > max(1e-6, noise) and review["paired_uncertainty_review_passed"]
        trials.append(dict(record_key=candidate_key, gain=gain, paired_mean_gain=fmean(gains),
                           actual_paired_noise_SEM=noise, improved_beyond_noise=bool(improved)))
    return dict(round_id=doc["round_id"], stage_id=doc["stage_id"], sequence=doc["sequence"],
        qualified=True, actual_repeats=3, improved_beyond_noise=any(t["improved_beyond_noise"] for t in trials),
        physical_round_id=advance["native_bank"]["sha256"], source_pins=dict(receipt=receipt, source_advance=advance_pin), candidates=trials)


def assess_search_stopping(policy, rounds=(), budget=None, *, fit_acceptable=False):
    streak, seen, last_sequence, stage = 0, set(), None, None
    for row in rounds:
        require(row.get("qualified") is True and row.get("actual_repeats", 0) >= 3,
                "Only noise-reviewed complete actual rounds may count")
        require(type(row.get("sequence")) is int and row["sequence"] >= 0,
                "An integer nonnegative round sequence is required")
        require(row["physical_round_id"] not in seen
                and (last_sequence is None or row["sequence"] == last_sequence + 1),
                "Do not duplicate, reorder or omit an intervening measured round")
        require(stage is None or stage == row["stage_id"], "Do not mix stages to create a plateau")
        seen.add(row["physical_round_id"]); last_sequence = row["sequence"]; stage = row["stage_id"]
        require(type(row.get("improved_beyond_noise")) is bool, "Explicit actual noise review required")
        streak = 0 if row["improved_beyond_noise"] else streak + 1
    budget_declared = budget is not None
    exhausted = False
    if budget_declared:
        require(budget.get("schema") == BUDGET_SCHEMA and budget.get("declared_before_stage") is True,
                "Only a prospectively declared stage budget may trigger stopping")
        require(isinstance(budget.get("stage_id"), str) and budget["stage_id"] and (stage is None or stage == budget["stage_id"]), "Budget stage differs")
        declared, started = (datetime.fromisoformat(budget[k].replace("Z", "+00:00")) for k in ("declared_at", "stage_started_at"))
        require(declared.tzinfo is not None and started.tzinfo is not None and declared <= started, "Budget must predate the stage")
        limits = budget.get("limits")
        require(isinstance(limits, dict) and limits, "A finite explicit budget is required")
        for name, limit in limits.items():
            limit = _finite(limit, "budget limit", positive=True)
            used = _finite(budget.get("used", {}).get(name), "measured budget usage")
            require(used >= 0, "Budget usage cannot be negative")
            exhausted = exhausted or used >= limit
    threshold = policy["goal"]["search_stopping"]["plateau"]["consecutive_qualified_rounds"]
    reason = "acceptable_fit" if fit_acceptable else "qualified_noise_reviewed_plateau" if streak >= threshold else "declared_budget_exhausted" if exhausted else None
    return dict(stop_search=reason is not None, stop_reason=reason, stage_id=stage or (budget or {}).get("stage_id"),
        consecutive_qualified_nonimproving_rounds=streak, budget_declared=budget_declared, budget_exhausted=exhausted,
        legacy_R1_plateau_counter_used=False, stop_is_fit_acceptance=bool(fit_acceptable),
        continuation_ready=reason is None and budget_declared)


def evaluate_verified(policy, tasks, *, rounds=(), budget=None):
    results = {name:assess_verified_task(policy, name, tasks.get(name, {})) for name in policy["goal"]["tasks"]}
    acceptable = all(row["descriptive_fit_acceptable"] for row in results.values())
    return dict(schema=RESULT_SCHEMA, policy_id=policy["policy_id"], policy_pin=policy["policy_pin"],
        pointer_pin=policy["pointer_pin"], tasks=results, accepted=acceptable,
        descriptive_fit_acceptable=acceptable,
        strong_statistical_support=acceptable and all(row["strong_statistical_support"] for row in results.values()),
        stopping=assess_search_stopping(policy, rounds, budget, fit_acceptable=acceptable),
        claim_scope="descriptive_same_cohort", population_validation_claimed=False,
        confidence_is_primary_gate=False, new_native_runs=0, remote_submissions=0)


def evaluate_input(policy, manifest):
    require(manifest.get("schema") == INPUT_SCHEMA, "Active-policy evaluation manifest required")
    tasks = {}
    for receipt in manifest.get("task_evidence", []):
        task, evidence = load_task_evidence(receipt, policy)
        require(task not in tasks, "Exactly one fixed finalist per task is allowed")
        tasks[task] = evidence
    rounds = [load_qualified_round(receipt, policy) for receipt in manifest.get("rounds", [])]
    budget = checked(manifest["budget"], policy["root"])[0] if manifest.get("budget") else None
    return evaluate_verified(policy, tasks, rounds=rounds, budget=budget)
