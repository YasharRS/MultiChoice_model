"""Behavioral boundaries for the new policy; legacy native proof code is unchanged."""
from copy import deepcopy
import json

import pytest

from behavioral.research import active_filtered_fit_policy as policy


@pytest.fixture
def active(tmp_path):
    goal = dict(policy_id="test-policy", acceptance=dict(all_stimuli_required=True,
        both_tasks_required=True, final_actual_repeats_per_image=10,
        uncertainty=dict(report_required=True, upper_one_sided_95_below_margin_required=False,
                         strong_statistical_support_optional=True)),
        objective=dict(confidence_in_cost=False),
        search_stopping=dict(plateau=dict(consecutive_qualified_rounds=3, minimum_actual_repeats=3,
            requires_paired_actual_run_noise_review=True), budget=dict(must_be_declared_before_stage=True, limits=None),
            non_success_stop_is_acceptance=False),
        tasks={name:dict(images=count, margin_accuracy=.08, margin_DT_s=.1)
               for name,count in [("3class",540),("4class",720)]})
    research = tmp_path/"research"; research.mkdir()
    goal_path = research/"goal.json"; goal_path.write_text(json.dumps(goal), encoding="utf-8")
    readable = research/"goal.txt"; readable.write_text("Approved fixture", encoding="utf-8")
    pointer = research/"CURRENT_FILTERED_NATIVE_WANG_GOAL.json"
    pointer.write_text(json.dumps(dict(schema=policy.POINTER_SCHEMA, policy_id=goal["policy_id"],
        goal=policy.pin(goal_path), readable=policy.pin(readable))), encoding="utf-8")
    return policy.load_current_policy(tmp_path)


def evidence(images):
    return dict(verified_native_proof=True, repeat_ids=list(range(10)), complete_coverage=True,
        images=images, final_identity_sha256="a"*64, guards_passed=True, uncertainty_reported=True,
        metrics=dict(accuracy_mae=.08, DT_mean_mae_s=.1),
        # An upper bound crossing the margin is permitted for descriptive fit.
        upper_one_sided_95=dict(accuracy_mae=.12, DT_mean_mae_s=.2))


def rounds(n, improved_at=()):
    return [dict(round_id=str(i), stage_id="stage", sequence=i, qualified=True,
        actual_repeats=3, physical_round_id=str(i), improved_beyond_noise=i in improved_at) for i in range(n)]


def test_point_boundary_accepts_both_tasks_without_mandatory_upper_CI(active):
    result = policy.evaluate_verified(active, {"3class":evidence(540), "4class":evidence(720)})
    assert result["accepted"] and result["stopping"]["stop_reason"] == "acceptable_fit"
    assert not result["strong_statistical_support"]
    assert not result["population_validation_claimed"]


def test_optional_strong_support_is_a_separate_label(active):
    tasks = {"3class":evidence(540), "4class":evidence(720)}
    for row in tasks.values():
        row["metrics"] = dict(accuracy_mae=.04, DT_mean_mae_s=.05)
        row["upper_one_sided_95"] = dict(accuracy_mae=.07, DT_mean_mae_s=.09)
    result = policy.evaluate_verified(active, tasks)
    assert result["accepted"] and result["strong_statistical_support"]


@pytest.mark.parametrize("change", ["R1", "missing_CI", "failed_guard", "partial_coverage", "above_bound", "no_proof"])
def test_no_acceptance_from_incomplete_or_failed_evidence(active, change):
    row = evidence(540)
    if change == "R1": row["repeat_ids"] = [0]
    if change == "missing_CI": row["uncertainty_reported"] = False
    if change == "failed_guard": row["guards_passed"] = False
    if change == "partial_coverage": row["images"] = 539
    if change == "above_bound": row["metrics"]["accuracy_mae"] = .080001
    if change == "no_proof": row["verified_native_proof"] = False
    result = policy.evaluate_verified(active, {"3class":row, "4class":evidence(720)})
    assert not result["accepted"] and not result["stopping"]["stop_is_fit_acceptance"]


def test_one_task_is_never_joint_success(active):
    assert not policy.evaluate_verified(active, {"3class":evidence(540)})["accepted"]


def test_plateau_is_three_qualified_rounds_and_never_acceptance(active):
    assert not policy.evaluate_verified(active, {}, rounds=rounds(2))["stopping"]["stop_search"]
    result = policy.evaluate_verified(active, {}, rounds=rounds(3))
    assert result["stopping"]["stop_reason"] == "qualified_noise_reviewed_plateau"
    assert not result["accepted"] and not result["stopping"]["stop_is_fit_acceptance"]
    assert not policy.evaluate_verified(active, {}, rounds=rounds(3, improved_at=[1]))["stopping"]["stop_search"]


def test_R1_rounds_and_duplicate_banks_cannot_create_plateau(active):
    rows = rounds(3); rows[1]["actual_repeats"] = 1
    with pytest.raises(ValueError, match="actual rounds"):
        policy.assess_search_stopping(active, rows)
    rows = rounds(3); rows[1]["physical_round_id"] = rows[0]["physical_round_id"]
    with pytest.raises(ValueError, match="duplicate"):
        policy.assess_search_stopping(active, rows)
    rows = rounds(3); rows[1]["sequence"] = 2; rows[2]["sequence"] = 4
    with pytest.raises(ValueError, match="intervening"):
        policy.assess_search_stopping(active, rows)


def test_unset_budget_does_not_trigger_and_declared_exhaustion_never_accepts(active):
    no_budget = policy.evaluate_verified(active, {})
    assert not no_budget["stopping"]["stop_search"] and not no_budget["stopping"]["continuation_ready"]
    budget = dict(schema=policy.BUDGET_SCHEMA, stage_id="stage", declared_before_stage=True,
        declared_at="2026-11-19T08:00:00Z", stage_started_at="2026-11-19T09:00:00Z",
        limits=dict(native_device_seconds=10), used=dict(native_device_seconds=10))
    result = policy.evaluate_verified(active, {}, budget=budget)
    assert result["stopping"]["stop_reason"] == "declared_budget_exhausted" and not result["accepted"]
    budget["declared_at"] = "2026-11-19T10:00:00Z"
    with pytest.raises(ValueError, match="predate"):
        policy.assess_search_stopping(active, budget=budget)


@pytest.mark.parametrize("which", ["goal", "readable"])
def test_policy_pin_tampering_fails_closed(active, which):
    pin = active["policy_pin" if which == "goal" else "readable_pin"]
    with open(pin["path"], "a", encoding="utf-8") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="changed"):
        policy.load_current_policy(active["root"])


def test_external_R1_json_is_not_an_authenticated_final_review(active, tmp_path):
    path = tmp_path/"r1.json"
    path.write_text(json.dumps(dict(schema="best_fixed_fit_with_explicit_sampling_standard_errors_v1")), encoding="utf-8")
    with pytest.raises(ValueError, match="not an R1"):
        policy.load_task_evidence(policy.pin(path), active)
