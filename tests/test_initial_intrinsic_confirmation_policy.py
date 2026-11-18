"""Pure fabricated scheduling contracts; no files, fits or native executions."""

from copy import deepcopy
import hashlib
import json

import pytest

from tools import initial_intrinsic_confirmation_policy as policy


def pin(name):
    return dict(path=name, sha256=hashlib.sha256(name.encode()).hexdigest())


def case(*, exploratory=False, closed_axes=(1, 2)):
    task = "3class" if exploratory else "4class"
    registry = dict(schema="targeted_wang_parameter_registry_v1", phase="intrinsic", task=task,
        parameters=[dict(name=n, center=c, step=s, lower=lo, upper=hi)
                    for n, c, s, lo, hi in zip(policy.PRIMARY, (20., 10., 1.6, 1.),
                                               (1., .5, .05, .05), (16., 8., 1.4, .75),
                                               (24., 12., 1.9, 1.25))])
    history = dict(schema=policy.EXPLORATORY_HISTORY if exploratory else policy.HISTORY,
        task=task, scope=policy.SCOPE, target_sha256="a"*64,
        accepted=False, final_identity_locked=False, plateau_rounds=0,
        records=[], rounds=[], next_request=pin("old_unsubmitted_next_request.json"))
    history["working_head_sha256" if exploratory else "selected_head_sha256"] = "b"*64
    if exploratory:
        history.update(mode="exploratory_verified_R3_fixed_head", head_noninferiority_qualified=False,
                       admitted_for_exploration_only=True)
    scores, reviews = {}, {}

    def record(key, coordinates, tier, bank, *, point_pass=False, name=None, J=1.4):
        guards = {g: 0. for g in policy.GUARDS}
        if not point_pass:
            guards["max_response_bias"] = .001
        row = dict(key=key, id=name or "initial_primary_axes_R1-"+key, coordinates=list(coordinates),
            repeat_ids=list(tier), parameters={p["name"]: p["center"]+v*p["step"]
                                              for p, v in zip(registry["parameters"], coordinates)},
            class_gain_spec={"coordinates": [0., .05] if exploratory else [0., 0., 0.]},
            metadata=dict(schema="native_targeted_wang_measurement_v1", actual_native_measurement=True,
                native_validated=True, native_controls_eligible=True, synthetic=False, fantasy=False,
                task=task, scope=policy.SCOPE, target_sha256="a"*64, bridge_sha256="b"*64,
                repeat_ids=list(tier), neurons=3000 if exploratory else 4000,
                stimulus_duration_ms=500., threshold_hz=25., geometry_sha256="c"*64,
                protocol_sha256="d"*64, native_validation_sha256=pin(key+"_validation")["sha256"]),
            native_bank=pin(bank), native_validation=pin(key+"_validation"), endpoints=pin(key+"_endpoints"),
            score=pin(key+"_score"), guard_deltas=guards, point_guard_noninferiority=point_pass,
            source_kind="actual_verified_intrinsic_bank")
        if exploratory:
            row["dual_reference_comparison"] = dict(all_five_point_guards_nonworse_against_both=point_pass,
                comparisons={"original_t11_theta0": {}, "working_head_theta0": {}}, accepted=False)
        scores[key] = dict(schema="filtered_wang_accuracy_DT_native_score_v1", actual_native_objective=True,
            complete_coverage=True, task=task, target_sha256="a"*64, repeats=list(tier), objective=dict(J=J))
        history["records"].append(row)
        return row

    record("center", (0.,)*4, [0], "reference_bank", point_pass=True,
           name="reference-working-head" if exploratory else "reference-selected-head", J=1.5)
    for axis in range(4):
        x = [0.]*4; x[axis] = 1.0000000000000009 if axis >= 2 else 1.
        record("axis"+str(axis), x, [0], "initial_bank", J=1.6 if axis == 0 else 1.4)

    def event(bank, keys):
        return dict(native_bank=pin(bank), deployment=pin(bank+"_deployment"),
            cost_ledger=pin(bank+"_cost"), expected_request=pin(bank+"_request"), new_measurements=list(keys))

    history["rounds"].append(event("initial_bank", ["axis"+str(i) for i in range(4)]))
    for axis in closed_axes:
        original = history["records"][axis+1]
        row = record("R3_axis"+str(axis), original["coordinates"], [0, 1, 2], "R3_bank"+str(axis),
                     name="paired_intrinsic_R3_confirmation-"+str(axis))
        history["rounds"].append(event("R3_bank"+str(axis), [row["key"]]))
        review = dict(schema=policy.DUAL_REVIEW if exploratory else policy.REVIEW,
            task=task, target_sha256="a"*64, intrinsic_parameters=deepcopy(row["parameters"]),
            eligible_for_final_R10_review=False, both_HH_components_within_bounds=False,
            final_fit_accepted=False)
        review["working_head_sha256" if exploratory else "selected_head_sha256"] = "b"*64
        if exploratory:
            review.update(dual_reference_all_promotion_guards_passed=False,
                original_t11_theta0=dict(unchanged_five_guard_and_mean_plus_SEM_rules_passed=False),
                working_head_theta0=dict(unchanged_five_guard_and_mean_plus_SEM_rules_passed=False))
        reviews[row["key"]] = review
    return registry, history, scores, reviews


def decide(data, **kwargs):
    return policy.decide_initial_axis_deferral(*data, submission_state=kwargs.pop("submission_state", "clear"), **kwargs)


@pytest.mark.parametrize("exploratory", [False, True])
def test_two_closed_failed_axes_defer_only_remaining_promising_guard_failures(exploratory):
    data = case(exploratory=exploratory)
    before = deepcopy(data)
    result = decide(data)
    assert result["defer_initial_axis_R3_backlog"] is True
    assert result["deferred_keys"] == ["axis3"]  # axis0 has worse actual R1 J
    assert result["closed_initial_axis_R3_keys"] == ["R3_axis1", "R3_axis2"]
    assert result["initial_R1_design"]["centered_rank"] == 4
    assert result["scheduling_trigger_is_not_a_fit_cap"] is True
    assert result["accepted"] is False and result["proposal_created"] is False
    assert data == before
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("closed_axes", [(), (1,)])
def test_no_assumed_second_R3_result(closed_axes):
    result = decide(case(closed_axes=closed_axes))
    assert result["reason"] == "two_distinct_actual_closed_initial_axis_R3_failures_required"
    assert result["deferred_keys"] == []


def test_two_is_not_a_total_confirmation_or_fit_cap():
    data = case(closed_axes=(0, 1, 2))
    assert decide(data)["deferred_keys"] == ["axis3"]


@pytest.mark.parametrize("state", ["unknown", "running", "submitted", "ambiguous", None])
def test_submission_uncertainty_or_live_job_blocks_exception(state):
    result = decide(case(), submission_state=state)
    assert result["reason"] == "active_or_unknown_submission_must_be_reconciled"
    assert not result["defer_initial_axis_R3_backlog"]


def test_default_submission_state_is_unknown():
    assert policy.decide_initial_axis_deferral(*case())["reason"] == "active_or_unknown_submission_must_be_reconciled"


@pytest.mark.parametrize("tier", [[0], [0, 1, 2]])
def test_pending_registered_native_measurement_is_not_cancelled(tier):
    result = decide(case(), pending=[dict(key="pending", repeat_ids=tier, coordinates=[0., 0., 0., 1.])])
    assert result["reason"] == "actual_pending_native_measurement_takes_priority"
    assert result["deferred_keys"] == []


@pytest.mark.parametrize("where", ["argument", "accepted", "final_identity_locked", "R3_review"])
def test_finalist_or_final_review_retains_priority(where):
    data = case()
    kwargs = {}
    if where == "argument": kwargs["finalist"] = True
    elif where == "R3_review": data[3]["R3_axis1"]["eligible_for_final_R10_review"] = True
    else: data[1][where] = True
    result = decide(data, **kwargs)
    assert result["reason"] in ("finalist_or_final_review_takes_priority", "actual_R3_finalist_takes_priority")
    assert result["deferred_keys"] == []


@pytest.mark.parametrize("plateau", [2, 3])
def test_no_plateau_override(plateau):
    data = case(); data[1]["plateau_rounds"] = plateau
    assert decide(data)["reason"] == "two_failed_adaptive_rounds_require_bottleneck_review"


@pytest.mark.parametrize("exploratory", [False, True])
def test_useful_unconfirmed_guard_passing_R1_keeps_R3_priority(exploratory):
    data = case(exploratory=exploratory)
    row = data[1]["records"][4]
    row["guard_deltas"]["max_response_bias"] = 0.
    row["point_guard_noninferiority"] = True
    if exploratory: row["dual_reference_comparison"]["all_five_point_guards_nonworse_against_both"] = True
    assert decide(data)["reason"] == "useful_guard_passing_R1_retains_R3_priority"


def test_subsequent_novel_joint_R1_keeps_confirmation_priority():
    data = case()
    novel = deepcopy(data[1]["records"][1]); novel.update(key="joint", id="focused_intrinsic_R1_step-joint", coordinates=[.5]*4)
    for v, parameter in zip(novel["coordinates"], data[0]["parameters"]):
        novel["parameters"][parameter["name"]] = parameter["center"]+v*parameter["step"]
    data[1]["records"].append(novel); data[2]["joint"] = deepcopy(data[2]["axis1"])
    assert decide(data)["reason"] == "subsequent_novel_R1_points_keep_existing_confirmation_priority"


def test_incomplete_initial_design_cannot_defer():
    data = case(); data[1]["records"].pop(1)
    assert decide(data)["reason"] == "complete_center_plus_four_axis_R1_design_required"


@pytest.mark.parametrize("change", ["duplicate", "joint", "tiny_axis", "no_center"])
def test_rank_deficient_duplicate_or_noninitial_design_rejected(change):
    data = case(); row = data[1]["records"][1]
    if change == "duplicate": row["coordinates"] = deepcopy(data[1]["records"][2]["coordinates"])
    elif change == "joint": row["coordinates"] = [.5, .5, 0., 0.]
    elif change == "tiny_axis": row["coordinates"] = [1e-12, 0., 0., 0.]
    else:
        row = data[1]["records"][0]; row["coordinates"] = [.25, 0., 0., 0.]
    for v, parameter in zip(row["coordinates"], data[0]["parameters"]):
        row["parameters"][parameter["name"]] = parameter["center"]+v*parameter["step"]
    result = decide(data)
    assert not result["defer_initial_axis_R3_backlog"] and result["deferred_keys"] == []


@pytest.mark.parametrize("change", ["key", "R3_coordinate", "round", "review", "parameter", "protocol", "synthetic", "guard", "missing_accuracy"])
def test_inconsistent_or_missing_actual_proofs_fail_closed(change):
    data = case(); row = data[1]["records"][-1]
    if change == "key": row["key"] = data[1]["records"][-2]["key"]
    elif change == "R3_coordinate": row["coordinates"] = [0., 0., .5, .5]
    elif change == "round": data[1]["rounds"].pop()
    elif change == "review": data[3].pop(row["key"])
    elif change == "parameter": data[3][row["key"]]["intrinsic_parameters"]["w_plus"] += .01
    elif change == "protocol": row["metadata"]["protocol_sha256"] = "e"*64
    elif change == "synthetic": row["metadata"]["synthetic"] = True
    elif change == "guard": data[1]["records"][4]["point_guard_noninferiority"] = True
    else: data[1]["records"][4]["guard_deltas"].pop("accuracy_mae")
    result = decide(data)
    assert result["reason"] == "incomplete_inconsistent_or_unverified_input"
    assert not result["defer_initial_axis_R3_backlog"] and result["deferred_keys"] == []


def test_K3_missing_original_reference_cannot_be_treated_as_qualified_mode():
    data = case(exploratory=True)
    data[3]["R3_axis1"].pop("original_t11_theta0")
    assert decide(data)["reason"] == "incomplete_inconsistent_or_unverified_input"
    data = case(exploratory=True); data[1]["head_noninferiority_qualified"] = True
    assert decide(data)["reason"] == "incomplete_inconsistent_or_unverified_input"


def test_duplicate_R3_coordinate_does_not_count_as_second_confirmation():
    data = case(closed_axes=(1,))
    duplicate = deepcopy(data[1]["records"][-1])
    duplicate.update(key="second_label_same_axis", native_bank=pin("another_bank"))
    data[1]["records"].append(duplicate)
    data[2][duplicate["key"]] = deepcopy(data[2]["R3_axis1"])
    data[3][duplicate["key"]] = deepcopy(data[3]["R3_axis1"])
    data[1]["rounds"].append(dict(native_bank=pin("another_bank"), deployment=pin("another_deployment"),
        cost_ledger=pin("another_cost"), expected_request=pin("another_request"),
        new_measurements=[duplicate["key"]]))
    result = decide(data)
    assert result["reason"] == "incomplete_inconsistent_or_unverified_input"
    assert "duplicate R3 parameter" in result["input_issue"]
    assert result["deferred_keys"] == []


def test_K3_working_only_guard_pass_is_not_a_both_reference_pass():
    data = case(exploratory=True)
    row = data[1]["records"][4]
    row["guard_deltas"] = {g: 0. for g in policy.GUARDS}
    # Original reference still fails; do not promote working-only feasibility.
    assert row["dual_reference_comparison"]["all_five_point_guards_nonworse_against_both"] is False
    assert decide(data)["deferred_keys"] == ["axis3"]


def test_no_promising_backlog_does_not_invent_one():
    data = case(); data[2]["axis3"]["objective"]["J"] = 1.5-1e-6
    assert decide(data)["reason"] == "no_remaining_promising_initial_axis_confirmation_to_defer"


def test_noninitial_axis_and_changed_PRIMARY_order_rejected():
    data = case(); data[1]["records"][1]["id"] = "later_axis_point"
    assert decide(data)["reason"] == "exception_is_limited_to_registered_initial_axis_backlog"
    data = case(); data[0]["parameters"].reverse()
    assert decide(data)["reason"] == "incomplete_inconsistent_or_unverified_input"
