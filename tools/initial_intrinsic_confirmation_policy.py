"""Prospective, pure scheduling exception for the initial PRIMARY4 design.

Call only AFTER the frozen intrinsic/exploratory readers have reauthenticated
the history, scores, reviews and submission inventory. This module checks their
JSON structure and consistency; it does not authenticate artifact hashes, read
files, fit a response, propose coordinates, or approve a scientific result.

Two failed initial-axis R3 confirmations are a scheduling trigger, NOT a fit
cap. The only permitted effect is to defer the remaining guard-failing initial
axis backlog while the caller considers ONE novel bounded joint R1. The caller
must still establish a positive bounded proposal and register it prospectively.
Subsequent novel-point confirmations, useful guard-passing R1 confirmations,
plateau review, all five guards, HH, K3's BOTH references and final R10 retain
their existing priority/rules. This helper never edits a registered request.
R3 repeats add conditional noise information at an existing coordinate, not a
sixth design point. A feasible R1 point is not a confirmed R3 incumbent.
"""

from __future__ import annotations

import math
from collections.abc import Mapping


PRIMARY = ("excitatory_tau_ms", "inhibitory_tau_ms", "w_plus", "inhibition_scale")
GUARDS = ("accuracy_mae", "choice_jsd", "max_response_bias", "tie_fraction", "timeout_fraction")
SCOPE = "filtered_DT3_C1_full_cohort_fit"
SCHEMA = "initial_intrinsic_confirmation_deferral_v1"
HISTORY = "filtered_wang_intrinsic_actual_history_v1"
EXPLORATORY_HISTORY = "filtered_wang_exploratory_intrinsic_actual_history_v1"
REVIEW = "filtered_wang_intrinsic_R3_qualification_v1"
DUAL_REVIEW = "filtered_wang_exploratory_dual_reference_qualification_v1"
_TOL = 1e-9


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    _require(type(value) in (int, float) and math.isfinite(value), "finite numerical value required")
    return float(value)


def _pin(value):
    _require(isinstance(value, Mapping) and isinstance(value.get("path"), str)
             and bool(value["path"]) and isinstance(value.get("sha256"), str)
             and len(value["sha256"]) == 64
             and all(c in "0123456789abcdef" for c in value["sha256"]), "artifact pin required")


def _coordinates(row):
    values = row["coordinates"]
    _require(isinstance(values, (list, tuple)) and len(values) == 4, "PRIMARY4 coordinates required")
    return tuple(_number(v) for v in values)


def _same(left, right):
    return all(abs(a-b) <= _TOL for a, b in zip(left, right))


def _center(point):
    return all(v == 0 for v in point)


def _axis(point):
    # Exact off-axis zeroes are emitted by the registered initial design.
    nonzero = [i for i, v in enumerate(point) if v != 0]
    return nonzero[0] if len(nonzero) == 1 and abs(point[nonzero[0]]) > _TOL else None


def _guard_flag(row, exploratory):
    _require(type(row["point_guard_noninferiority"]) is bool, "actual point guard flag required")
    deltas = row["guard_deltas"]
    _require(set(deltas) == set(GUARDS), "all five separate guard deltas required")
    working_pass = all(_number(deltas[name]) <= 1e-12 for name in GUARDS)
    if exploratory:
        dual = row["dual_reference_comparison"]
        _require(set(dual["comparisons"]) == {"original_t11_theta0", "working_head_theta0"}
                 and type(dual["all_five_point_guards_nonworse_against_both"]) is bool,
                 "K3 requires the original AND working reference comparison")
        passed = dual["all_five_point_guards_nonworse_against_both"]
        _require(not passed or working_pass, "dual guard pass contradicts a working-reference guard")
    else:
        passed = working_pass
    _require(row["point_guard_noninferiority"] is passed, "point guard summary contradicts actual guard deltas")
    return passed


def decide_initial_axis_deferral(registry, history, scores_by_key, r3_reviews_by_key, *,
                                pending=(), submission_state="unknown", finalist=False):
    """Return an audit decision, never a proposal, score, or acceptance.

    ``scores_by_key`` and ``r3_reviews_by_key`` are already reauthenticated JSON
    bodies indexed by actual history record key, not their on-disk pins. Reviews
    use the unchanged intrinsic or exploratory dual-reference schemas. ``pending``
    contains the caller's actual registered native reservations. An explicit
    ``submission_state='clear'`` means its authoritative submission reconciliation
    found no active or ambiguous submission. The default is deliberately unknown.
    ``history.next_request`` alone is merely prospective, not evidence that a job
    is submitted or clear; returning True does not cancel or replace that file.

    Ineligible or malformed inputs fail closed with a reason and no deferred keys.
    Artifact/native proof admission remains the caller's responsibility.
    """
    result = dict(schema=SCHEMA, defer_initial_axis_R3_backlog=False,
        reason="not_evaluated", deferred_keys=[], closed_initial_axis_R3_keys=[],
        accepted=False, final_identity_locked=False, proposal_created=False,
        actual_measurement_required=True, scientific_guards_changed=False,
        caller_must_authenticate_inputs=True,
        preserved_requirements=["all_five_guards", "HH_components", "paired_R3",
                                "K3_original_and_working_references", "independent_final_R10"],
        scheduling_trigger_is_not_a_fit_cap=True)

    def decline(reason):
        result["reason"] = reason
        return result

    try:
        _require(type(finalist) is bool, "explicit finalist state required")
        if finalist or history.get("accepted") is True or history.get("final_identity_locked") is True:
            return decline("finalist_or_final_review_takes_priority")
        if submission_state != "clear":
            return decline("active_or_unknown_submission_must_be_reconciled")
        _require(isinstance(pending, (list, tuple)), "registered pending reservation sequence required")
        if pending:
            return decline("actual_pending_native_measurement_takes_priority")
        _require(history["schema"] in (HISTORY, EXPLORATORY_HISTORY)
                 and history["scope"] == SCOPE and history["task"] in ("3class", "4class")
                 and history["accepted"] is False and history["final_identity_locked"] is False,
                 "actual full-cohort intrinsic history required")
        _require(type(history["plateau_rounds"]) is int and history["plateau_rounds"] >= 0,
                 "actual plateau counter required")
        if history["plateau_rounds"] >= 2:
            return decline("two_failed_adaptive_rounds_require_bottleneck_review")
        exploratory = history["schema"] == EXPLORATORY_HISTORY
        if exploratory:
            _require(history["task"] == "3class" and history["mode"] == "exploratory_verified_R3_fixed_head"
                     and history["head_noninferiority_qualified"] is False
                     and history["admitted_for_exploration_only"] is True, "unchanged exploratory mode required")
        head = history["working_head_sha256" if exploratory else "selected_head_sha256"]
        _require(registry["schema"] == "targeted_wang_parameter_registry_v1"
                 and registry["phase"] == "intrinsic" and registry["task"] == history["task"]
                 and tuple(p["name"] for p in registry["parameters"]) == PRIMARY,
                 "registered PRIMARY4 order required")
        records = history["records"]
        _require(isinstance(records, list) and records, "actual records required")
        _require(len({r["key"] for r in records}) == len(records), "duplicate actual record key")
        points, scores, guards = {}, {}, {}
        identity = None
        for row in records:
            point = points[row["key"]] = _coordinates(row)
            tier = row["repeat_ids"]
            _require(tier in ([0], [0, 1, 2]), "actual R1 or complete R3 tier required")
            m = row["metadata"]
            _require(m["schema"] == "native_targeted_wang_measurement_v1"
                     and all(m[k] is True for k in ("actual_native_measurement", "native_validated", "native_controls_eligible"))
                     and m["synthetic"] is False and m["fantasy"] is False
                     and m["task"] == history["task"] and m["scope"] == SCOPE
                     and m["target_sha256"] == history["target_sha256"] and m["bridge_sha256"] == head
                     and m["repeat_ids"] == tier and m["neurons"] == (3000 if history["task"] == "3class" else 4000)
                     and m["stimulus_duration_ms"] == 500 and m["threshold_hz"] == 25,
                     "matching actual current native measurement required")
            physical = (m["geometry_sha256"], m["protocol_sha256"], row["class_gain_spec"])
            if identity is None:
                identity = physical
            _require(physical == identity, "mixed geometry, protocol or fixed input head")
            for name in ("native_bank", "native_validation", "endpoints", "score"):
                _pin(row[name])
            _require(m["native_validation_sha256"] == row["native_validation"]["sha256"], "validation pin differs")
            for value, parameter in zip(point, registry["parameters"]):
                actual = _number(row["parameters"][parameter["name"]])
                expected = _number(parameter["center"])+value*_number(parameter["step"])
                _require(parameter["step"] > 0 and abs(actual-expected) <= _TOL
                         and _number(parameter["lower"])-_TOL <= actual <= _number(parameter["upper"])+_TOL,
                         "registered coordinates differ from actual bounded parameters")
            s = scores_by_key[row["key"]]
            _require(s["schema"] == "filtered_wang_accuracy_DT_native_score_v1"
                     and s["actual_native_objective"] is True and s["complete_coverage"] is True
                     and s["task"] == history["task"] and s["target_sha256"] == history["target_sha256"]
                     and s["repeats"] == tier, "matching actual native score required")
            scores[row["key"]] = _number(s["objective"]["J"])
            guards[row["key"]] = _guard_flag(row, exploratory)
        r1 = [r for r in records if r["repeat_ids"] == [0]]
        for i, row in enumerate(r1):
            _require(not any(_same(points[row["key"]], points[old["key"]]) for old in r1[:i]),
                     "duplicate R1 coordinates cannot count as an independent design")
        if len(r1) > 5:
            return decline("subsequent_novel_R1_points_keep_existing_confirmation_priority")
        if len(r1) != 5:
            return decline("complete_center_plus_four_axis_R1_design_required")
        centers = [r for r in r1 if _center(points[r["key"]])]
        if len(centers) != 1:
            return decline("one_exact_measured_center_required")
        axes = [r for r in r1 if r is not centers[0]]
        axis_indices = [_axis(points[r["key"]]) for r in axes]
        if None in axis_indices or set(axis_indices) != set(range(4)):
            return decline("four_independent_initial_PRIMARY4_axes_required")
        if any(not r["id"].startswith("initial_primary_axes_R1-") for r in axes):
            return decline("exception_is_limited_to_registered_initial_axis_backlog")
        result["initial_R1_design"] = dict(unique_points=5, centered_rank=4, axes=list(PRIMARY))
        closed_events = {}
        for event in history["rounds"]:
            for name in ("native_bank", "deployment", "cost_ledger", "expected_request"):
                _pin(event[name])
            bank = event["native_bank"]["sha256"]
            _require(bank not in closed_events, "duplicate closed native bank")
            closed_events[bank] = set(event["new_measurements"])
        confirmed = set()
        for row in records:
            if row["repeat_ids"] != [0, 1, 2] or _center(points[row["key"]]):
                continue
            matches = [r for r in axes if _same(points[r["key"]], points[row["key"]])
                       and r["parameters"] == row["parameters"]]
            _require(len(matches) == 1, "R3 must match an actual initial-axis R1 identity")
            _require(row["key"] in closed_events.get(row["native_bank"]["sha256"], set()),
                     "R3 needs an actual closed ingested native round")
            review = r3_reviews_by_key[row["key"]]
            _require(review["schema"] == (DUAL_REVIEW if exploratory else REVIEW)
                     and review["task"] == history["task"] and review["target_sha256"] == history["target_sha256"]
                     and review["working_head_sha256" if exploratory else "selected_head_sha256"] == head
                     and review["intrinsic_parameters"] == row["parameters"]
                     and type(review["eligible_for_final_R10_review"]) is bool
                     and type(review["both_HH_components_within_bounds"]) is bool,
                     "matching unchanged actual R3 qualification review required")
            if exploratory:
                _require(type(review["dual_reference_all_promotion_guards_passed"]) is bool
                         and all(type(review[n]["unchanged_five_guard_and_mean_plus_SEM_rules_passed"]) is bool
                                 for n in ("original_t11_theta0", "working_head_theta0")),
                         "both original and working paired R3 reviews required")
            if review["eligible_for_final_R10_review"]:
                return decline("actual_R3_finalist_takes_priority")
            _require(matches[0]["key"] not in confirmed, "duplicate R3 parameter identity")
            confirmed.add(matches[0]["key"])
            result["closed_initial_axis_R3_keys"].append(row["key"])
        if len(confirmed) < 2:
            return decline("two_distinct_actual_closed_initial_axis_R3_failures_required")
        promising = [r for r in axes if r["key"] not in confirmed
                     and scores[r["key"]] < scores[centers[0]["key"]]-1e-6]
        if any(guards[r["key"]] for r in promising):
            return decline("useful_guard_passing_R1_retains_R3_priority")
        if not promising:
            return decline("no_remaining_promising_initial_axis_confirmation_to_defer")
        result.update(defer_initial_axis_R3_backlog=True,
                      reason="two_closed_initial_axis_R3_failures_prefer_one_novel_bounded_joint_R1",
                      deferred_keys=sorted(r["key"] for r in promising))
        return result
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        result["input_issue"] = str(exc)
        return decline("incomplete_inconsistent_or_unverified_input")
