"""Registered exploratory PRIMARY4 search on an explicitly unqualified R3 head.

The old failed screen remains failed. Only technically verified working-reference
evidence initializes this branch; every circuit is compared with BOTH original
and working theta0. No GPU launch, source physics change or acceptance occurs.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import advance_intrinsic_filtered_wang as core

CORE_SHA256 = "12d69316e2654d1ec7c84f282a53fe4ffd32c81fffbbf148f279e764e12c8299"
REGISTRATION_SHA256 = "a21ff2956caaad12fc44b6cc288563b816ee948da0a4174ab9916dc9693f8073"
DEFAULT_REGISTRATION = ROOT/"research/K3_EXPLORATORY_INTRINSIC_REGISTRATION_20261118.json"
MODE = "exploratory_verified_R3_fixed_head"
LOCK_SCHEMA = "filtered_wang_exploratory_working_reference_v1"
HISTORY_SCHEMA = "filtered_wang_exploratory_intrinsic_actual_history_v1"
NATIVE_SCHEMA = "filtered_wang_exploratory_native_requests_v1"
NEXT_SCHEMA = "filtered_wang_exploratory_next_native_request_v1"
BANK_SCHEMA = "filtered_wang_verified_exploratory_intrinsic_bank_v1"
STATE_SCHEMA = "filtered_wang_exploratory_intrinsic_local_advance_v1"
QUALIFICATION_SCHEMA = "filtered_wang_exploratory_dual_reference_qualification_v1"
local, bayes, np, sampling = core.local, core.bayes, core.np, core.sampling
require, checked, pin, write_new, digest = core.require, core.checked, core.pin, core.write_new, core.digest
score_native, GUARDS = core.score_native, core.GUARDS
_load = core._load
_circuit, _coordinates, _physical, _registry_for = core._circuit, core._coordinates, core._physical, core._registry_for
_key, _head = core._key, core._head


def _checked_core():
    require(hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest() == CORE_SHA256,
            "Reviewed intrinsic helper changed; do not silently adapt another source")


def _flags(value):
    return value.get("mode") == MODE and value.get("head_noninferiority_qualified") is False \
        and value.get("admitted_for_exploration_only") is True and value.get("accepted", False) is False \
        and all(value.get(name) is not True for name in ("qualified_for_intrinsic_search", "bridge_stage_qualified",
                                                        "final_fit_accepted", "final_identity_locked"))


def _registration(value=DEFAULT_REGISTRATION):
    receipt, registration = _load(value)
    require(receipt["sha256"] == REGISTRATION_SHA256
            and registration["schema"] == "registered_exploratory_verified_R3_fixed_head_v1"
            and registration["task"] == "3class"
            and registration["scope"] == "full_selected_DT3_C1_same_cohort_descriptive_fit"
            and registration["accepted"] is False
            and registration["new_neural_evaluations_at_registration"] == 0,
            "Exact prospective full-selected-cohort exploratory registration required")
    for name in ("method_review", "actual_independent_review", "old_failed_qualification", "old_no_lock_result", "prepared"):
        checked(registration[name])
    method = checked(registration["method_review"])
    require(method["decision"]["qualified_head_lock_claim"] is False
            and method["decision"]["claim_that_old_screen_passed"] is False
            and method["final_requirements"]["all_five_existing_native_guards_unchanged"] is True
            and method["final_requirements"]["original_and_working_reference_comparisons_required"] is True,
            "Exploration must not relabel old failure or replace the original final reference")
    return receipt, registration


def _tie_only_failed(review):
    require(review["bridge_stage_qualified"] is False
            and review["aggregate_and_paired_J_improve"] is True
            and review["all_five_guards_qualified"] is True
            and review["paired_J"]["mean"]+review["paired_J"]["SEM"] < -1e-6
            and all(stats["mean"]+stats["SEM"] <= 1e-12 for name, stats in review["paired_guards"].items()
                    if name != "tie_fraction")
            and review["paired_guards"]["tie_fraction"]["mean"] <= 1e-12
            and review["paired_guards"]["tie_fraction"]["mean"]+review["paired_guards"]["tie_fraction"]["SEM"] > 1e-12,
            "This branch requires the registered old tie-uncertainty-only failure, never a passed or differently failed screen")


def _evidence(prepared, routed, registration=DEFAULT_REGISTRATION):
    _checked_core()
    registration_pin, registered = _registration(registration)
    actual_review = checked(registered["actual_independent_review"])
    prepared_pin, route_pin, route, advance, state, auth, selected, original = core._bridge_evidence(prepared, routed)
    require(prepared_pin["sha256"] == registered["prepared"]["sha256"]
            and route_pin["sha256"] == actual_review["route"]["sha256"]
            and state[1]["task"] == "3class" and len(state[1]["image_ids"]) == 540
            and state[2]["DT_slope"] == 1.
            and state[2]["DT_offset_s"] == registered["objective"]["DT_offset_s"],
            "Exploratory reference must retain its exact actual R3 route, full target and frozen clock")
    bank = checked(selected["record"]["native_bank"])
    for name, item in (("working_reference", selected), ("original_reference", dict(record=original))):
        expected, record = registered[name], item["record"]
        native = next(row for row in bank["records"] if row["id"] == expected["native_record_id"])
        require(record["native_bank"]["sha256"] == expected["native_bank"]["sha256"] if "native_bank" in record
                else selected["record"]["native_bank"]["sha256"] == expected["native_bank"]["sha256"],
                "Registered original/working bank changed")
        require(record["id"] == expected["native_record_id"] and record["endpoints"]["sha256"] == expected["endpoints"]["sha256"]
                and native["physical_trial_identity"] == expected["physical_trial_identity"]
                and native["class_gain_spec"] == expected["class_gain_spec"]
                and _circuit(native["intrinsic_parameters"]) == expected["parameters"]
                and native["repeat_ids"] == expected["reference_repeat_ids"] == [0, 1, 2],
                "Registered working/original head, circuit, raw endpoints or physical R3 identity differs")
    rows, original_rows = selected["rebuilt"]["rows"], original["rows"]
    review = core.paired_review(state[1], rows, original_rows, state[2]["DT_offset_s"])
    _tie_only_failed(review)
    old = checked(registered["old_failed_qualification"])
    require(all(old[name] == value for name, value in review.items()), "Old failed qualification does not reproduce from actual R3")
    no_lock = checked(registered["old_no_lock_result"])
    require(no_lock["bridge_lock"] is None and no_lock["status"] == "additional_actual_confirmation_required"
            and no_lock["qualification"]["sha256"] == registered["old_failed_qualification"]["sha256"]
            and no_lock["accepted"] is False, "Preserve the strict old no-lock result")
    return registration_pin, registered, prepared_pin, route_pin, route, advance, state, auth, selected, original, review


def working_reference_freeze(prepared, routed, output, *, registration=DEFAULT_REGISTRATION):
    """Freeze an authorized experimental starting state; never issue a qualified lock."""
    rp, reg, pp, route_pin, route, advance, state, auth, selected, original, review = _evidence(prepared, routed, registration)
    pins, target, clock, _, baseline, _, sensory = state
    bank = checked(selected["record"]["native_bank"])
    native = next(row for row in bank["records"] if row["id"] == selected["record"]["id"])
    circuit, spec = _circuit(native["intrinsic_parameters"]), native["class_gain_spec"]
    output = Path(output).resolve()
    registry_pin = write_new(output/"parameter_registry.json", _registry_for(circuit, spec, "3class"))
    R0 = [row for row in selected["rebuilt"]["rows"] if row["repeat"] == 0]
    R0_pin = write_new(output/"working_R0_endpoints.json", R0)
    R0_score = write_new(output/"working_R0_score.json", score_native(target, R0, clock["DT_offset_s"], reference_rows=R0))
    reference = dict(schema=LOCK_SCHEMA, mode=MODE, task="3class", scope=local.SCOPE,
        registration_scope=reg["scope"], prepared_run=pp, target=pins["target"], reference_lock=pins["reference_lock"],
        target_sha256=target["target_sha256"], DT_offset_s=clock["DT_offset_s"], DT_slope=1.,
        original_baseline_bank=clock["native_bank"], working_reference_bank=selected["record"]["native_bank"],
        working_native_record_id=native["id"], working_physical_trial_identity=native["physical_trial_identity"],
        working_native_validation=selected["record"]["native_validation"], working_reference_repeat_ids=[0, 1, 2],
        working_R3_endpoints=selected["record"]["endpoints"], original_R3_endpoints=original["endpoints"],
        working_R0_endpoints=R0_pin, working_R0_score=R0_score, working_class_gain_spec=spec,
        working_head_sha256=_head(sensory["mapping_sha256"], spec),
        base_bridge_sha256=sensory["mapping_sha256"], base_evidence_sha256=sensory["evidence_sha256"],
        current_intrinsic_parameters=circuit, parameter_registry=registry_pin,
        geometry=clock["geometry"], native_protocol=clock["native_protocol"], paired_plan=baseline["paired_plan"],
        registration=baseline["registration"], source_route=route_pin, source_advance=route["source_advance"],
        exploratory_registration=rp, method_review=reg["method_review"], actual_independent_review=reg["actual_independent_review"],
        old_failed_qualification=reg["old_failed_qualification"], old_no_lock_result=reg["old_no_lock_result"],
        bridge_cost_ledgers=auth["costs"], source_pins=[pin(__file__), pin(core.__file__), pin(core.bridge_route.__file__),
            pin(local.__file__), pin(bayes.__file__), pin(sampling.__file__)],
        head_noninferiority_qualified=False, admitted_for_exploration_only=True, accepted=False,
        final_fit_accepted=False, final_R10_still_required=True, raw_human_upload_allowed=False,
        original_and_working_comparisons_mandatory=True, no_new_neural_runs=True)
    receipt = write_new(output/"working_reference.json", reference)
    return write_new(output/"lock_result.json", dict(schema="filtered_wang_exploratory_reference_result_v1",
        status="technically_verified_unqualified_working_reference_frozen_for_exploration", mode=MODE,
        working_reference=receipt, bridge_lock=None, old_failed_qualification=reg["old_failed_qualification"],
        old_no_lock_result=reg["old_no_lock_result"], head_noninferiority_qualified=False,
        admitted_for_exploration_only=True, accepted=False, remote_submissions=0))


def _read_lock(value):
    receipt, reference = _load(value)
    require(reference["schema"] == LOCK_SCHEMA and reference["task"] == "3class" and reference["scope"] == local.SCOPE
            and _flags(reference) and reference["final_fit_accepted"] is False
            and reference["raw_human_upload_allowed"] is False and reference["original_and_working_comparisons_mandatory"] is True,
            "An explicitly unqualified, registered exploratory working reference is required")
    for source in reference["source_pins"]:
        core._source(source)
    require(reference["source_pins"] == [pin(__file__), pin(core.__file__), pin(core.bridge_route.__file__),
            pin(local.__file__), pin(bayes.__file__), pin(sampling.__file__)], "Exploratory intake requires all reviewed method sources")
    rp, reg, pp, route_pin, route, advance, state, auth, selected, original, review = _evidence(
        reference["prepared_run"], reference["source_route"], reference["exploratory_registration"])
    target, clock, sensory = state[1], state[2], state[6]
    native = next(row for row in checked(reference["working_reference_bank"])["records"] if row["id"] == reference["working_native_record_id"])
    require(reference["working_reference_bank"]["sha256"] == selected["record"]["native_bank"]["sha256"]
            and reference["working_native_record_id"] == selected["record"]["id"]
            and reference["working_physical_trial_identity"] == native["physical_trial_identity"]
            and reference["working_native_validation"]["sha256"] == selected["record"]["native_validation"]["sha256"]
            and reference["working_class_gain_spec"] == native["class_gain_spec"]
            and reference["current_intrinsic_parameters"] == _circuit(native["intrinsic_parameters"])
            and reference["working_head_sha256"] == _head(sensory["mapping_sha256"], native["class_gain_spec"])
            and reference["working_reference_repeat_ids"] == [0, 1, 2]
            and reference["working_R3_endpoints"]["sha256"] == selected["record"]["endpoints"]["sha256"]
            and reference["original_R3_endpoints"]["sha256"] == original["endpoints"]["sha256"]
            and reference["DT_offset_s"] == clock["DT_offset_s"] and reference["DT_slope"] == 1.
            and reference["target"]["sha256"] == state[0]["target"]["sha256"] and reference["target_sha256"] == target["target_sha256"]
            and reference["reference_lock"] == state[0]["reference_lock"]
            and reference["source_advance"] == route["source_advance"]
            and reference["registration_scope"] == reg["scope"]
            and reference["original_baseline_bank"]["sha256"] == clock["native_bank"]["sha256"]
            and reference["geometry"] == clock["geometry"] and reference["native_protocol"] == clock["native_protocol"]
            and reference["base_bridge_sha256"] == sensory["mapping_sha256"] and reference["base_evidence_sha256"] == sensory["evidence_sha256"]
            and reference["paired_plan"] == state[4]["paired_plan"] and reference["registration"] == state[4]["registration"]
            and reference["bridge_cost_ledgers"] == auth["costs"], "Exploratory working reference lost its actual physical ancestry")
    for name in ("old_failed_qualification", "old_no_lock_result", "method_review", "actual_independent_review"):
        require(reference[name] == reg[name], "Failed screen/review provenance changed")
    require(checked(reference["working_R3_endpoints"]) == selected["rebuilt"]["rows"]
            and checked(reference["original_R3_endpoints"]) == original["rows"], "Actual original/working raw R3 changed")
    registry = checked(reference["parameter_registry"])
    require(registry == _registry_for(native["intrinsic_parameters"], native["class_gain_spec"], "3class"),
            "Prospective PRIMARY4 registry/bounds/center changed")
    R0 = [row for row in selected["rebuilt"]["rows"] if row["repeat"] == 0]
    require(checked(reference["working_R0_endpoints"]) == R0
            and checked(reference["working_R0_score"]) == score_native(target, R0, reference["DT_offset_s"], reference_rows=R0),
            "Actual working R0 cannot be replaced by a phantom observation")
    return receipt, reference, target, registry


def _matched(rows, repeats):
    return [row for row in rows if row["repeat"] in repeats]


def comparison_report(target, rows, reference, *, original_rows=None, working_rows=None):
    """Actual paired scalar and five-guard reports against both immutable theta0s."""
    repeats = sorted({row["repeat"] for row in rows})
    original = _matched(checked(reference["original_R3_endpoints"]) if original_rows is None else original_rows, repeats)
    working = _matched(checked(reference["working_R3_endpoints"]) if working_rows is None else working_rows, repeats)
    result = {}
    for name, left in (("original_t11_theta0", original), ("working_head_theta0", working)):
        baseline = score_native(target, left, reference["DT_offset_s"], reference_rows=left)
        score = score_native(target, rows, reference["DT_offset_s"], reference_rows=left)
        require(score["actual_native_objective"] and score["repeats"] == repeats, "Actual complete paired endpoints required")
        result[name] = dict(candidate=score, reference=baseline,
            J_delta=score["objective"]["J"]-baseline["objective"]["J"],
            guard_deltas={name: score["metrics"][name]-baseline["metrics"][name] for name in GUARDS})
    return dict(schema="filtered_wang_exploratory_dual_reference_actual_score_v1", comparisons=result,
        all_five_point_guards_nonworse_against_both=all(value <= 1e-12 for item in result.values() for value in item["guard_deltas"].values()),
        head_noninferiority_qualified=False, accepted=False)


def _paired_against(target, rows, reference_rows, offset):
    repeats = sorted({row["repeat"] for row in rows})
    require(repeats in (list(range(3)), list(range(10))), "Promotion review requires actual complete R3 or R10")
    candidate = score_native(target, rows, offset, reference_rows=reference_rows)
    reference = score_native(target, reference_rows, offset, reference_rows=reference_rows)
    per_repeat = []
    for rep in repeats:
        left = [row for row in reference_rows if row["repeat"] == rep]
        right = [row for row in rows if row["repeat"] == rep]
        lscore, rscore = score_native(target, left, offset, reference_rows=left), score_native(target, right, offset, reference_rows=left)
        require(lscore["actual_native_objective"] and rscore["actual_native_objective"], "Every paired repeat requires measurable native DT")
        per_repeat.append(dict(repeat=rep, candidate=rscore, reference=lscore,
            J_delta=rscore["objective"]["J"]-lscore["objective"]["J"],
            guard_deltas={name:rscore["metrics"][name]-lscore["metrics"][name] for name in GUARDS}))
    J = core._stats([item["J_delta"] for item in per_repeat])
    guards = {name:core._stats([item["guard_deltas"][name] for item in per_repeat]) for name in GUARDS}
    aggregate_J = candidate["objective"]["J"]-reference["objective"]["J"]
    aggregate_guards = {name:candidate["metrics"][name]-reference["metrics"][name] for name in GUARDS}
    resolved = aggregate_J < -1e-6 and J["mean"]+J["SEM"] < -1e-6 and all(
        aggregate_guards[name] <= 1e-12 and guards[name]["mean"]+guards[name]["SEM"] <= 1e-12 for name in GUARDS)
    design = sampling.describe(rows, expected_image_ids=target["image_ids"], expected_repeat_ids=repeats)
    require(design["complete_endpoint_coverage"] and design["all_images_have_distinct_actual_streams_across_repeats"],
            "Promotion requires full coverage and distinct actual paired seed/slot streams")
    return dict(aggregate_candidate=candidate, aggregate_reference=reference, aggregate_J_delta=aggregate_J,
        aggregate_guard_deltas=aggregate_guards, paired_J=J, paired_guards=guards, per_repeat=per_repeat,
        sampling_design=design, unchanged_five_guard_and_mean_plus_SEM_rules_passed=resolved,
        both_HH_components_within_bounds=all(value <= 1. for value in candidate["objective"]["normalized"].values()))


def review_promotion(target, candidate_rows, original_rows, working_rows, offset):
    """Dual-reference R3/R10 screen; this function never grants final acceptance."""
    original = _paired_against(target, candidate_rows, original_rows, offset)
    working = _paired_against(target, candidate_rows, working_rows, offset)
    qualified = all(item["unchanged_five_guard_and_mean_plus_SEM_rules_passed"] for item in (original, working))
    return dict(schema=QUALIFICATION_SCHEMA, task=target["task"], target_sha256=target["target_sha256"],
        original_t11_theta0=original, working_head_theta0=working,
        aggregate_candidate=working["aggregate_candidate"], aggregate_reference=working["aggregate_reference"],
        dual_reference_R3_qualified=qualified and working["aggregate_candidate"]["repeats"] == [0,1,2],
        dual_reference_all_promotion_guards_passed=qualified,
        both_HH_components_within_bounds=working["both_HH_components_within_bounds"],
        eligible_for_final_R10_review=qualified and working["both_HH_components_within_bounds"]
            and working["aggregate_candidate"]["repeats"] == [0,1,2],
        head_noninferiority_qualified=False, admitted_for_exploration_only=True, accepted=False,
        final_fit_accepted=False, final_single_identity_R10_still_required=True,
        uncertainty_note="Descriptive paired mean+SEM under actual sampling design; no independent-human holdout claim.")


# Transparent source adapter: compile only these reviewed functions into a NEW
# namespace. Public mode, schemas and ancestry names remain explicitly new.
# No old qualified intake is called, no R3_LOCK constant is rebound, and no
# qualification flag is changed to true. The frozen source hash is checked.
TOKENS = {
    "reference_selected_physical_trial_identity":"reference_working_physical_trial_identity",
    "selected_R3_reference_endpoints":"original_R3_endpoints",
    "selected_reference_repeat_ids":"working_reference_repeat_ids",
    "selected_reference_bank":"working_reference_bank",
    "selected_physical_trial_identity":"working_physical_trial_identity",
    "selected_native_validation":"working_native_validation",
    "selected_native_record_id":"working_native_record_id",
    "selected_class_gain_spec":"working_class_gain_spec",
    "selected_head_sha256":"working_head_sha256",
    "selected_R3_endpoints":"working_R3_endpoints", "selected_R0_endpoints":"working_R0_endpoints",
    "selected_R0_score":"working_R0_score", "bridge_lock":"working_reference",
    "baseline_selected_replay":"baseline_working_replay", "reference-selected-head":"reference-working-head",
    "actual_selected_bridge_R3_repeat0":"actual_exploratory_working_R3_repeat0",
    "selected_bridge_R3":"exploratory_working_R3", "selected_head_fixed":"working_head_fixed",
    "R0_reused_from_actual_selected_R3":"R0_reused_from_actual_working_R3",
    "filtered_wang_intrinsic_execution_binding_v1":"filtered_wang_exploratory_execution_binding_v1",
    "filtered_wang_intrinsic_trial_native_validation_v1":"filtered_wang_exploratory_intrinsic_trial_native_validation_v1",
    "filtered_wang_intrinsic_R3_qualification_v1":QUALIFICATION_SCHEMA,
    "filtered_wang_intrinsic_primary_proposal_policy_v1":"filtered_wang_exploratory_primary_proposal_policy_v1",
    "bridge_stage_qualified":"dual_reference_R3_qualified",
    "reference_mode":"mode",
}
REUSED = ("_metadata", "_native_template", "_native_ancestry", "_request", "_verify_bank", "_history", "_pending",
          "_R3_noise", "_diagnostic_axis", "_plan", "_emit", "propose", "ingest")


def _adapt_source(name):
    source = inspect.getsource(getattr(core, name))
    for before, after in sorted(TOKENS.items(), key=lambda item:-len(item[0])):
        source = source.replace(before, after)
    if name == "_native_template":
        old = '    return native\n'
        require(source.count(old) == 1, "Native template adapter no longer matches reviewed function")
        source = source.replace(old, '    native.update(mode=MODE, head_noninferiority_qualified=False, admitted_for_exploration_only=True, exploratory_registration_sha256=lock["exploratory_registration"]["sha256"])\n    return native\n')
    if name == "_verify_bank":
        source = source.replace('mode in (R3_LOCK, RETAINED_LOCK)', 'mode == MODE')
        source = source.replace('[0] if mode == RETAINED_LOCK else ', '')
        source = source.replace('if repeats == [0] or lock.get("mode", R3_LOCK) == RETAINED_LOCK:', 'if repeats == [0]:')
    if name == "_R3_noise":
        source = source.replace('if lock.get("mode", R3_LOCK) == R3_LOCK:', 'if lock["mode"] == MODE:')
    if name == "ingest":
        source = source.replace('if record["repeat_ids"] == [0] and record["point_guard_noninferiority"]',
            'if record["repeat_ids"] == [0] and (record["point_guard_noninferiority"] or not any(record["coordinates"]))')
    if name in ("_emit", "propose"):
        source = source.replace('decision=decision, accepted=False',
            'decision=decision, mode=MODE, head_noninferiority_qualified=False, admitted_for_exploration_only=True, accepted=False')
    return source


def _namespace():
    _checked_core()
    namespace = dict(vars(core))
    namespace.update(globals())
    namespace["VALIDATION_FLAGS"] = tuple(value.replace("baseline_selected_replay", "baseline_working_replay") for value in core.VALIDATION_FLAGS)
    for name in REUSED:
        exec(compile(_adapt_source(name), __file__+"::checked_adapter::"+name, "exec"), namespace)
    raw_verify, raw_history, raw_plan, raw_request, raw_emit = [namespace[name] for name in ("_verify_bank", "_history", "_plan", "_request", "_emit")]
    def verify(receipt, lock_pin, lock, target, registry):
        bank = checked(receipt)
        require(_flags(bank), "Exploratory collector cannot claim a qualified head or omit its mode")
        require(_flags(bank["source_identity"]), "Exploratory native identity flags differ")
        require(bank["source_identity"]["exploratory_registration_sha256"] == lock["exploratory_registration"]["sha256"]
                and bank["exploratory_registration"] == lock["exploratory_registration"],
                "Actual execution lost prospective registration binding")
        result = raw_verify(receipt, lock_pin, lock, target, registry)
        for record in result["records"]:
            validation = checked(record["native_validation"])
            require(_flags(validation) and validation["exploratory_registration_sha256"] == lock["exploratory_registration"]["sha256"],
                    "Exploratory trial validation lost registration or falsely qualified the head")
            report = comparison_report(target, record["rows"], lock)
            record["dual_reference_comparison"] = report
            record["point_guard_noninferiority"] = report["all_five_point_guards_nonworse_against_both"]
        return result
    def history(value, lock_pin, lock, target, registry):
        result = raw_history(value, lock_pin, lock, target, registry)
        for record in result[1]["records"]:
            require(record["dual_reference_comparison"] == comparison_report(target, checked(record["endpoints"]), lock),
                    "Historical original/working comparison changed")
        require(_flags(result[1]), "History must retain explicit exploratory status")
        _verify_round_accounting(result[1], result[2], lock)
        return result
    def request(*args, **kwargs):
        return dict(raw_request(*args, **kwargs), mode=MODE, head_noninferiority_qualified=False, admitted_for_exploration_only=True)
    def plan(lock_pin, lock, target, registry, state, collections, output, **kwargs):
        def paired(target, rows, working, offset):
            require(working == checked(lock["working_R3_endpoints"]), "Promotion baseline must equal immutable working R3")
            return review_promotion(target, rows, checked(lock["original_R3_endpoints"]), working, offset)
        namespace["paired_review"] = paired
        envelope, decision = raw_plan(lock_pin, lock, target, registry, state, collections, output, **kwargs)
        decision.update(mode=MODE, head_noninferiority_qualified=False, admitted_for_exploration_only=True,
            original_and_working_promotion_guards_required=True, old_failed_qualification=lock["old_failed_qualification"],
            Bayesian_acquisition_guard_reference="working_head_theta0; original reference is separately checked on all actual points and mandatory for promotion")
        return envelope, decision
    namespace.update(_seed_history=_seed_history, _read_lock=_read_lock, _verify_bank=verify, _history=history,
        _request=request, _plan=plan)
    return namespace


def _verify_round_accounting(history, collections, lock):
    """Recompute failed adaptive rounds/radius from actual costs and outcomes."""
    center = next(record for record in history["records"] if record["repeat_ids"] == [0] and not any(record["coordinates"]))
    records, radius, plateau = [center], 1., 0
    def best(points):
        return min(checked(record["score"])["objective"]["J"] for record in points
                   if record["repeat_ids"] == [0] and (record["point_guard_noninferiority"] or not any(record["coordinates"])))
    for event in history["rounds"]:
        collection = collections[event["native_bank"]["sha256"]]
        envelope = checked(event["expected_request"])
        require(envelope["schema"] == NEXT_SCHEMA and _flags(envelope)
                and envelope["native_request"] == collection["request"], "Actual round must retain its exact exploratory request")
        before = best(records)
        new = [record for record in history["records"] if record["key"] not in {r["key"] for r in records}
               and record["native_bank"]["sha256"] == event["native_bank"]["sha256"]]
        require(event["new_measurements"] == [record["key"] for record in new], "Actual round measurement accounting changed")
        records.extend(new)
        after = best(records)
        adaptive = envelope["kind"] in ("focused_intrinsic_R1_step", "intrinsic_Bayesian_R1_step")
        failed = False
        if envelope["kind"] == "focused_intrinsic_R1_step":
            predicted = envelope["diagnostics"]["predicted_improvement"]
            require(np.isfinite(predicted) and predicted > 0, "A focused step needs a positive planning prediction")
            gain = envelope["diagnostics"]["anchor_J"]-collection["records"][1]["score_value"]["objective"]["J"]
            failed = gain < .25*predicted
            if failed:
                radius = max(.125, radius*.5)
        improved = after < before-1e-6
        plateau = 0 if improved else plateau+int(adaptive)
        expected = dict(actual_best_five_guard_R1_J_before=before, actual_best_five_guard_R1_J_after=after,
            actual_five_guard_R1_progress=improved, adaptive_improvement_attempt=adaptive,
            diagnostic_or_initial_design_not_counted_as_failed_improvement=not adaptive,
            failed_prediction=failed, trust_radius=radius)
        require(all(event[name] == value for name,value in expected.items()), "Actual adaptive progress/cost round changed")
    require(history["plateau_rounds"] == plateau and history["trust_radius"] == radius,
            "Actual failed-round limit or trust radius cannot be reset by editing history")


def _seed_history(lock_pin, lock, registry):
    target = checked(lock["target"])
    report = comparison_report(target, checked(lock["working_R0_endpoints"]), lock)
    metadata = _namespace()["_metadata"](lock, [0], lock["working_native_validation"]["sha256"])
    record = dict(id="reference-working-head", key=_key(lock["current_intrinsic_parameters"], [0], lock["working_head_sha256"]),
        parameters=lock["current_intrinsic_parameters"], coordinates=[0.]*4, repeat_ids=[0],
        class_gain_spec=lock["working_class_gain_spec"], score=lock["working_R0_score"], endpoints=lock["working_R0_endpoints"],
        native_bank=lock["working_reference_bank"], native_validation=lock["working_native_validation"], metadata=metadata,
        guard_deltas=dict.fromkeys(GUARDS, 0.), point_guard_noninferiority=report["all_five_point_guards_nonworse_against_both"],
        dual_reference_comparison=report, source_kind="actual_exploratory_working_R3_repeat0",
        R0_reused_from_actual_working_R3=True, R0_reused_from_actual_selected_reference=False)
    return dict(schema=HISTORY_SCHEMA, task="3class", scope=local.SCOPE, working_reference=lock_pin,
        working_head_sha256=lock["working_head_sha256"], target_sha256=lock["target_sha256"], registry_sha256=registry["registry_sha256"],
        records=[record], rounds=[], next_request=None, trust_radius=1., plateau_rounds=0,
        bridge_cost_ancestry=lock["bridge_cost_ledgers"], mode=MODE, head_noninferiority_qualified=False,
        admitted_for_exploration_only=True, accepted=False, final_identity_locked=False)


def _history(*args, **kwargs):
    return _namespace()["_history"](*args, **kwargs)


def _native_ancestry(*args, **kwargs):
    return _namespace()["_native_ancestry"](*args, **kwargs)


def _request(*args, **kwargs):
    return _namespace()["_request"](*args, **kwargs)


def _verify_bank(*args, **kwargs):
    return _namespace()["_verify_bank"](*args, **kwargs)


def propose(bridge_lock, output, *, history=None, pending_requests=(), seed=0):
    return _namespace()["propose"](bridge_lock, output, history=history, pending_requests=pending_requests, seed=seed)


def ingest(bridge_lock, bank, history, expected_request, output, *, pending_requests=(), seed=0):
    return _namespace()["ingest"](bridge_lock, bank, history, expected_request, output, pending_requests=pending_requests, seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freezing = sub.add_parser("lock", aliases=["working_reference_freeze"])
    freezing.add_argument("--prepared", type=Path, required=True)
    freezing.add_argument("--route", type=Path, required=True)
    freezing.add_argument("--registration", type=Path, default=DEFAULT_REGISTRATION)
    freezing.add_argument("--mode", choices=[MODE], default=MODE)
    freezing.add_argument("--output", type=Path, required=True)
    for name in ("propose", "ingest"):
        command = sub.add_parser(name)
        command.add_argument("--bridge-lock", "--working-reference", dest="bridge_lock", type=Path, required=True)
        command.add_argument("--history", type=Path, required=name == "ingest")
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--pending-request", type=Path, nargs="*", default=())
        command.add_argument("--seed", type=int, default=0)
        if name == "ingest":
            command.add_argument("--bank", type=Path, required=True)
            command.add_argument("--expected-request", type=Path, required=True)
    args = parser.parse_args()
    if args.command in ("lock", "working_reference_freeze"):
        result = working_reference_freeze(args.prepared, args.route, args.output, registration=args.registration)
    elif args.command == "propose":
        result = propose(args.bridge_lock, args.output, history=args.history, pending_requests=args.pending_request, seed=args.seed)
    else:
        result = ingest(args.bridge_lock, args.bank, args.history, args.expected_request, args.output,
                        pending_requests=args.pending_request, seed=args.seed)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
