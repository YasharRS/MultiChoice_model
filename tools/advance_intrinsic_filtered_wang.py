"""Prepare the intrinsic PRIMARY4 loop after a measured, qualified R3 bridge.

Only actual full-corpus native endpoints are scored. The selected class head,
human target, additive DT offset and unit slope remain fixed. This module never
launches a GPU or treats a surrogate prediction as a scientific result.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import fields
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_variable] = "1"
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from behavioral.research import filtered_wang_bayesian as bayes
from behavioral.research import native_sampling_design as sampling
from behavioral.research import targeted_wang_search as local
from behavioral.research.filtered_wang_target import score_native
from decision.synaptic_precision import SynapticCircuit
from tools import advance_filtered_native_wang as bridge_advance
from tools import route_filtered_wang_bayesian as bridge_route
from tools.filtered_wang_native import digest, validate_gain_spec
from tools.run_filtered_native_wang import checked, pin, require, write_new


LOCK_SCHEMA = "filtered_wang_intrinsic_bridge_lock_v1"
QUALIFICATION_SCHEMA = "filtered_wang_bridge_R3_independent_qualification_v1"
HISTORY_SCHEMA = "filtered_wang_intrinsic_actual_history_v1"
NATIVE_SCHEMA = "filtered_wang_intrinsic_native_requests_v1"
NEXT_SCHEMA = "filtered_wang_intrinsic_next_native_request_v1"
BANK_SCHEMA = "filtered_wang_verified_intrinsic_bank_v1"
STATE_SCHEMA = "filtered_wang_intrinsic_local_advance_v1"
R3_LOCK = "qualified_R3_selected_bridge"
RETAINED_LOCK = "retained_reference_after_bounded_no_gain"
GUARDS = bayes.GUARDS
VALIDATION_FLAGS = ("kinetic_and_dual_gpu_replay_passed", "runtime_schedule_and_parameters_verified",
    "strict_25_hz_redecoded", "seed_slot_and_full_coverage_verified", "baseline_selected_replay_passed")
DERIVED = {"w_minus", "effective_w_plus", "effective_w_minus"}


def _load(value):
    return bridge_advance._load(value)


def _source(receipt):
    require(pin(receipt["path"])["sha256"] == receipt["sha256"], "Pinned intrinsic source changed")


def _circuit(parameters):
    require(isinstance(parameters, dict), "Canonical physical intrinsic circuit required")
    names = {field.name for field in fields(SynapticCircuit)}
    require(set(parameters) == names | DERIVED, "Physical aliases, omitted fields or independent w_minus are forbidden")
    result = SynapticCircuit(**{name: parameters[name] for name in names}).to_dict()
    require(result == parameters, "Derived intrinsic coefficients must match the actual physical circuit")
    return result


def _head(base_bridge_sha256, class_spec):
    return digest(dict(base_bridge_sha256=base_bridge_sha256, class_gain_spec=class_spec))


def _registry_for(circuit, spec, task):
    center = {name: value for name, value in _circuit(circuit).items() if name not in DERIVED}
    center.update({f"class_log_gain_v{i+1}": value for i, value in enumerate(spec["coordinates"])})
    return local.parameter_registry(task, "intrinsic", center=center)


def _locked_physics(lock, native_record):
    require(lock["selected_class_gain_spec"] == native_record["class_gain_spec"]
            and lock["current_intrinsic_parameters"] == _circuit(native_record["intrinsic_parameters"])
            and lock["selected_physical_trial_identity"] == native_record["physical_trial_identity"]
            and lock["selected_head_sha256"] == _head(lock["base_bridge_sha256"], native_record["class_gain_spec"]),
            "The fixed intrinsic center must be the actual selected-head physical R3 circuit, never a neutral-head archive")


def _coordinates(parameters, registry):
    parameters = _circuit(parameters)
    point = dict(registry["fixed_parameters"])
    point.update({name: value for name, value in parameters.items() if name not in DERIVED})
    return local.normalized_coordinates(point, registry)


def _physical(registry, coordinates):
    point = local.physical_parameters(registry, coordinates)
    names = {field.name for field in fields(SynapticCircuit)}
    return SynapticCircuit(**{name: point[name] for name in names}).to_dict()


def _stats(values):
    require(values and all(math.isfinite(value) for value in values), "Finite actual paired repeat deltas required")
    variance = statistics.variance(values) if len(values) > 1 else 0.
    return dict(values=list(values), mean=statistics.fmean(values), SD=math.sqrt(variance),
                SEM=math.sqrt(variance/len(values)), single_repeat_variance=variance)


def paired_review(target, candidate_rows, reference_rows, offset, *, minimum_improvement=1e-6):
    """Computable five-guard qualification, with descriptive noise diagnostics."""
    candidate = score_native(target, candidate_rows, offset, reference_rows=reference_rows)
    reference = score_native(target, reference_rows, offset, reference_rows=reference_rows)
    require(candidate["repeats"] == reference["repeats"] == [0, 1, 2]
            and candidate["actual_native_objective"] and reference["actual_native_objective"],
            "Complete actual paired R3 is required for intrinsic-stage qualification")
    per_repeat, J_deltas, guard_deltas = [], [], {name: [] for name in GUARDS}
    for rep in (0, 1, 2):
        left_rows = [row for row in reference_rows if row["repeat"] == rep]
        right_rows = [row for row in candidate_rows if row["repeat"] == rep]
        left = score_native(target, left_rows, offset, reference_rows=left_rows)
        right = score_native(target, right_rows, offset, reference_rows=left_rows)
        require(left["actual_native_objective"] and right["actual_native_objective"],
                "Every actual repeat needs measurable native DT cells")
        delta = right["objective"]["J"]-left["objective"]["J"]
        guards = {name: right["metrics"][name]-left["metrics"][name] for name in GUARDS}
        J_deltas.append(delta)
        for name in GUARDS:
            guard_deltas[name].append(guards[name])
        per_repeat.append(dict(repeat=rep, candidate=right, reference=left, J_delta=delta, guard_deltas=guards))
    J = _stats(J_deltas)
    guards = {name: _stats(values) for name, values in guard_deltas.items()}
    aggregate_J = candidate["objective"]["J"]-reference["objective"]["J"]
    aggregate_guards = {name: candidate["metrics"][name]-reference["metrics"][name] for name in GUARDS}
    means_pass = aggregate_J < -minimum_improvement and J["mean"] < -minimum_improvement
    means_pass = means_pass and all(guards[name]["mean"] <= 1e-12 and aggregate_guards[name] <= 1e-12 for name in GUARDS)
    # This is a descriptive ambiguity screen, not a confidence interval or an
    # assertion that W0 schedule rotations are independent master-seed samples.
    resolved = J["mean"]+J["SEM"] < -minimum_improvement and all(
        guards[name]["mean"]+guards[name]["SEM"] <= 1e-12 for name in GUARDS)
    design = sampling.describe(candidate_rows, expected_image_ids=target["image_ids"], expected_repeat_ids=[0, 1, 2])
    require(design["complete_endpoint_coverage"] and design["all_images_have_distinct_actual_streams_across_repeats"],
            "R3 must use a distinct actual seed/slot stream for every image/repeat")
    return dict(schema=QUALIFICATION_SCHEMA, task=target["task"], target_sha256=target["target_sha256"],
        aggregate_candidate=candidate, aggregate_reference=reference,
        aggregate_J_delta=aggregate_J, aggregate_guard_deltas=aggregate_guards,
        paired_J=J, paired_guards=guards, per_repeat=per_repeat, sampling_design=design,
        all_five_guards_qualified=all(guards[name]["mean"] <= 1e-12 and aggregate_guards[name] <= 1e-12 for name in GUARDS),
        aggregate_and_paired_J_improve=aggregate_J < -minimum_improvement and J["mean"] < -minimum_improvement,
        descriptive_mean_plus_one_SEM_screen_resolved=resolved,
        paired_uncertainty_review_passed=means_pass and resolved,
        bridge_stage_qualified=means_pass and resolved,
        qualification_rule="aggregate J and paired mean J improve; all five aggregate/paired mean guards nonworse; descriptive mean+SEM screen",
        uncertainty_note="SEM is descriptive under the observed sampling design; not a three-seed IID proof, confidence interval or human-population validation.",
        independent_method_check_required=True, final_fit_accepted=False, final_R10_still_required=True)


def _bridge_context(prepared, routed):
    prepared_pin, prepared_doc = _load(prepared)
    route_pin, route_doc = _load(routed)
    task = route_doc["task"]
    require(route_doc["schema"] == bridge_route.SCHEMA and route_doc["scope"] == local.SCOPE
            and route_doc["prepared_run"]["sha256"] == prepared_pin["sha256"] and route_doc["accepted"] is False,
            "A current actual bridge R3 route is required")
    advance = checked(route_doc["source_advance"])
    registration = bridge_route._registration(route_doc["registration"], prepared_pin, task)
    require(registration["source_advance"]["sha256"] == route_doc["source_advance"]["sha256"]
            and registration["parent_history"]["sha256"] == advance["actual_history"]["sha256"]
            and route_doc["parent_history"]["sha256"] == advance["actual_history"]["sha256"],
            "Bridge route registration must identify its exact actual source advance/history")
    state = bridge_advance._target_state(prepared_doc, task)
    auth = bridge_route._authenticate(prepared_pin, prepared_doc, task, route_doc["actual_history"], state,
                                     cache={}, deadline=time.monotonic()+60.)
    source_history = checked(advance["actual_history"])
    require(auth["history"]["rounds"][-1]["native_bank"]["sha256"] == advance["native_bank"]["sha256"]
            and auth["history"]["records"] == source_history["records"]
            and auth["history"]["rounds"] == source_history["rounds"],
            "Bridge lock must use the latest actual closed round without replacing measured history")
    require(route_doc["five_guard_promotion_review"]["sha256"] == registration["five_guard_review"]["sha256"],
            "Actual five-guard review provenance differs")
    checked(route_doc["five_guard_promotion_review"])
    return prepared_pin, route_pin, route_doc, advance, state, auth


def _bridge_evidence(prepared, routed):
    prepared_pin, route_pin, route_doc, advance, state, auth = _bridge_context(prepared, routed)
    task = route_doc["task"]
    require(advance["decision"]["status"] == "bridge_R3_promising_requires_intrinsic_stage",
            "An actual measured R3 bridge nominee is required before a nonzero selected-head lock")
    latest = advance["native_bank"]
    spec = validate_gain_spec(advance["decision"]["selected_bridge"], int(task[0]))
    matches = [item for item in auth["actual"].values() if item["record"]["repeat_ids"] == [0, 1, 2]
               and item["record"]["native_bank"]["sha256"] == latest["sha256"]
               and item["record"]["class_gain_spec"] == spec]
    require(len(matches) == 1, "Latest selected R3 bridge must bind one exact validated physical record")
    item = matches[0]
    collection = auth["collections"][latest["sha256"]]
    reference = collection["reviewed"][0]
    return prepared_pin, route_pin, route_doc, advance, state, auth, item, reference


def lock_bridge(prepared, routed, output, *, mode=R3_LOCK):
    """Compute qualification and emit a lock only from actual qualified R3."""
    require(mode in (R3_LOCK, RETAINED_LOCK), "Registered bridge selection mode required")
    if mode == RETAINED_LOCK:
        return lock_retained_reference(prepared, routed, output)
    prepared_pin, route_pin, route_doc, advance, state, auth, selected, reference = _bridge_evidence(prepared, routed)
    pins, target, clock, _, baseline, _, sensory = state
    review = paired_review(target, selected["rebuilt"]["rows"], reference["rows"], clock["DT_offset_s"])
    output = Path(output).resolve()
    spec = selected["record"]["class_gain_spec"]
    head = _head(sensory["mapping_sha256"], spec)
    review.update(prepared_run=prepared_pin, source_route=route_pin, source_advance=route_doc["source_advance"],
        selected_native_bank=selected["record"]["native_bank"], selected_native_record_id=selected["record"]["id"],
        selected_head_sha256=head, five_guard_promotion_review=route_doc["five_guard_promotion_review"],
        method_source=pin(__file__))
    review_pin = write_new(output/"bridge_R3_qualification.json", review)
    if not review["bridge_stage_qualified"]:
        return write_new(output/"lock_result.json", dict(status="additional_actual_confirmation_required",
            qualification=review_pin, bridge_lock=None, accepted=False, remote_submissions=0))
    # Bridge history parameters are planner points, so take the independently
    # sealed physical trial rather than reconstructing a circuit from aliases.
    bank = checked(selected["record"]["native_bank"])
    native_record = next(row for row in bank["records"] if row["id"] == selected["record"]["id"])
    circuit = _circuit(native_record["intrinsic_parameters"])
    registry = _registry_for(circuit, spec, target["task"])
    registry_pin = write_new(output/"parameter_registry.json", registry)
    R0 = [row for row in selected["rebuilt"]["rows"] if row["repeat"] == 0]
    R0_pin = write_new(output/"selected_R0_endpoints.json", R0)
    R0_score = score_native(target, R0, clock["DT_offset_s"], reference_rows=R0)
    R0_score_pin = write_new(output/"selected_R0_score.json", R0_score)
    lock = dict(schema=LOCK_SCHEMA, mode=R3_LOCK, task=target["task"], scope=local.SCOPE,
        prepared_run=prepared_pin, target=pins["target"], reference_lock=pins["reference_lock"],
        target_sha256=target["target_sha256"], DT_offset_s=clock["DT_offset_s"], DT_slope=1.,
        original_baseline_bank=clock["native_bank"], selected_reference_bank=selected["record"]["native_bank"],
        selected_native_record_id=selected["record"]["id"],
        selected_physical_trial_identity=native_record["physical_trial_identity"],
        selected_native_validation=selected["record"]["native_validation"],
        selected_reference_repeat_ids=[0, 1, 2],
        selected_R3_endpoints=selected["record"]["endpoints"],
        selected_R3_reference_endpoints=reference["endpoints"],
        selected_R0_endpoints=R0_pin, selected_R0_score=R0_score_pin,
        selected_class_gain_spec=spec, selected_head_sha256=head,
        base_bridge_sha256=sensory["mapping_sha256"], base_evidence_sha256=sensory["evidence_sha256"],
        current_intrinsic_parameters=circuit, parameter_registry=registry_pin,
        geometry=clock["geometry"], native_protocol=clock["native_protocol"],
        paired_plan=baseline["paired_plan"], registration=baseline["registration"],
        source_route=route_pin, source_advance=route_doc["source_advance"], qualification=review_pin,
        bridge_cost_ledgers=auth["costs"], source_pins=[pin(__file__), pin(bridge_route.__file__), pin(local.__file__), pin(sampling.__file__)],
        qualified_for_intrinsic_search=True, final_fit_accepted=False, final_R10_still_required=True,
        raw_human_upload_allowed=False, no_new_neural_runs=True)
    lock_pin = write_new(output/"bridge_lock.json", lock)
    return write_new(output/"lock_result.json", dict(status="actual_R3_bridge_qualified_for_intrinsic_search",
        qualification=review_pin, bridge_lock=lock_pin, accepted=False, remote_submissions=0))


def _retained_review(auth, target, offset):
    """Bounded no-gain evidence may retain the already approved input reference."""
    closed = []
    for event in auth["history"]["rounds"]:
        collection = auth["collections"][event["native_bank"]["sha256"]]
        if collection["request"]["trials"][0]["repeat_ids"] == [0] and len(collection["reviewed"]) > 1:
            closed.append(dict(native_bank=event["native_bank"], cost_ledger=event["cost_ledger"],
                               actual_nonzero_points=len(collection["reviewed"])-1))
    require(len(closed) >= 2, "Retaining the reference requires at least two complete actual class-gain R1 rounds")
    selected_bank = closed[-1]["native_bank"]
    collection = auth["collections"][selected_bank["sha256"]]
    reference = collection["reviewed"][0]
    require(not any(reference["class_gain_spec"]["coordinates"]) and reference["repeat_ids"] == [0],
            "Retained head must be the actual verified original zero-gain R1 reference")
    reference_score = score_native(target, reference["rows"], offset, reference_rows=reference["rows"])
    traces, repeatable = [], []
    for item in auth["actual"].values():
        record, score = item["record"], item["score"]
        if not any(record["coordinates"]):
            continue
        if record["repeat_ids"] == [0]:
            guards = {name: score["metrics"][name]-reference_score["metrics"][name] for name in GUARDS}
            gain = score["objective"]["J"] < reference_score["objective"]["J"]-1e-6
            eligible = gain and all(value <= 1e-12 for value in guards.values())
            traces.append(dict(native_bank=record["native_bank"], record_id=record["id"], coordinates=record["coordinates"],
                actual_J=score["objective"]["J"], actual_J_delta=score["objective"]["J"]-reference_score["objective"]["J"],
                all_five_guard_deltas=guards, eligible_observed_class_gain=eligible))
        elif record["repeat_ids"] == [0, 1, 2]:
            source = auth["collections"][record["native_bank"]["sha256"]]
            review = paired_review(target, item["rebuilt"]["rows"], source["reviewed"][0]["rows"], offset)
            if review["bridge_stage_qualified"]:
                repeatable.append(dict(native_bank=record["native_bank"], record_id=record["id"]))
    no_gain = not any(trace["eligible_observed_class_gain"] for trace in traces) and not repeatable
    review = dict(schema=QUALIFICATION_SCHEMA, mode=RETAINED_LOCK, task=target["task"], target_sha256=target["target_sha256"],
        actual_closed_class_R1_rounds=closed, closed_class_R1_round_count=len(closed), actual_class_gain_five_guard_traces=traces,
        observed_qualified_repeatable_heads=repeatable, no_eligible_observed_class_gain=no_gain,
        retained_reference_after_bounded_no_gain=True, qualified_for_intrinsic_search=no_gain,
        selected_reference_repeat_ids=[0], retained_reference_score=reference_score,
        retained_reference_sampling_design=sampling.describe(reference["rows"], expected_image_ids=target["image_ids"], expected_repeat_ids=[0]),
        class_head_gain_claimed=False, bridge_R3_gain_claimed=False, bridge_stage_qualified=False,
        paired_uncertainty_review_passed=False, all_five_guard_review_performed=True,
        qualification_rule="At least two complete actual class R1 rounds; no observed eligible five-guard gain or qualified repeatable head; retain approved original reference.",
        uncertainty_note="This closes a bounded class-gain search; it does not prove that no better input head exists and does not invent R3 evidence.",
        intrinsic_R3_and_final_R10_still_required=True, final_fit_accepted=False, final_R10_still_required=True,
        independent_method_check_required=True)
    return review, reference, collection


def lock_retained_reference(prepared, routed, output):
    prepared_pin, route_pin, route_doc, advance, state, auth = _bridge_context(prepared, routed)
    require(not route_doc.get("pending_requests"), "Bounded class search cannot close while registered actual class-gain measurements remain pending")
    pins, target, clock, _, baseline, _, sensory = state
    review, reference, collection = _retained_review(auth, target, clock["DT_offset_s"])
    output = Path(output).resolve()
    selected_bank = review["actual_closed_class_R1_rounds"][-1]["native_bank"]
    native_record = next(row for row in collection["bank"]["records"] if row["id"] == reference["id"])
    spec, circuit = reference["class_gain_spec"], _circuit(native_record["intrinsic_parameters"])
    head = _head(sensory["mapping_sha256"], spec)
    review.update(prepared_run=prepared_pin, source_route=route_pin, source_advance=route_doc["source_advance"],
        selected_native_bank=selected_bank, selected_native_record_id=reference["id"], selected_head_sha256=head,
        five_guard_promotion_review=route_doc["five_guard_promotion_review"], method_source=pin(__file__))
    review_pin = write_new(output/"retained_reference_qualification.json", review)
    if not review["qualified_for_intrinsic_search"]:
        return write_new(output/"lock_result.json", dict(status="eligible_observed_head_requires_its_actual_confirmation_or_R3_lock",
            qualification=review_pin, bridge_lock=None, accepted=False, remote_submissions=0))
    registry_pin = write_new(output/"parameter_registry.json", _registry_for(circuit, spec, target["task"]))
    R0_pin = write_new(output/"selected_R0_endpoints.json", reference["rows"])
    score_pin = write_new(output/"selected_R0_score.json", review["retained_reference_score"])
    lock = dict(schema=LOCK_SCHEMA, mode=RETAINED_LOCK, task=target["task"], scope=local.SCOPE,
        prepared_run=prepared_pin, target=pins["target"], reference_lock=pins["reference_lock"],
        target_sha256=target["target_sha256"], DT_offset_s=clock["DT_offset_s"], DT_slope=1.,
        original_baseline_bank=clock["native_bank"], selected_reference_bank=selected_bank,
        selected_native_record_id=reference["id"], selected_physical_trial_identity=native_record["physical_trial_identity"],
        selected_native_validation=reference["native_validation"], selected_reference_repeat_ids=[0],
        selected_R3_endpoints=None, selected_R3_reference_endpoints=None, selected_R0_endpoints=R0_pin,
        selected_R0_score=score_pin, selected_class_gain_spec=spec, selected_head_sha256=head,
        base_bridge_sha256=sensory["mapping_sha256"], base_evidence_sha256=sensory["evidence_sha256"],
        current_intrinsic_parameters=circuit, parameter_registry=registry_pin,
        geometry=clock["geometry"], native_protocol=clock["native_protocol"], paired_plan=baseline["paired_plan"],
        registration=baseline["registration"], source_route=route_pin, source_advance=route_doc["source_advance"],
        qualification=review_pin, bridge_cost_ledgers=auth["costs"],
        source_pins=[pin(__file__), pin(bridge_route.__file__), pin(local.__file__), pin(sampling.__file__)],
        qualified_for_intrinsic_search=True, final_fit_accepted=False, final_R10_still_required=True,
        raw_human_upload_allowed=False, no_new_neural_runs=True)
    lock_pin = write_new(output/"bridge_lock.json", lock)
    return write_new(output/"lock_result.json", dict(status="approved_reference_retained_after_bounded_actual_no_gain",
        qualification=review_pin, bridge_lock=lock_pin, accepted=False, remote_submissions=0))


def _read_lock(value):
    lock_pin, lock = _load(value)
    require(lock["schema"] == LOCK_SCHEMA and lock["scope"] == local.SCOPE
            and lock["qualified_for_intrinsic_search"] is True and lock["final_fit_accepted"] is False
            and lock["DT_slope"] == 1. and lock["raw_human_upload_allowed"] is False,
            "An actual qualified fixed-head intrinsic lock is required")
    for receipt in lock["source_pins"]:
        _source(receipt)
    target, registry, review = (checked(lock[name]) for name in ("target", "parameter_registry", "qualification"))
    require(registry["phase"] == "intrinsic" and [row["name"] for row in registry["parameters"]] == list(local.PRIMARY)
            and registry["task"] == lock["task"] == target["task"]
            and target["target_sha256"] == lock["target_sha256"]
            and lock["selected_head_sha256"] == _head(lock["base_bridge_sha256"], lock["selected_class_gain_spec"]),
            "Selected class head, physical PRIMARY4 registry or filtered target differs")
    mode = lock.get("mode", R3_LOCK)
    require(mode in (R3_LOCK, RETAINED_LOCK), "Registered selected-head lock mode required")
    if mode == R3_LOCK:
        prepared_pin, _, _, _, state, _, selected, reference = _bridge_evidence(lock["prepared_run"], lock["source_route"])
        recomputed = paired_review(target, selected["rebuilt"]["rows"], reference["rows"], state[2]["DT_offset_s"])
        require(recomputed["bridge_stage_qualified"] and lock.get("selected_reference_repeat_ids", [0, 1, 2]) == [0, 1, 2]
                and selected["record"]["endpoints"]["sha256"] == lock["selected_R3_endpoints"]["sha256"],
                "Nonzero selected heads require actual qualified R3, never a retained-R1 shortcut")
    else:
        prepared_pin, _, source_route, _, state, auth = _bridge_context(lock["prepared_run"], lock["source_route"])
        require(not source_route.get("pending_requests"), "Retained-reference closure has unresolved pending class-gain measurements")
        recomputed, reference, _ = _retained_review(auth, target, state[2]["DT_offset_s"])
        selected = dict(record=dict(reference, native_bank=recomputed["actual_closed_class_R1_rounds"][-1]["native_bank"]), rebuilt=reference)
        require(recomputed["qualified_for_intrinsic_search"] and lock["selected_reference_repeat_ids"] == [0]
                and lock["selected_R3_endpoints"] is None and lock["selected_R3_reference_endpoints"] is None
                and not any(lock["selected_class_gain_spec"]["coordinates"]),
                "Retained-reference mode cannot claim a new head gain, nonzero head or measured R3")
    require(prepared_pin["sha256"] == lock["prepared_run"]["sha256"]
            and selected["record"]["native_bank"]["sha256"] == lock["selected_reference_bank"]["sha256"]
            and selected["record"]["id"] == lock["selected_native_record_id"]
            and selected["record"]["native_validation"]["sha256"] == lock["selected_native_validation"]["sha256"]
            and selected["record"]["class_gain_spec"] == lock["selected_class_gain_spec"]
            and lock["geometry"] == state[2]["geometry"] and lock["native_protocol"] == state[2]["native_protocol"]
            and lock["original_baseline_bank"]["sha256"] == state[2]["native_bank"]["sha256"]
            and lock["paired_plan"]["sha256"] == state[4]["paired_plan"]["sha256"]
            and lock["registration"]["sha256"] == state[4]["registration"]["sha256"]
            and lock["target"]["sha256"] == state[0]["target"]["sha256"]
            and lock["base_bridge_sha256"] == state[6]["mapping_sha256"]
            and lock["base_evidence_sha256"] == state[6]["evidence_sha256"],
            "Selected-head lock lost its exact actual R3 ancestry")
    native_bank = checked(lock["selected_reference_bank"])
    native_record = next(row for row in native_bank["records"] if row["id"] == lock["selected_native_record_id"])
    _locked_physics(lock, native_record)
    require(registry == _registry_for(native_record["intrinsic_parameters"], native_record["class_gain_spec"], lock["task"]),
            "Intrinsic bounds, steps, center and frozen class gains must equal the canonical approved registry")
    require(review["schema"] == QUALIFICATION_SCHEMA and review["target_sha256"] == target["target_sha256"]
            and review["prepared_run"]["sha256"] == lock["prepared_run"]["sha256"]
            and review["source_route"]["sha256"] == lock["source_route"]["sha256"]
            and review["source_advance"]["sha256"] == lock["source_advance"]["sha256"]
            and review["selected_native_bank"]["sha256"] == lock["selected_reference_bank"]["sha256"]
            and review["selected_native_record_id"] == lock["selected_native_record_id"]
            and review["selected_head_sha256"] == lock["selected_head_sha256"],
            "Qualification review must bind this exact target, head and actual R3 record")
    require(all(review[name] == value for name, value in recomputed.items()),
            "Bridge selection qualification must be reproducible from actual bounded-history or paired R3 outcomes")
    require(lock["DT_offset_s"] == state[2]["DT_offset_s"], "Intrinsic DT clock changed")
    if mode == R3_LOCK:
        require(checked(lock["selected_R3_endpoints"]) == selected["rebuilt"]["rows"], "Selected native R3 endpoints changed")
    R0 = checked(lock["selected_R0_endpoints"])
    require(R0 == [row for row in selected["rebuilt"]["rows"] if row["repeat"] == 0]
            and checked(lock["selected_R0_score"]) == score_native(target, R0, lock["DT_offset_s"], reference_rows=R0),
            "Actual selected-head R0 cannot be replaced by a phantom center")
    require(_physical(registry, np.zeros(len(local.PRIMARY))) == _circuit(lock["current_intrinsic_parameters"]),
            "Locked physical circuit and normalized center differ")
    return lock_pin, lock, target, registry


def _metadata(lock, repeats, validation_sha):
    result = dict(schema=local.MEASUREMENT_SCHEMA, actual_native_measurement=True, native_validated=True,
        native_controls_eligible=True, synthetic=False, fantasy=False, task=lock["task"], scope=local.SCOPE,
        target_sha256=lock["target_sha256"], protocol_sha256=lock["native_protocol"]["protocol_sha256"],
        geometry_sha256=lock["geometry"]["geometry_sha256"], bridge_sha256=lock["selected_head_sha256"],
        native_validation_sha256=validation_sha, neurons=lock["geometry"]["total_neurons"],
        stimulus_duration_ms=500., threshold_hz=25., repeat_ids=list(repeats), residual_normalization="registered_margins")
    local.validate_measurement_metadata(result, task=lock["task"])
    return result


def _key(circuit, repeats, head):
    return digest(dict(parameters=circuit, repeat_ids=list(repeats), selected_head_sha256=head))


def _seed_history(lock_pin, lock, registry):
    retained = lock.get("mode", R3_LOCK) == RETAINED_LOCK
    reference = dict(id="reference-selected-head", key=_key(lock["current_intrinsic_parameters"], [0], lock["selected_head_sha256"]),
        parameters=lock["current_intrinsic_parameters"], coordinates=[0.]*len(local.PRIMARY), repeat_ids=[0],
        class_gain_spec=lock["selected_class_gain_spec"], score=lock["selected_R0_score"],
        endpoints=lock["selected_R0_endpoints"], native_bank=lock["selected_reference_bank"],
        native_validation=lock["selected_native_validation"],
        metadata=_metadata(lock, [0], lock["selected_native_validation"]["sha256"]),
        guard_deltas=dict.fromkeys(GUARDS, 0.), point_guard_noninferiority=True,
        source_kind="actual_retained_reference_R1" if retained else "actual_selected_bridge_R3_repeat0",
        R0_reused_from_actual_selected_R3=not retained, R0_reused_from_actual_selected_reference=True)
    return dict(schema=HISTORY_SCHEMA, task=lock["task"], scope=local.SCOPE, bridge_lock=lock_pin,
        selected_head_sha256=lock["selected_head_sha256"], target_sha256=lock["target_sha256"],
        registry_sha256=registry["registry_sha256"], records=[reference], rounds=[], next_request=None,
        trust_radius=1., plateau_rounds=0, bridge_cost_ancestry=lock["bridge_cost_ledgers"],
        accepted=False, final_identity_locked=False)


def _native_template(lock_pin, lock):
    source_bank = checked(lock["selected_reference_bank"])
    parent = checked(source_bank["deployment"])["request"]
    names = ("task", "phase", "registration", "paired_plan_sha256", "filtered_target_sha256", "filtered_target_file_sha256",
             "base_bridge_sha256", "base_evidence_sha256", "baseline_bank_sha256", "scope")
    native = {name: parent[name] for name in names}
    native.update(schema=NATIVE_SCHEMA, scope=local.SCOPE, bridge_lock_sha256=lock_pin["sha256"],
        selected_head_sha256=lock["selected_head_sha256"], selected_reference_bank_sha256=lock["selected_reference_bank"]["sha256"])
    return native


def _native_ancestry(lock_pin, lock, request):
    template = _native_template(lock_pin, lock)
    require(set(request) == set(template) | {"trials"} and all(request[name] == value for name, value in template.items()),
            "Intrinsic native request must preserve the full pinned target/file/evidence/registration/plan ancestry")


def _request(lock_pin, lock, registry, points, repeats, *, kind, diagnostics):
    require(points and len(points) <= 4 and repeats in ([0], [0, 1, 2]), "One to four actual R1/R3 intrinsic proposals required")
    native = _native_template(lock_pin, lock)
    def trial(name, circuit):
        return dict(id=name, parameters=circuit, repeat_ids=list(repeats), threshold_hz=25., thresholds_hz=[25.],
                    class_gain_spec=lock["selected_class_gain_spec"])
    trials = [trial("reference-selected-head", lock["current_intrinsic_parameters"])]
    encoded = []
    for point in points:
        x = np.asarray(point, float)
        circuit = _physical(registry, x)
        require(circuit != lock["current_intrinsic_parameters"] and not any(row["parameters"] == circuit for row in trials),
                "Do not submit duplicate or reference intrinsic parameter points")
        name = kind+"-"+digest(dict(parameters=circuit, repeats=repeats, head=lock["selected_head_sha256"]))[:12]
        trials.append(trial(name, circuit))
        encoded.append(dict(id=name, coordinates=x.tolist(), parameters=circuit))
    native["trials"] = trials
    return dict(schema=NEXT_SCHEMA, task=lock["task"], scope=local.SCOPE, bridge_lock=lock_pin,
        selected_head_sha256=lock["selected_head_sha256"], target_sha256=lock["target_sha256"],
        registry=lock["parameter_registry"], kind=kind, points=encoded, native_request=native,
        actual_native_measurements_required=True, accepted=False, final_identity_locked=False,
        remote_submissions=0, diagnostics=diagnostics)


def _verify_bank(receipt, lock_pin, lock, target, registry):
    bank = checked(receipt)
    mode = lock["mode"]
    source_repeats = [0] if mode == RETAINED_LOCK else [0, 1, 2]
    def source_tier(value, expected):
        return isinstance(value, list) and all(type(repeat) is int for repeat in value) and value == expected
    require(mode in (R3_LOCK, RETAINED_LOCK) and source_tier(lock["selected_reference_repeat_ids"], source_repeats)
            and bank.get("reference_mode") == mode and source_tier(bank.get("selected_reference_repeat_ids"), source_repeats),
            "Intrinsic bank must accurately label the actual locked reference mode and ancestral repeat tier")
    require(bank.get("schema") == BANK_SCHEMA and bank.get("status") == "independently_verified_native_bank"
            and bank.get("baseline_selected_replay_passed") is True
            and bank.get("raw_human_outcomes_used") is False
            and bank["bridge_lock"]["sha256"] == lock_pin["sha256"]
            and bank["selected_head_sha256"] == lock["selected_head_sha256"]
            and bank["selected_reference_bank"]["sha256"] == lock["selected_reference_bank"]["sha256"]
            and bank["baseline_bank"]["sha256"] == lock["original_baseline_bank"]["sha256"],
            "Actual intrinsic bank must use the exact selected head; neutral or foreign-head archives are forbidden")
    _source(bank["source"])
    inventory, deployment = checked(bank["inventory"]), checked(bank["deployment"])
    require(inventory["backup_complete"] is True and inventory["status"] == "backed_up"
            and inventory["session_status"].upper() == "COMPLETE"
            and inventory["ref"] == deployment["job"]["kernel_slug"]
            and inventory["version_number"] == deployment["submission"]["version_number"],
            "Exact terminal intrinsic inventory is required")
    request, identity = deployment["request"], bank["source_identity"]
    _native_ancestry(lock_pin, lock, request)
    require(request["schema"] == NATIVE_SCHEMA and request["task"] == lock["task"] and request["phase"] == "all"
            and request["scope"] == local.SCOPE
            and request["bridge_lock_sha256"] == lock_pin["sha256"]
            and request["selected_head_sha256"] == lock["selected_head_sha256"]
            and request["selected_reference_bank_sha256"] == lock["selected_reference_bank"]["sha256"]
            and request["filtered_target_sha256"] == lock["target_sha256"]
            and request["filtered_target_file_sha256"] == lock["target"]["sha256"]
            and request["base_bridge_sha256"] == lock["base_bridge_sha256"]
            and request["base_evidence_sha256"] == lock["base_evidence_sha256"]
            and request["baseline_bank_sha256"] == lock["original_baseline_bank"]["sha256"]
            and request["paired_plan_sha256"] == lock["paired_plan"]["sha256"]
            and digest(request) == deployment["request_content_sha256"], "Intrinsic sealed request ancestry differs")
    require(identity["schema"] == "filtered_wang_native_identity_v1"
            and identity["executor_schema"] == "filtered_wang_intrinsic_execution_binding_v1"
            and identity.get("reference_mode") == mode
            and source_tier(identity.get("selected_reference_repeat_ids"), source_repeats)
            and identity["task"] == lock["task"] and identity["phase"] == "all" and identity["full_images"] == target["images"]
            and identity["bridge_lock_sha256"] == lock_pin["sha256"]
            and identity["selected_head_sha256"] == lock["selected_head_sha256"]
            and identity["selected_reference_bank_sha256"] == lock["selected_reference_bank"]["sha256"]
            and identity["selected_class_gain_spec"] == lock["selected_class_gain_spec"]
            and identity["reference_selected_physical_trial_identity"] == lock["selected_physical_trial_identity"]
            and identity["geometry_sha256"] == lock["geometry"]["geometry_sha256"]
            and identity["protocol_sha256"] == lock["native_protocol"]["protocol_sha256"]
            and identity["request_sha256"] == deployment["request_content_sha256"]
            and identity["package_sha256"] == deployment["package_sha256"], "Actual intrinsic source binding differs")
    cost = bridge_advance._cost(bank, inventory)
    records, trials = bank["records"], request["trials"]
    require(trials and len(trials) == len(records) and [r["id"] for r in records] == [t["id"] for t in trials]
            and len({r["id"] for r in records}) == len(records), "One verified record per exact physical trial required")
    repeats = trials[0]["repeat_ids"]
    require(repeats in ([0], [0, 1, 2]) and all(trial["repeat_ids"] == repeats for trial in trials), "Only paired full R1/R3 intrinsic tiers are allowed")
    require(trials[0]["parameters"] == lock["current_intrinsic_parameters"], "Selected-head reference circuit must be first")
    verified = []
    for trial, record in zip(trials, records, strict=True):
        require(record["task"] == lock["task"] and record["repeat_ids"] == repeats
                and record["intrinsic_parameters"] == trial["parameters"]
                and record["class_gain_spec"] == trial["class_gain_spec"] == lock["selected_class_gain_spec"]
                and record["selected_head_sha256"] == lock["selected_head_sha256"]
                and record["bridge_lock_sha256"] == lock_pin["sha256"]
                and record["filtered_target_sha256"] == lock["target_sha256"]
                and record["geometry_sha256"] == identity["geometry_sha256"]
                and record["protocol_sha256"] == identity["protocol_sha256"]
                and record["native_controls_eligible"] is True and trial["thresholds_hz"] == [25.],
                "Intrinsic point changed the selected input head, fixed decoder or measured parameter identity")
        circuit = _circuit(record["intrinsic_parameters"])
        x = _coordinates(circuit, registry)
        validation = checked(record["native_validation"])
        require(record["native_validation_sha256"] == record["native_validation"]["sha256"]
                and validation["schema"] == "filtered_wang_intrinsic_trial_native_validation_v1"
                and validation.get("reference_mode") == mode
                and source_tier(validation.get("baseline_selected_replay_repeat_ids"),
                                [0] if mode == RETAINED_LOCK else repeats)
                and validation["trial"] == record["id"]
                and validation["physical_trial_identity"] == record["physical_trial_identity"]
                and validation["source_identity"] == identity
                and validation["selected_head_sha256"] == lock["selected_head_sha256"]
                and validation["bridge_lock_sha256"] == lock_pin["sha256"]
                and validation["class_gain_spec"] == lock["selected_class_gain_spec"]
                and validation["intrinsic_parameters"] == circuit
                and validation["inventory"]["sha256"] == bank["inventory"]["sha256"]
                and validation.get("actual_native_execution") is True
                and validation.get("synthetic") is False and validation.get("fantasy") is False
                and all(validation.get(name) is True for name in VALIDATION_FLAGS),
                "Physical intrinsic execution/selected-head validation is required; surrogate endpoints are forbidden")
        rows = checked(record["endpoints"])
        require(all(row["geometry_sha256"] == identity["geometry_sha256"]
                    and row["native_protocol_sha256"] == identity["protocol_sha256"]
                    and row["total_neurons"] == lock["geometry"]["total_neurons"] for row in rows),
                "Actual intrinsic endpoint geometry or physical clock differs")
        verified.append(dict(id=record["id"], key=_key(circuit, repeats, lock["selected_head_sha256"]),
            coordinates=x.tolist(), parameters=circuit, class_gain_spec=lock["selected_class_gain_spec"], repeat_ids=repeats,
            endpoints=record["endpoints"], native_validation=record["native_validation"], native_bank=receipt,
            metadata=_metadata(lock, repeats, record["native_validation_sha256"]), rows=rows,
            source_kind="actual_verified_intrinsic_bank", R0_reused_from_actual_selected_R3=False))
    reference = verified[0]
    if repeats == [0] or lock.get("mode", R3_LOCK) == RETAINED_LOCK:
        expected_rows = checked(lock["selected_R0_endpoints"])
        require([row for row in reference["rows"] if row["repeat"] == 0] == expected_rows,
                "Selected-head baseline repeat0 differs from its actual retained/selected reference")
    else:
        require(reference["rows"] == checked(lock["selected_R3_endpoints"]),
                "Selected-head baseline replay differs from its measured R3 ancestry")
    baseline_score = score_native(target, reference["rows"], lock["DT_offset_s"], reference_rows=reference["rows"])
    for record in verified:
        score = score_native(target, record["rows"], lock["DT_offset_s"], reference_rows=reference["rows"])
        require(score["actual_native_objective"] and score["repeats"] == repeats, "Every actual intrinsic endpoint cell must have valid native DT")
        record["score_value"] = score
        record["guard_deltas"] = {name: score["metrics"][name]-baseline_score["metrics"][name] for name in GUARDS}
        record["point_guard_noninferiority"] = all(value <= 1e-12 for value in record["guard_deltas"].values())
    return dict(bank=bank, request=request, records=verified, cost=cost)


def _history(value, lock_pin, lock, target, registry):
    if value is None:
        return None, _seed_history(lock_pin, lock, registry), {}
    receipt, history = _load(value)
    require(history["schema"] == HISTORY_SCHEMA and history["task"] == lock["task"] and history["scope"] == local.SCOPE
            and history["bridge_lock"]["sha256"] == lock_pin["sha256"]
            and history["selected_head_sha256"] == lock["selected_head_sha256"]
            and history["registry_sha256"] == registry["registry_sha256"]
            and history["target_sha256"] == target["target_sha256"] and history["accepted"] is False,
            "Intrinsic history belongs to another physical circuit/head/target")
    expected = {_seed_history(lock_pin, lock, registry)["records"][0]["key"]: _seed_history(lock_pin, lock, registry)["records"][0]}
    collections = {}
    for event in history["rounds"]:
        bank_pin = event["native_bank"]
        require(bank_pin["sha256"] not in collections, "Do not charge or ingest an exact intrinsic bank twice")
        collection = collections[bank_pin["sha256"]] = _verify_bank(bank_pin, lock_pin, lock, target, registry)
        require(event["cost_ledger"]["sha256"] == collection["bank"]["cost_ledger"]["sha256"], "Intrinsic cost ancestry differs")
        checked(event["cost_ledger"])
        for i, record in enumerate(collection["records"]):
            if record["key"] in expected:
                require(i == 0 and checked(record["endpoints"]) == checked(expected[record["key"]]["endpoints"]),
                        "A duplicate scientific intrinsic parameter point cannot count as new evidence")
            else:
                expected[record["key"]] = record
    require(len({r["key"] for r in history["records"]}) == len(history["records"])
            and {r["key"] for r in history["records"]} == set(expected), "Intrinsic history must retain all actual unique points")
    for record in history["records"]:
        verified = expected[record["key"]]
        for name in ("coordinates", "parameters", "class_gain_spec", "repeat_ids", "metadata", "guard_deltas", "point_guard_noninferiority"):
            require(record[name] == verified[name], "Intrinsic historical "+name+" differs from actual execution")
        for name in ("endpoints", "native_validation", "native_bank"):
            require(record[name]["sha256"] == verified[name]["sha256"], "Intrinsic historical physical proof changed")
            checked(record[name])
        score = checked(record["score"])
        expected_score = checked(lock["selected_R0_score"]) if verified["source_kind"] in (
            "actual_selected_bridge_R3_repeat0", "actual_retained_reference_R1") else verified["score_value"]
        require(score == expected_score, "Intrinsic score must be reproducible from actual endpoints")
    return receipt, history, collections


def _pending(paths, lock_pin, lock, registry, records):
    coordinates, reservations, receipts = [], [], []
    for path in paths:
        receipt, envelope = _load(path)
        require(envelope["schema"] == NEXT_SCHEMA and envelope["bridge_lock"]["sha256"] == lock_pin["sha256"]
                and envelope["selected_head_sha256"] == lock["selected_head_sha256"]
                and envelope["target_sha256"] == lock["target_sha256"] and envelope["accepted"] is False,
                "Only registered prospective points on this exact selected head may be pending")
        native = envelope["native_request"]
        _native_ancestry(lock_pin, lock, native)
        require(native["schema"] == NATIVE_SCHEMA and native["bridge_lock_sha256"] == lock_pin["sha256"]
                and native["selected_head_sha256"] == lock["selected_head_sha256"], "Pending intrinsic native ancestry differs")
        for trial in native["trials"][1:]:
            require(trial["class_gain_spec"] == lock["selected_class_gain_spec"] and trial["thresholds_hz"] == [25.]
                    and trial["repeat_ids"] in ([0], [0, 1, 2]), "Pending intrinsic head/readout/tier differs")
            x = _coordinates(trial["parameters"], registry)
            key = _key(trial["parameters"], trial["repeat_ids"], lock["selected_head_sha256"])
            require(key not in {r["key"] for r in records} and key not in {r["key"] for r in reservations},
                    "A measured/already pending intrinsic point cannot be pending again")
            reservations.append(dict(key=key, coordinates=x.tolist(), repeat_ids=trial["repeat_ids"]))
            if trial["repeat_ids"] == [0]:
                coordinates.append(x.tolist())
        receipts.append(receipt)
    return coordinates, reservations, receipts


def _R3_noise(lock, target, history, collections, output):
    """Reuse actual selected-head repeats; retain conditional sampling labels."""
    sources = []
    if lock.get("mode", R3_LOCK) == R3_LOCK:
        sources.append((np.zeros(len(local.PRIMARY)).tolist(), lock["selected_R3_endpoints"], lock["selected_R3_endpoints"],
                        _metadata(lock, [0, 1, 2], lock["selected_native_validation"]["sha256"]), "selected_bridge_R3"))
    for record in history["records"]:
        if record["repeat_ids"] == [0, 1, 2]:
            collection = collections[record["native_bank"]["sha256"]]
            sources.append((record["coordinates"], record["endpoints"], collection["records"][0]["endpoints"],
                            record["metadata"], record["key"]))
    result, provenance, seen = [], [], []
    for coordinates, endpoint_pin, reference_pin, metadata, name in sources:
        if any(np.allclose(coordinates, previous, atol=1e-8, rtol=0) for previous in seen):
            continue
        require(any(record["repeat_ids"] == [0] and np.allclose(record["coordinates"], coordinates, atol=1e-8, rtol=0)
                    for record in history["records"]), "R3 variability cannot replace an absent actual R1 point")
        rows, reference = checked(endpoint_pin), checked(reference_pin)
        design = sampling.describe(rows, expected_image_ids=target["image_ids"], expected_repeat_ids=[0, 1, 2])
        require(design["complete_endpoint_coverage"] and design["all_images_have_distinct_actual_streams_across_repeats"],
                "Noise calibration requires three distinct actual streams for each image")
        outcomes, score_pins = [], []
        for rep in (0, 1, 2):
            left_rows = [row for row in reference if row["repeat"] == rep]
            right_rows = [row for row in rows if row["repeat"] == rep]
            left = score_native(target, left_rows, lock["DT_offset_s"], reference_rows=left_rows)
            right = score_native(target, right_rows, lock["DT_offset_s"], reference_rows=left_rows)
            require(left["actual_native_objective"] and right["actual_native_objective"], "Actual R3 noise cells must be measurable")
            outcomes.append(dict(repeat=rep, J=right["objective"]["J"],
                residuals=dict(accuracy=right["residuals"]["normalized_accuracy"], DT=right["residuals"]["normalized_DT"]),
                guard_deltas={guard: right["metrics"][guard]-left["metrics"][guard] for guard in GUARDS},
                accuracy_margin=target["margins"]["accuracy"], accuracy_mae=right["metrics"]["accuracy_mae"],
                reference_accuracy_mae=left["metrics"]["accuracy_mae"]))
            score_pins.append(dict(repeat=rep, candidate=write_new(output/"R3_scores"/(name+f"_{rep}.json"), right),
                                  reference=write_new(output/"R3_scores"/(name+f"_reference_{rep}.json"), left)))
        result.append(dict(schema=bayes.NOISE_SCHEMA, coordinates=coordinates, metadata=metadata, per_repeat=outcomes))
        provenance.append(dict(coordinates=coordinates, endpoints=endpoint_pin, reference_endpoints=reference_pin,
            sampling_design=design, score_pins=score_pins, single_repeat_variance_not_divided_by_three=True,
            noise_approximation="Diagonal GP likelihood; shared-seed rotation variability is conditional, not independent-master-seed uncertainty."))
        seen.append(coordinates)
    return result, provenance


def _diagnostic_axis(registry, records, pending, score):
    """One prespecified membrane-time counterprobe after a flat positive axis."""
    occupied = [np.asarray(record["coordinates"]) for record in records if record["repeat_ids"] == [0]]
    occupied.extend(np.asarray(point) for point in pending)
    dt = float(np.mean(score["residuals"]["normalized_DT"]))
    sign = -1. if dt >= 0 else 1.
    # This tests a physical membrane-time hypothesis, not class log gains.
    for amplitude, direction in ((1., sign), (2., sign), (1., -sign)):
        point = np.zeros(len(local.PRIMARY))
        point[0] = amplitude*direction
        if any(np.max(np.abs(point-prior)) < 1e-8 for prior in occupied):
            continue
        try:
            parameters = _physical(registry, point)
        except ValueError:
            continue
        return dict(coordinates=point.tolist(), parameters=parameters,
            reason="one_prespecified_excitatory_membrane_time_counterperturbation_after_flat_initial_sensitivity",
            actual_mean_signed_normalized_DT_residual=dt, expected_improvement=None,
            predicted_J=None, requires_actual_native_measurement=True)
    return None


def _plan(lock_pin, lock, target, registry, history, collections, output, *, pending_paths=(), seed=0):
    pending, reservations, pending_pins = _pending(pending_paths, lock_pin, lock, registry, history["records"])
    records = history["records"]
    r1 = [record for record in records if record["repeat_ids"] == [0]]
    scores = {record["key"]: checked(record["score"]) for record in records}
    reference = next(record for record in r1 if not any(record["coordinates"]))
    baseline = scores[reference["key"]]
    noise, noise_provenance = _R3_noise(lock, target, history, collections, output)
    noise_pin = write_new(output/"noise_sampling_provenance.json", dict(noise=noise, provenance=noise_provenance))
    decision = dict(status="intrinsic_primary_search_ready", accepted=False, final_identity_locked=False,
        objective="max(mean(abs(accuracy_signed_normalized)),mean(abs(DT_signed_normalized)))",
        selected_head_sha256=lock["selected_head_sha256"], all_five_guards_required=True,
        DT_offset_s=lock["DT_offset_s"], DT_slope=1., noise_sampling_provenance=noise_pin)
    reviews = []
    confirmed = set()
    for record in records:
        if record["repeat_ids"] != [0, 1, 2] or not any(record["coordinates"]):
            continue
        collection = collections[record["native_bank"]["sha256"]]
        candidate = next(row for row in collection["records"] if row["key"] == record["key"])
        review = paired_review(target, candidate["rows"], collection["records"][0]["rows"], lock["DT_offset_s"])
        review["schema"] = "filtered_wang_intrinsic_R3_qualification_v1"
        review["intrinsic_parameters"] = record["parameters"]
        review["selected_head_sha256"] = lock["selected_head_sha256"]
        review["both_HH_components_within_bounds"] = all(
            value <= 1. for value in review["aggregate_candidate"]["objective"]["normalized"].values())
        review["eligible_for_final_R10_review"] = review["bridge_stage_qualified"] and review["both_HH_components_within_bounds"]
        review.pop("bridge_stage_qualified")
        review_pin = write_new(output/"intrinsic_R3_reviews"/(record["key"]+".json"), review)
        reviews.append(review_pin)
        confirmed.add(_key(record["parameters"], [0], lock["selected_head_sha256"]))
        if review["eligible_for_final_R10_review"]:
            decision.update(status="actual_intrinsic_R3_within_HH_requires_independent_final_R10_confirmation",
                            nominated_parameters=record["parameters"], qualification=review_pin, final_R10_still_required=True)
    decision["actual_R3_reviews"] = reviews
    if "nominated_parameters" in decision:
        return None, decision
    promising = [record for record in r1 if any(record["coordinates"]) and record["key"] not in confirmed
        and scores[record["key"]]["objective"]["J"] < baseline["objective"]["J"]-1e-6
        and _key(record["parameters"], [0, 1, 2], lock["selected_head_sha256"]) not in {p["key"] for p in reservations}]
    if promising:
        best = min(promising, key=lambda row: (not row["point_guard_noninferiority"], scores[row["key"]]["objective"]["J"]))
        decision.update(status="actual_intrinsic_R1_promising_requires_paired_R3", actual_nominee_J=scores[best["key"]]["objective"]["J"],
                        guard_uncertainty_review_required=not best["point_guard_noninferiority"])
        return _request(lock_pin, lock, registry, [best["coordinates"]], [0, 1, 2],
                        kind="paired_intrinsic_R3_confirmation", diagnostics=decision.copy()), decision
    if any(p["repeat_ids"] == [0, 1, 2] for p in reservations):
        decision["status"] = "await_registered_intrinsic_R3"
        return None, decision
    if history["plateau_rounds"] >= 2:
        decision["status"] = "two_actual_nonimproving_intrinsic_proposals_require_bottleneck_review"
        return None, decision
    if len(r1) == 1:
        candidates = local.initial_axis_probes(registry, measured=[reference["coordinates"]], pending=pending)
        points = []
        for axis in range(len(local.PRIMARY)):
            point = next((row["coordinates"] for row in candidates if abs(row["coordinates"][axis]) > 0
                          and sum(abs(x) > 0 for x in row["coordinates"]) == 1), None)
            if point is not None:
                points.append(point)
        require(len(points) == len(local.PRIMARY), "Four independent actual intrinsic axis probes are required")
        decision["status"] = "initial_actual_PRIMARY4_sensitivity_required"
        return _request(lock_pin, lock, registry, points, [0], kind="initial_primary_axes_R1", diagnostics=decision.copy()), decision
    observations = [bayes.observation_from_score(record, scores[record["key"]], reference_score=baseline,
        accuracy_margin=target["margins"]["accuracy"], is_reference=record is reference) for record in r1]
    actual_pending = [dict(schema=bayes.PENDING_SCHEMA, status="pending_native_measurement",
        identity=local.validate_measurement_metadata(reference["metadata"]), coordinates=point) for point in pending]
    if len(r1) >= len(local.PRIMARY)+2:
        # The bridge-specific initialization heuristic is never entered here.
        gp = bayes.propose(registry, observations, pending=actual_pending, r3_noise=noise,
                           trust_radius=min(2., history["trust_radius"]), seed=seed, max_seconds=5.)
        decision["Bayesian_diagnostics"] = write_new(output/"Bayesian_diagnostics.json", gp)
        if gp["proposal"] is not None:
            decision["status"] = "intrinsic_Bayesian_R1_requires_actual_native_measurement"
            return _request(lock_pin, lock, registry, [gp["proposal"]["coordinates"]], [0], kind="intrinsic_Bayesian_R1_step",
                diagnostics=dict(constrained_noisy_expected_improvement=gp["proposal"]["constrained_noisy_expected_improvement"],
                                 posterior_mean_J=gp["proposal"]["posterior_mean_J"], predictions_are_not_results=True)), decision
        decision["status"] = gp["status"]
        return None, decision
    anchors = [record for record in r1 if record["point_guard_noninferiority"]] or [reference]
    anchor = min(anchors, key=lambda row: scores[row["key"]]["objective"]["J"])
    fitted = local.fit_linear_response([record["coordinates"] for record in r1],
        dict(accuracy=[scores[r["key"]]["residuals"]["normalized_accuracy"] for r in r1],
             DT=[scores[r["key"]]["residuals"]["normalized_DT"] for r in r1]),
        [record["metadata"] for record in r1], registry=registry, anchor_index=r1.index(anchor), pending=pending)
    decision["sensitivity"] = write_new(output/"sensitivity.json", fitted)
    if fitted["status"] != "identified_linear_response":
        point = fitted["suggested_probe"]
        decision["status"] = "intrinsic_sensitivity_requires_actual_independent_probe"
        return (None if point is None else _request(lock_pin, lock, registry, [point["coordinates"]], [0],
            kind="independent_intrinsic_R1_probe", diagnostics=dict(rank=fitted["rank"], coefficients_identified=False))), decision
    proposed = local.propose_local_step(registry, fitted, trust_radius=history["trust_radius"], pending=pending)
    decision["linear_plan"] = proposed
    if proposed["proposal"] is not None and proposed["anchor_J"]-proposed["predicted_J"] > 1e-6:
        decision["status"] = "bounded_intrinsic_LP_R1_requires_actual_measurement"
        return _request(lock_pin, lock, registry, [proposed["proposal"]["coordinates"]], [0], kind="focused_intrinsic_R1_step",
            diagnostics=dict(anchor_J=proposed["anchor_J"], predicted_J=proposed["predicted_J"],
                             predicted_improvement=proposed["anchor_J"]-proposed["predicted_J"])), decision
    if len(r1) == len(local.PRIMARY)+1:
        probe = _diagnostic_axis(registry, records, pending, baseline)
        decision["diagnostic_probe"] = probe
        decision["status"] = "one_actual_membrane_time_diagnostic_before_intrinsic_GP"
        return (None if probe is None else _request(lock_pin, lock, registry, [probe["coordinates"]], [0],
            kind="intrinsic_membrane_diagnostic_R1", diagnostics=probe)), decision
    decision["status"] = "no_new_bounded_intrinsic_step"
    return None, decision


def _emit(output, lock_pin, history, envelope, decision, *, parent_history=None, native_bank=None):
    output = Path(output).resolve()
    next_pin = write_new(output/"next_request.json", envelope) if envelope is not None else None
    updated = deepcopy(history)
    updated["next_request"] = next_pin
    updated["proposal_policy"] = dict(schema="filtered_wang_intrinsic_primary_proposal_policy_v1",
        method_source=pin(__file__), Bayesian_source=pin(bayes.__file__), selected_head_fixed=True,
        physical_parameters_shared_across_classes_images_and_noise=True, scientific_objective_unchanged=True,
        all_five_guard_promotions_required=True, raw_human_upload_allowed=False)
    history_pin = write_new(output/"history.json", updated)
    result = dict(schema=STATE_SCHEMA, task=history["task"], scope=local.SCOPE, bridge_lock=lock_pin,
        selected_head_sha256=history["selected_head_sha256"], parent_history=parent_history,
        actual_history=history_pin, next_request=next_pin, native_bank=native_bank,
        decision=decision, accepted=False, final_identity_locked=False, remote_submissions=0,
        method_source=pin(__file__))
    return write_new(output/"advance.json", result)


def propose(bridge_lock, output, *, history=None, pending_requests=(), seed=0):
    """Prepare the next exact request from a qualified lock; never submit it."""
    lock_pin, lock, target, registry = _read_lock(bridge_lock)
    history_pin, state, collections = _history(history, lock_pin, lock, target, registry)
    output = Path(output).resolve()
    if state.get("next_request") is not None:
        checked(state["next_request"])
        return write_new(output/"advance.json", dict(schema=STATE_SCHEMA, task=lock["task"], scope=local.SCOPE,
            bridge_lock=lock_pin, actual_history=history_pin, next_request=state["next_request"],
            decision=dict(status="await_existing_registered_intrinsic_native_request", accepted=False),
            accepted=False, final_identity_locked=False, remote_submissions=0))
    envelope, decision = _plan(lock_pin, lock, target, registry, state, collections, output,
                               pending_paths=pending_requests, seed=seed)
    return _emit(output, lock_pin, state, envelope, decision, parent_history=history_pin)


def ingest(bridge_lock, bank, history, expected_request, output, *, pending_requests=(), seed=0):
    """Reauthenticate, score and store actual intrinsic R1/R3, then plan locally."""
    lock_pin, lock, target, registry = _read_lock(bridge_lock)
    history_pin, state, collections = _history(history, lock_pin, lock, target, registry)
    request_pin, envelope = _load(expected_request)
    require(state.get("next_request") is not None and state["next_request"]["sha256"] == request_pin["sha256"]
            and envelope["schema"] == NEXT_SCHEMA and envelope["bridge_lock"]["sha256"] == lock_pin["sha256"]
            and envelope["selected_head_sha256"] == lock["selected_head_sha256"],
            "The measured intrinsic request must be the exact registered pending request")
    bank_pin, bank_doc = _load(bank)
    require(bank_pin["sha256"] not in collections, "This exact intrinsic bank was already ingested")
    measured = _verify_bank(bank_pin, lock_pin, lock, target, registry)
    require(measured["request"] == envelope["native_request"], "Measured physical circuit request differs from its registered proposal")
    existing = {record["key"]: record for record in state["records"]}
    new = []
    output = Path(output).resolve()
    for i, record in enumerate(measured["records"]):
        if record["key"] in existing:
            require(i == 0 and checked(record["endpoints"]) == checked(existing[record["key"]]["endpoints"]),
                    "Do not relaunch a previously measured nonzero intrinsic parameter/tier")
            continue
        require(record["key"] not in {r["key"] for r in new}, "Duplicate requested intrinsic physical point")
        retained = {name: value for name, value in record.items() if name not in ("rows", "score_value")}
        retained["score"] = write_new(output/"scores"/(record["key"]+".json"), record["score_value"])
        new.append(retained)
    prior_valid = [checked(record["score"])["objective"]["J"] for record in state["records"]
                   if record["repeat_ids"] == [0] and record["point_guard_noninferiority"]]
    before = min(prior_valid)
    state["records"] = [*state["records"], *new]
    after = min(checked(record["score"])["objective"]["J"] for record in state["records"]
                if record["repeat_ids"] == [0] and record["point_guard_noninferiority"])
    radius = state["trust_radius"]
    failed_prediction = False
    if envelope["kind"] == "focused_intrinsic_R1_step":
        predicted = envelope["diagnostics"]["predicted_improvement"]
        require(math.isfinite(predicted) and predicted > 0, "Focused physical step needs a positive planning prediction")
        gain = envelope["diagnostics"]["anchor_J"]-measured["records"][1]["score_value"]["objective"]["J"]
        failed_prediction = gain < .25*predicted
        if failed_prediction:
            radius = max(.125, radius*.5)
    adaptive_improvement_attempt = envelope["kind"] in ("focused_intrinsic_R1_step", "intrinsic_Bayesian_R1_step")
    improved = after < before-1e-6
    plateau = 0 if improved else state["plateau_rounds"]+int(adaptive_improvement_attempt)
    event = dict(native_bank=bank_pin, deployment=bank_doc["deployment"], cost_ledger=bank_doc["cost_ledger"],
        expected_request=request_pin, new_measurements=[record["key"] for record in new],
        actual_best_five_guard_R1_J_before=before, actual_best_five_guard_R1_J_after=after,
        actual_five_guard_R1_progress=improved, adaptive_improvement_attempt=adaptive_improvement_attempt,
        diagnostic_or_initial_design_not_counted_as_failed_improvement=not adaptive_improvement_attempt,
        failed_prediction=failed_prediction, trust_radius=radius)
    state.update(rounds=[*state["rounds"], event], next_request=None, trust_radius=radius, plateau_rounds=plateau)
    collections[bank_pin["sha256"]] = measured
    next_envelope, decision = _plan(lock_pin, lock, target, registry, state, collections, output,
                                    pending_paths=pending_requests, seed=seed)
    decision.update(failed_prediction=failed_prediction, trust_radius=radius, plateau_rounds=plateau,
                    authoritative_wall_cost_pending=measured["cost"]["authoritative_job_wall_seconds"] is None)
    return _emit(output, lock_pin, state, next_envelope, decision, parent_history=history_pin, native_bank=bank_pin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    locking = sub.add_parser("lock", help="Compute actual paired bridge qualification; emit no lock if unresolved")
    locking.add_argument("--prepared", type=Path, required=True)
    locking.add_argument("--route", type=Path, required=True)
    locking.add_argument("--output", type=Path, required=True)
    locking.add_argument("--mode", choices=(R3_LOCK, RETAINED_LOCK), default=R3_LOCK)
    proposing = sub.add_parser("propose", help="Prepare selected-head PRIMARY4 requests, never launch")
    proposing.add_argument("--bridge-lock", type=Path, required=True)
    proposing.add_argument("--history", type=Path)
    proposing.add_argument("--output", type=Path, required=True)
    proposing.add_argument("--pending-request", type=Path, nargs="*", default=())
    proposing.add_argument("--seed", type=int, default=0)
    ingesting = sub.add_parser("ingest", help="Independently score one actual intrinsic bank and prepare next request")
    ingesting.add_argument("--bridge-lock", type=Path, required=True)
    ingesting.add_argument("--bank", type=Path, required=True)
    ingesting.add_argument("--history", type=Path, required=True)
    ingesting.add_argument("--expected-request", type=Path, required=True)
    ingesting.add_argument("--output", type=Path, required=True)
    ingesting.add_argument("--pending-request", type=Path, nargs="*", default=())
    ingesting.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "lock":
        result = lock_bridge(args.prepared, args.route, args.output, mode=args.mode)
    elif args.command == "propose":
        result = propose(args.bridge_lock, args.output, history=args.history, pending_requests=args.pending_request, seed=args.seed)
    else:
        result = ingest(args.bridge_lock, args.bank, args.history, args.expected_request, args.output,
                        pending_requests=args.pending_request, seed=args.seed)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
