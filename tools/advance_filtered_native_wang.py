"""Ingest independently verified full-cohort native outcomes and plan one step.

This local controller never launches a GPU, changes the human DT clock, or
accepts a prediction as an observed result. Its first loop is the bounded,
post-frozen class-strength stage; successful R3 needs subsequent intrinsic
planning and final R10, rather than a claim of completing the fitting goal.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from behavioral.research import targeted_wang_search as planner
from behavioral.research.filtered_wang_target import score_native
from tools.filtered_wang_native import digest, gain_spec, validate_gain_spec, zero_gain_spec
from tools.run_filtered_native_wang import SCHEMA as PREPARED_SCHEMA, checked, pin, require, write_new


SCHEMA = "filtered_wang_local_advance_v1"
HISTORY_SCHEMA = "filtered_wang_actual_native_history_v1"
NEXT_SCHEMA = "filtered_wang_next_native_request_v1"
BANK_SCHEMA = "filtered_wang_verified_class_gain_bank_v1"
GUARDS = ("choice_jsd", "max_response_bias", "tie_fraction", "timeout_fraction")
VALIDATION_FLAGS = ("kinetic_and_dual_gpu_replay_passed", "runtime_schedule_and_parameters_verified",
                    "strict_25_hz_redecoded", "seed_slot_and_full_coverage_verified", "baseline_replay_passed")


def _load(path_or_pin):
    record = path_or_pin if isinstance(path_or_pin, dict) else pin(path_or_pin)
    return record, checked(record)


def _same_pin(left, right):
    return left["sha256"] == right["sha256"]


def _key(coordinates, repeats):
    return digest(dict(coordinates=list(coordinates), repeats=list(repeats)))


def _duplicate(records, coordinates, repeats):
    return next((r for r in records if r["repeat_ids"] == repeats
                 and np.max(np.abs(np.asarray(r["coordinates"])-coordinates)) <= 1e-8), None)


def _target_state(prepared, task):
    require(prepared.get("schema") == PREPARED_SCHEMA and prepared.get("scope") == planner.SCOPE,
            "Current full-cohort prepared run required")
    pins = prepared["tasks"][task]
    target, lock, registry = (checked(pins[key]) for key in ("target", "reference_lock", "registry"))
    require(lock["task"] == registry["task"] == target["task"] == task
            and registry["phase"] == "bridge" and _same_pin(lock["target"], pins["target"])
            and lock["DT_slope"] == 1. and lock["offset_frozen_for_all_candidates"] is True
            and lock["fitted_DT_regression"] is False and lock["fitted_probabilistic_choice_readout"] is False
            and lock["geometry"]["total_neurons"] == 1000*int(task[0])
            and lock["native_protocol"]["stimulus_duration_ms"] == 500.
            and lock["native_protocol"]["threshold_hz"] == 25., "Prepared target, bridge phase or frozen native clock differs")
    planner.physical_parameters(registry, np.zeros(len(registry["parameters"])))
    baseline = checked(lock["native_bank"])
    original = checked(lock["native_endpoints"])
    require(_same_pin(baseline["endpoints"], lock["native_endpoints"])
            and baseline["parameters"] == lock["intrinsic_parameters"], "Prepared reference endpoints or circuit changed")
    registration = checked(baseline["registration"])
    sensory = registration["tasks"][task]["sensory"]
    return pins, target, lock, registry, baseline, original, sensory


def _cost(bank, inventory):
    cost = checked(bank["cost_ledger"])
    require(cost.get("schema") == "filtered_wang_actual_native_cost_v1"
            and cost.get("synthetic") is False and cost.get("fantasy") is False
            and _same_pin(cost["inventory"], bank["inventory"])
            and cost["remote"]["ref"] == inventory["ref"]
            and cost["remote"]["version"] == inventory["version_number"], "Exact native cost ledger provenance differs")
    seconds = cost.get("authoritative_job_wall_seconds")
    require((seconds is None and cost.get("wall_seconds_status") == "pending_authoritative_remote_runtime")
            or (isinstance(seconds, (int, float)) and not isinstance(seconds, bool)
                and math.isfinite(seconds) and seconds >= 0), "Authoritative runtime must be measured or explicitly pending")
    device = cost["native_device_seconds"]
    require(isinstance(device, (int, float)) and not isinstance(device, bool)
            and math.isfinite(device) and device >= 0, "Actual verified device intervals required")
    require(cost["completed_full_corpus_trials"] == len(bank["records"]), "Native trial cost coverage differs")
    return cost


def _collection(bank_pin, bank, prepared, task, state):
    pins, target, lock, registry, baseline, original, sensory = state
    require(bank.get("schema") == BANK_SCHEMA and bank.get("status") == "independently_verified_native_bank"
            and bank.get("baseline_replay_passed") is True and bank.get("raw_human_outcomes_used") is False
            and _same_pin(bank["baseline_bank"], lock["native_bank"]), "Only independently verified current native banks may enter history")
    require(_same_pin(pin(bank["source"]["path"]), bank["source"]), "Independent collector source changed")
    inventory, deployment = checked(bank["inventory"]), checked(bank["deployment"])
    require(inventory["backup_complete"] is True and inventory["status"] == "backed_up"
            and inventory["session_status"].upper() == "COMPLETE", "Complete exact-version native backup required")
    request, identity = deployment["request"], bank["source_identity"]
    require(request["schema"] == "wang_accuracy_dt_native_requests_v1" and request["task"] == task
            and request["phase"] == "all" and request["filtered_target_sha256"] == target["target_sha256"]
            and request["filtered_target_file_sha256"] == pins["target"]["sha256"]
            and request["baseline_bank_sha256"] == lock["native_bank"]["sha256"]
            and request["base_bridge_sha256"] == sensory["mapping_sha256"]
            and request["base_evidence_sha256"] == sensory["evidence_sha256"]
            and digest(request) == deployment["request_content_sha256"]
            and checked(deployment["plan"]) == checked(baseline["paired_plan"])
            and request["paired_plan_sha256"] == deployment["plan"]["sha256"], "Sealed request differs from exact filtered target, bridge, evidence or paired plan")
    require(identity["task"] == task and identity["phase"] == "all"
            and identity["geometry_sha256"] == lock["geometry"]["geometry_sha256"]
            and identity["protocol_sha256"] == lock["native_protocol"]["protocol_sha256"]
            and identity["package_sha256"] == deployment["package_sha256"]
            and identity["request_sha256"] == deployment["request_content_sha256"]
            and identity["full_images"] == target["images"]
            and inventory["ref"] == deployment["job"]["kernel_slug"]
            and inventory["version_number"] == deployment["submission"]["version_number"], "Native source/package/exact-version identity differs")
    cost = _cost(bank, inventory)
    trials, records = request["trials"], bank["records"]
    require(trials and len(records) == len(trials) and len({r["id"] for r in records}) == len(records)
            and [r["id"] for r in records] == [t["id"] for t in trials], "Every exact requested trial must have one verified record")
    repeats = trials[0]["repeat_ids"]
    require(repeats in ([0], [0, 1, 2]) and all(t["repeat_ids"] == repeats for t in trials),
            "Only matched requested R1 or R3 tiers are admitted; tiers cannot mix")
    require(trials[0]["class_gain_spec"] == zero_gain_spec(int(task[0])), "A verified zero-vector reference must run first")
    reviewed = []
    for trial, record in zip(trials, records, strict=True):
        spec = validate_gain_spec(record["class_gain_spec"], int(task[0]))
        require(trial["parameters"] == record["intrinsic_parameters"] == lock["intrinsic_parameters"]
                and trial["class_gain_spec"] == spec and trial["thresholds_hz"] == [25.]
                and record["repeat_ids"] == repeats and record["task"] == task
                and record["native_controls_eligible"] is True and record.get("synthetic", False) is False
                and record.get("fantasy", False) is False
                and record["geometry_sha256"] == identity["geometry_sha256"]
                and record["protocol_sha256"] == identity["protocol_sha256"]
                and record["base_bridge_sha256"] == sensory["mapping_sha256"]
                and record["filtered_target_sha256"] == target["target_sha256"], "Trial changed a fixed physical parameter, scope, target or requested tier")
        validation = checked(record["native_validation"])
        require(record["native_validation"]["sha256"] == record["native_validation_sha256"]
                and validation["schema"] == "filtered_wang_trial_native_validation_v1"
                and validation["trial"] == record["id"]
                and validation["physical_trial_identity"] == record["physical_trial_identity"]
                and validation["source_identity"] == identity and _same_pin(validation["inventory"], bank["inventory"])
                and all(validation.get(name) is True for name in VALIDATION_FLAGS)
                and validation.get("synthetic") is False and validation.get("fantasy") is False
                and validation.get("actual_native_execution") is True, "Actual native validation and baseline replay attestations are required")
        rows = checked(record["endpoints"])
        require(all(row["geometry_sha256"] == identity["geometry_sha256"]
                    and row["native_protocol_sha256"] == identity["protocol_sha256"]
                    and row["total_neurons"] == 1000*int(task[0]) for row in rows), "Native endpoint geometry or protocol differs")
        x = [(v-row["center"])/row["step"] for v, row in zip(spec["coordinates"], registry["parameters"], strict=True)]
        point = planner.physical_parameters(registry, x)
        metadata = dict(schema=planner.MEASUREMENT_SCHEMA, actual_native_measurement=True, native_validated=True,
            native_controls_eligible=True, synthetic=False, fantasy=False, task=task, scope=planner.SCOPE,
            target_sha256=target["target_sha256"], protocol_sha256=identity["protocol_sha256"],
            geometry_sha256=identity["geometry_sha256"], bridge_sha256=sensory["mapping_sha256"],
            native_validation_sha256=record["native_validation_sha256"], neurons=1000*int(task[0]),
            stimulus_duration_ms=500., threshold_hz=25., repeat_ids=repeats, residual_normalization="registered_margins")
        planner.validate_measurement_metadata(metadata, task=task)
        reviewed.append(dict(id=record["id"], key=_key(x, repeats), coordinates=x, parameters=point,
            class_gain_spec=spec, repeat_ids=repeats, native_bank=bank_pin, endpoints=record["endpoints"],
            native_validation=record["native_validation"], metadata=metadata, rows=rows))
    zero = reviewed[0]
    # Independently confirm endpoint replay locally as well as the collector's
    # raw-trajectory replay. R3's new seeds are paired below, never invented.
    require([r for r in zero["rows"] if r["repeat"] == 0] == original,
            "Zero-vector repeat-0 endpoints differ from the preserved native reference")
    for record in reviewed:
        score = score_native(target, record["rows"], lock["DT_offset_s"], reference_rows=zero["rows"])
        require(score["repeats"] == repeats, "Observed repeat tier differs from the requested tier")
        record["score_value"] = score
        record["guard_deltas"] = {name: score["metrics"][name] for name in GUARDS}
    zero_score = reviewed[0]["score_value"]
    for record in reviewed:
        record["guard_deltas"] = {name: record["score_value"]["metrics"][name]-zero_score["metrics"][name] for name in GUARDS}
        record["point_guard_noninferiority"] = all(delta <= 1e-12 for delta in record["guard_deltas"].values())
    return reviewed, request, cost


def _prior(history, prepared_pin, task, target, registry):
    if history is None:
        return None, dict(schema=HISTORY_SCHEMA, task=task, scope=planner.SCOPE, prepared_run=prepared_pin,
                         target_sha256=target["target_sha256"], registry_sha256=registry["registry_sha256"],
                         records=[], rounds=[], trust_radius=1., plateau_rounds=0, accepted=False)
    history_pin, result = _load(history)
    require(result["schema"] == HISTORY_SCHEMA and result["task"] == task and result["scope"] == planner.SCOPE
            and _same_pin(result["prepared_run"], prepared_pin) and result["target_sha256"] == target["target_sha256"]
            and result["registry_sha256"] == registry["registry_sha256"] and result["accepted"] is False,
            "Historical measurements belong to a different target/protocol/registry")
    for record in result["records"]:
        score = checked(record["score"])
        checked(record["endpoints"])
        checked(record["native_validation"])
        checked(record["native_bank"])
        planner.validate_measurement_metadata(record["metadata"], task=task)
        require(score["target_sha256"] == target["target_sha256"] and score["actual_native_objective"] is True,
                "History contains an unmeasured objective")
    for event in result["rounds"]:
        checked(event["native_bank"])
        checked(event["cost_ledger"])
    return history_pin, result


def _pending(paths, task, target_sha, registry):
    coordinates, keys, pins = [], set(), []
    for path in paths:
        receipt, request = _load(path)
        require(request["schema"] == NEXT_SCHEMA and request["task"] == task
                and request["target_sha256"] == target_sha, "Pending request belongs to a different target")
        pins.append(receipt)
        for trial in request["native_request"]["trials"][1:]:
            spec = validate_gain_spec(trial["class_gain_spec"], int(task[0]))
            x = [(v-row["center"])/row["step"] for v, row in zip(spec["coordinates"], registry["parameters"], strict=True)]
            keys.add(_key(x, trial["repeat_ids"]))
            if trial["repeat_ids"] == [0]:
                coordinates.append(x)
    return coordinates, keys, pins


def _request(source_request, task, target, registry, coordinates, repeats, *, kind, diagnostics):
    point = planner.physical_parameters(registry, coordinates)
    v = [point[name] for name in registry["relative_class_log_gain"]["names"]]
    fixed = dict(source_request["trials"][0]["parameters"])
    trial_id = kind+"-"+digest(dict(v=v, repeats=repeats))[:12]
    def trial(name, spec):
        return dict(id=name, parameters=fixed, repeat_ids=repeats, threshold_hz=25.,
                    thresholds_hz=[25.], class_gain_spec=spec)
    native = dict(source_request)
    native["trials"] = [trial("reference-zero", zero_gain_spec(int(task[0]))), trial(trial_id, gain_spec(v, int(task[0])))]
    return dict(schema=NEXT_SCHEMA, task=task, scope=planner.SCOPE, target_sha256=target["target_sha256"],
        kind=kind, native_request=native, normalized_coordinates=list(coordinates),
        actual_native_measurements_required=True, accepted=False, final_identity_locked=False,
        remote_submissions=0, diagnostics=diagnostics)


def advance(prepared, bank, output, *, history=None, expected_request=None, pending_requests=(),
            trust_radius=None, minimum_improvement=1e-6):
    """Score one exact collected task; emit immutable actual history and one request."""
    require(math.isfinite(minimum_improvement) and minimum_improvement > 0, "Positive improvement threshold required")
    prepared_pin, prepared_doc = _load(prepared)
    bank_pin, bank_doc = _load(bank)
    task = bank_doc["source_identity"]["task"]
    require(task in ("3class", "4class"), "Current three/four choice task required")
    state = _target_state(prepared_doc, task)
    pins, target, lock, registry, _, _, _ = state
    reviewed, request, cost = _collection(bank_pin, bank_doc, prepared_doc, task, state)
    prior_pin, actual_history = _prior(history, prepared_pin, task, target, registry)
    require(not any(event["native_bank"]["sha256"] == bank_pin["sha256"] for event in actual_history["rounds"]),
            "This exact collected bank was already ingested")
    expected_pin = None
    if actual_history["rounds"]:
        require(expected_request is not None and actual_history.get("next_request") is not None,
                "Adaptive continuation requires its exact prior next-step request pin")
    if expected_request is not None:
        expected_pin, expected = _load(expected_request)
        require(expected["schema"] == NEXT_SCHEMA and expected["task"] == task
                and expected["target_sha256"] == target["target_sha256"]
                and expected["native_request"] == request, "Measured request differs from the pinned next-step request")
        if actual_history["rounds"]:
            require(_same_pin(actual_history["next_request"], expected_pin), "Expected request was not emitted by this actual history")
    if not actual_history["rounds"]:
        require(request["trials"][0]["repeat_ids"] == [0], "Initial intake must be current native R1")
        initial = checked(pins["initial_probes"])
        permitted = [np.asarray(p["coordinates"]) for p in initial["probes"]]
        require(all(any(np.max(np.abs(np.asarray(r["coordinates"])-x)) < 1e-8 for x in permitted)
                    for r in reviewed[1:]), "Initial measurements must be registered independent axis probes")
    pending, pending_keys, pending_pins = _pending(pending_requests, task, target["target_sha256"], registry)
    old_records = actual_history["records"]
    r1_old = [r for r in old_records if r["repeat_ids"] == [0]]
    previous_best = min((checked(r["score"])["objective"]["J"] for r in r1_old), default=None)
    new_records = []
    for index, record in enumerate(reviewed):
        known = _duplicate(old_records, record["coordinates"], record["repeat_ids"])
        if known is not None:
            require(index == 0 and _same_pin(record["endpoints"], known["endpoints"]),
                    "A measured nonzero parameter/tier cannot be submitted again")
            continue
        require(_duplicate(new_records, record["coordinates"], record["repeat_ids"]) is None,
                "Duplicate parameter coordinates in native bank")
        require(record["score_value"]["actual_native_objective"] is True,
                "All ingested cells need actual native DTs; no surrogate or imputation allowed")
        new_records.append(dict(record))
    radius = actual_history["trust_radius"] if trust_radius is None else trust_radius
    require(isinstance(radius, (int, float)) and math.isfinite(radius) and 0 < radius <= 5., "Bounded positive normalized trust radius required")
    failed_prediction = False
    if expected_request is not None and expected["kind"] == "focused_R1_step":
        predicted_gain = expected["diagnostics"]["predicted_improvement"]
        require(math.isfinite(predicted_gain) and predicted_gain > 0, "Prior focused step lacks a positive predicted gain")
        candidate_J = reviewed[1]["score_value"]["objective"]["J"]
        actual_gain = expected["diagnostics"]["anchor_J"]-candidate_J
        failed_prediction = actual_gain < .25*predicted_gain
        if failed_prediction:
            radius = max(.125, radius*.5)
    output = Path(output).resolve()
    for record in new_records:
        score_pin = write_new(output/"scores"/(record["key"]+".json"), record.pop("score_value"))
        record.pop("rows")
        record["score"] = score_pin
    records = [*old_records, *new_records]
    r1 = [r for r in records if r["repeat_ids"] == [0]]
    require(r1 and any(not any(r["coordinates"]) for r in r1), "Actual current zero reference R1 required")
    values = {r["key"]: checked(r["score"]) for r in records}
    current_best = min(values[r["key"]]["objective"]["J"] for r in r1)
    has_r1_trials = request["trials"][0]["repeat_ids"] == [0] and len(reviewed) > 1
    improved = previous_best is None or current_best < previous_best-minimum_improvement
    plateau = 0 if improved else actual_history["plateau_rounds"]+int(has_r1_trials)
    decision = dict(status="no_positive_identified_progress", accepted=False, final_identity_locked=False,
                    actual_best_R1_J=current_best, trust_radius=radius, failed_prediction=failed_prediction,
                    plateau_rounds=plateau, predictions_are_not_results=True)
    next_request = None
    # R3 results are compared both in aggregate and by their paired native seed.
    r3 = [r for r in records if r["repeat_ids"] == [0, 1, 2]]
    confirmed_keys = {_key(r["coordinates"], [0]) for r in r3 if any(r["coordinates"])}
    if request["trials"][0]["repeat_ids"] == [0, 1, 2]:
        zero_rows = reviewed[0]["rows"]
        for record in reviewed[1:]:
            candidate_rows = record["rows"]
            deltas = []
            for rep in (0, 1, 2):
                left = score_native(target, [r for r in zero_rows if r["repeat"] == rep], lock["DT_offset_s"])
                right = score_native(target, [r for r in candidate_rows if r["repeat"] == rep], lock["DT_offset_s"])
                deltas.append(right["objective"]["J"]-left["objective"]["J"])
            record_score = values[record["key"]]
            zero_score = values[reviewed[0]["key"]]
            if (all(delta <= 0 for delta in deltas) and np.mean(deltas) < -minimum_improvement
                    and record_score["objective"]["J"] < zero_score["objective"]["J"]-minimum_improvement
                    and record["point_guard_noninferiority"]):
                decision.update(status="bridge_R3_promising_requires_intrinsic_stage", selected_bridge=record["class_gain_spec"],
                                paired_R3_J_deltas=deltas, final_R10_still_required=True)
                break
    if decision["status"] == "no_positive_identified_progress" and plateau >= 2:
        decision["status"] = "plateau_requires_bottleneck_review"
    if decision["status"] == "no_positive_identified_progress":
        zero = next(r for r in r1 if not any(r["coordinates"]))
        zero_J = values[zero["key"]]["objective"]["J"]
        promising = [r for r in r1 if any(r["coordinates"]) and r["key"] not in confirmed_keys
                     and _key(r["coordinates"], [0, 1, 2]) not in pending_keys
                     and values[r["key"]]["objective"]["J"] < zero_J-minimum_improvement]
        if promising:
            nominee = min(promising, key=lambda r: (not r["point_guard_noninferiority"], values[r["key"]]["objective"]["J"]))
            decision.update(status="actual_R1_promising_requires_paired_R3",
                nominated_actual_R1_J=values[nominee["key"]]["objective"]["J"],
                guard_review_required=not nominee["point_guard_noninferiority"])
            next_request = _request(request, task, target, registry, nominee["coordinates"], [0, 1, 2],
                                    kind="paired_R3_confirmation", diagnostics=decision.copy())
        else:
            anchors = [r for r in r1 if r["point_guard_noninferiority"] and r["key"] not in confirmed_keys] or [zero]
            anchor = min(anchors, key=lambda r: values[r["key"]]["objective"]["J"])
            fitted = planner.fit_linear_response([r["coordinates"] for r in r1],
                dict(accuracy=[values[r["key"]]["residuals"]["normalized_accuracy"] for r in r1],
                     DT=[values[r["key"]]["residuals"]["normalized_DT"] for r in r1]),
                [r["metadata"] for r in r1], registry=registry, anchor_index=r1.index(anchor), pending=pending)
            decision["linear_response"] = fitted
            proposed = planner.propose_local_step(registry, fitted, trust_radius=radius, pending=pending)
            decision["local_plan"] = proposed
            if fitted["status"] == "needs_independent_probe":
                probe = fitted["suggested_probe"]
                if probe is not None:
                    decision["status"] = "needs_independent_native_probe"
                    next_request = _request(request, task, target, registry, probe["coordinates"], [0],
                                            kind="independent_R1_probe", diagnostics={"rank": fitted["rank"], "reason": fitted["reason"]})
            elif proposed["proposal"] is not None and proposed["anchor_J"]-proposed["predicted_J"] > minimum_improvement:
                decision["status"] = "focused_R1_step_requires_actual_measurement"
                next_request = _request(request, task, target, registry, proposed["proposal"]["coordinates"], [0],
                    kind="focused_R1_step", diagnostics=dict(anchor_J=proposed["anchor_J"], predicted_J=proposed["predicted_J"],
                        predicted_improvement=proposed["anchor_J"]-proposed["predicted_J"], trust_radius=radius))
            elif proposed["status"] == "optimum_already_measured_or_pending":
                decision["status"] = "no_new_positive_step_or_confirmation_available"
    event = dict(native_bank=bank_pin, deployment=bank_doc["deployment"], cost_ledger=bank_doc["cost_ledger"],
        previous_best_R1_J=previous_best, actual_best_R1_J=current_best, actual_R1_improvement=improved,
        request_tier=len(request["trials"][0]["repeat_ids"]), failed_prediction=failed_prediction,
        trust_radius=radius, new_measurements=[r["key"] for r in new_records])
    actual_history.update(records=records, rounds=[*actual_history["rounds"], event], trust_radius=radius,
                          plateau_rounds=plateau)
    next_pin = write_new(output/"next_request.json", next_request) if next_request is not None else None
    actual_history["next_request"] = next_pin
    history_pin = write_new(output/"history.json", actual_history)
    result = dict(schema=SCHEMA, task=task, scope=planner.SCOPE, prepared_run=prepared_pin, native_bank=bank_pin,
        previous_history=prior_pin, expected_request=expected_pin, pending_requests=pending_pins,
        actual_history=history_pin, next_request=next_pin, decision=decision, cost_ledger=bank_doc["cost_ledger"],
        authoritative_wall_cost_pending=cost["authoritative_job_wall_seconds"] is None,
        controller_source=pin(__file__), planner_source=pin(planner.__file__),
        remote_submissions=0, accepted=False, final_identity_locked=False)
    return write_new(output/"advance.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--expected-request", type=Path)
    parser.add_argument("--pending-request", type=Path, nargs="*", default=())
    parser.add_argument("--trust-radius", type=float)
    args = parser.parse_args()
    print(json.dumps(advance(args.prepared, args.bank, args.output, history=args.history,
        expected_request=args.expected_request, pending_requests=args.pending_request, trust_radius=args.trust_radius)))


if __name__ == "__main__":
    main()
