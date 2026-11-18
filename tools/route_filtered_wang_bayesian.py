"""Authenticate actual native history and route one future Bayesian/native step.

Frozen collection, scoring and advance sources are imported unchanged. This
router writes a new history and request; it neither rewrites the old history nor
launches a GPU. All five guard traces remain separate from the scientific J.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
import time

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_variable] = "1"
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from behavioral.research import filtered_wang_bayesian as bayes
from behavioral.research import targeted_wang_search as local
from behavioral.research.filtered_wang_target import score_native
from tools import advance_filtered_native_wang as frozen
from tools.filtered_wang_native import digest, validate_gain_spec, zero_gain_spec
from tools.run_filtered_native_wang import checked, pin, require, write_new


SCHEMA = "filtered_wang_authenticated_Bayesian_route_v1"
REGISTRATION_SCHEMA = "filtered_wang_native_proposal_registration_v1"
POLICY = "authenticated_local_Bayesian_native_routing_v1"


def _file_pin(receipt):
    require(pin(receipt["path"])["sha256"] == receipt["sha256"], "Pinned source or scientific artifact changed")


def _load(value):
    return frozen._load(value)


def _equal(left, right, description):
    require(left == right, description+" differs from recomputed independently verified native outcomes")


def _registration(receipt, prepared_pin, task):
    registration = checked(receipt)
    require(registration["schema"] == REGISTRATION_SCHEMA and registration["task"] == task
            and registration["scope"] == local.SCOPE
            and registration["prepared_run"]["sha256"] == prepared_pin["sha256"],
            "Proposal registration belongs to another preparation or task")
    source = checked(registration["source_advance"])
    parent = checked(registration["parent_history"])
    require(source["schema"] == frozen.SCHEMA and source["task"] == parent["task"] == task
            and source["actual_history"]["sha256"] == registration["parent_history"]["sha256"]
            and source["prepared_run"]["sha256"] == parent["prepared_run"]["sha256"] == prepared_pin["sha256"],
            "Proposal registration is not rooted in the matching actual advance/history")
    for source_pin in registration["source_pins"]:
        _file_pin(source_pin)
    for name in ("backend_diagnostics", "R3_noise_provenance", "five_guard_review"):
        if registration.get(name) is not None:
            checked(registration[name])
    for cost_pin in registration["exact_cost_ledgers"]:
        checked(cost_pin)
    return registration


def _authenticate(prepared_pin, prepared, task, history_pin, state, *, cache, deadline):
    """Recompute every scored record from every independently collected bank."""
    pins, target, lock, registry, _, _, _ = state
    _, history = frozen._prior(history_pin, prepared_pin, task, target, registry)
    require(history["rounds"] and history["records"] and len(history["rounds"]) <= 24
            and len(history["records"]) <= 64, "A small actual native history is required")
    expected, collections, cost_pins, registration_pins = {}, {}, [], []
    for event in history["rounds"]:
        require(time.monotonic() < deadline, "Native history authentication CPU budget expired")
        receipt = event["native_bank"]
        key = receipt["sha256"]
        require(key not in collections, "An exact bank cannot be charged or ingested twice")
        if key not in cache:
            bank = checked(receipt)
            reviewed, request, cost = frozen._collection(receipt, bank, prepared, task, state)
            cache[key] = dict(bank=bank, reviewed=reviewed, request=request, cost=cost)
        collection = collections[key] = cache[key]
        require(collection["bank"]["source_identity"]["task"] == task,
                "Historical bank belongs to another task")
        _equal(event["cost_ledger"]["sha256"], collection["bank"]["cost_ledger"]["sha256"], "Historical cost pin")
        _equal(event["deployment"]["sha256"], collection["bank"]["deployment"]["sha256"], "Historical deployment pin")
        new_keys = []
        for index, record in enumerate(collection["reviewed"]):
            if record["key"] in expected:
                require(index == 0 and record["endpoints"]["sha256"] == expected[record["key"]]["endpoints"]["sha256"],
                        "Repeated nonzero parameter/tier or altered reference cannot inflate actual history")
            else:
                expected[record["key"]] = record
                new_keys.append(record["key"])
        _equal(set(event["new_measurements"]), set(new_keys), "Round-to-measurement linkage")
        cost_pins.append(collection["bank"]["cost_ledger"])
    actual_keys = [record["key"] for record in history["records"]]
    require(len(set(actual_keys)) == len(actual_keys) and set(actual_keys) == set(expected),
            "History must contain every actual unique collected measurement exactly once")
    actual = {}
    for record in history["records"]:
        rebuilt = expected[record["key"]]
        for name in ("coordinates", "parameters", "class_gain_spec", "repeat_ids", "metadata", "guard_deltas",
                     "point_guard_noninferiority"):
            _equal(record[name], rebuilt[name], "Recorded "+name)
        for name in ("native_bank", "endpoints", "native_validation"):
            _equal(record[name]["sha256"], rebuilt[name]["sha256"], "Recorded "+name+" pin")
            _file_pin(record[name])
        score = checked(record["score"])
        _equal(score, rebuilt["score_value"], "Pinned scientific score")
        actual[record["key"]] = dict(record=record, rebuilt=rebuilt, score=score)
    policy = history.get("proposal_policy")
    if policy is not None:
        require(policy["schema"] == POLICY, "Unknown prior proposal policy")
        for source in policy["source_pins"]:
            _file_pin(source)
        _registration(policy["registration"], prepared_pin, task)
        registration_pins.append(policy["registration"])
    return dict(pin=history_pin, history=history, actual=actual, collections=collections,
                costs=cost_pins, policy_registrations=registration_pins)


def _observations(authenticated):
    records = list(authenticated["actual"].values())
    r1 = [item for item in records if item["record"]["repeat_ids"] == [0]]
    references = [item for item in r1 if not any(item["record"]["coordinates"])]
    require(len(references) == 1, "One actual current R1 reference is mandatory")
    reference = references[0]
    return r1, reference


def _r3_noise(auth, state, output):
    _, target, lock, _, _, _, _ = state
    r1, _ = _observations(auth)
    result, traces = [], []
    for item in auth["actual"].values():
        record = item["record"]
        if record["repeat_ids"] != [0, 1, 2]:
            continue
        require(any(np.allclose(record["coordinates"], other["record"]["coordinates"], rtol=0, atol=1e-8) for other in r1),
                "R3 noise cannot substitute for an absent R1 observation")
        collection = auth["collections"][record["native_bank"]["sha256"]]
        reference_rows = collection["reviewed"][0]["rows"]
        rows = item["rebuilt"]["rows"]
        repeat_outcomes, score_pins = [], []
        for rep in (0, 1, 2):
            left_rows = [row for row in reference_rows if row["repeat"] == rep]
            right_rows = [row for row in rows if row["repeat"] == rep]
            left = score_native(target, left_rows, lock["DT_offset_s"], reference_rows=left_rows)
            right = score_native(target, right_rows, lock["DT_offset_s"], reference_rows=left_rows)
            require(left["actual_native_objective"] and right["actual_native_objective"],
                    "Every actual R3 repeat must have native DT cells; no imputation")
            guards = {name: right["metrics"][name]-left["metrics"][name] for name in bayes.GUARDS}
            repeat_outcomes.append(dict(repeat=rep, J=right["objective"]["J"],
                residuals=dict(accuracy=right["residuals"]["normalized_accuracy"], DT=right["residuals"]["normalized_DT"]),
                guard_deltas=guards, accuracy_margin=target["margins"]["accuracy"],
                accuracy_mae=right["metrics"]["accuracy_mae"], reference_accuracy_mae=left["metrics"]["accuracy_mae"]))
            score_pins.append(dict(repeat=rep,
                candidate=write_new(output/"R3_repeat_scores"/(record["key"]+f"_r{rep}.json"), right),
                reference=write_new(output/"R3_repeat_scores"/(record["key"]+f"_reference_r{rep}.json"), left)))
        result.append(dict(schema=bayes.NOISE_SCHEMA, coordinates=record["coordinates"],
                           metadata=record["metadata"], per_repeat=repeat_outcomes))
        traces.append(dict(key=record["key"], native_bank=record["native_bank"], endpoints=record["endpoints"],
            native_validation=record["native_validation"], per_repeat_scores=score_pins,
            single_repeat_variance_not_divided_by_three=True))
    return result, traces


def _native_request(envelope, state, template):
    pins, target, lock, registry, _, _, _ = state
    require(envelope.get("schema") == frozen.NEXT_SCHEMA and envelope.get("task") == target["task"]
            and envelope.get("scope") == local.SCOPE and envelope.get("target_sha256") == target["target_sha256"]
            and envelope.get("actual_native_measurements_required") is True and envelope.get("accepted") is False
            and envelope.get("remote_submissions") == 0 and envelope.get("final_identity_locked") is False,
            "Pending or routed native request must be an exact unaccepted registered proposal")
    request = envelope["native_request"]
    require(set(request) == set(template)
            and all(request[name] == template[name] for name in template if name != "trials"),
            "Native request changed a pinned target, bridge, evidence, protocol or paired plan")
    trials = request["trials"]
    require(len(trials) == 2 and trials[0]["class_gain_spec"] == zero_gain_spec(int(target["task"][0])),
            "One zero-vector reference and one distinct candidate are required")
    repeats = trials[0]["repeat_ids"]
    require(repeats in ([0], [0, 1, 2]) and all(trial["repeat_ids"] == repeats for trial in trials),
            "Requested native tiers must remain paired R1 or R3")
    points = []
    for trial in trials:
        spec = validate_gain_spec(trial["class_gain_spec"], int(target["task"][0]))
        require(trial["parameters"] == lock["intrinsic_parameters"] and trial["thresholds_hz"] == [25.]
                and trial["threshold_hz"] == 25., "Bridge request changed current intrinsic circuit or readout")
        x = np.array([(v-row["center"])/row["step"] for v, row in zip(spec["coordinates"], registry["parameters"], strict=True)])
        local.physical_parameters(registry, x)
        points.append(x)
    require(np.max(np.abs(points[1]-points[0])) > 1e-8, "A pending candidate cannot be another zero reference")
    require(np.allclose(envelope["normalized_coordinates"], points[1], rtol=0, atol=1e-8),
            "Request envelope coordinates differ from the actual native class vector")
    return points[1], repeats


def _pending(paths, pending_histories, prepared_pin, prepared, task, state, auth, *, cache, deadline, template):
    allowed = {auth["history"]["next_request"]["sha256"]} if auth["history"].get("next_request") else set()
    for parent in pending_histories:
        receipt, _ = _load(parent)
        other = _authenticate(prepared_pin, prepared, task, receipt, state, cache=cache, deadline=deadline)
        if other["history"].get("next_request"):
            allowed.add(other["history"]["next_request"]["sha256"])
    identity = next(iter(auth["actual"].values()))["record"]["metadata"]
    identity = local.validate_measurement_metadata(dict(identity, repeat_ids=[0]))
    points, reservations, receipts = [], [], []
    measured = [item["record"] for item in auth["actual"].values()]
    for value in paths:
        receipt, request = _load(value)
        if receipt["sha256"] not in allowed:
            require("proposal_registration" in request, "Pending point has no authenticated history registration")
            registration = _registration(request["proposal_registration"], prepared_pin, task)
            require(registration["native_request_sha256"] == digest(request["native_request"]),
                    "Pending registration does not bind this exact native request")
            parent = _authenticate(prepared_pin, prepared, task, registration["parent_history"], state,
                                   cache=cache, deadline=deadline)
            require(parent["history"]["task"] == task, "Pending registration is foreign")
        point, repeats = _native_request(request, state, template)
        require(not any(repeats == prior["repeats"] and np.allclose(point, prior["coordinates"], atol=1e-8, rtol=0)
                        for prior in reservations), "Duplicate registered pending point")
        require(not any(repeats == prior["repeat_ids"] and np.allclose(point, prior["coordinates"], atol=1e-8, rtol=0)
                        for prior in measured), "Pending point/tier was already measured")
        reservations.append(dict(coordinates=point.tolist(), repeats=repeats))
        receipts.append(receipt)
        if repeats == [0]:
            points.append(dict(schema=bayes.PENDING_SCHEMA, status="pending_native_measurement",
                               identity=identity, coordinates=point.tolist()))
    return points, reservations, receipts


def _promotion_traces(auth, noise):
    traces = []
    for record in noise:
        if not any(record["coordinates"]):
            continue
        actual = next(item for item in auth["actual"].values()
                      if item["record"]["repeat_ids"] == [0, 1, 2]
                      and np.allclose(item["record"]["coordinates"], record["coordinates"], rtol=0, atol=1e-8))
        collection = auth["collections"][actual["record"]["native_bank"]["sha256"]]
        reference = collection["reviewed"][0]["score_value"]
        score = actual["score"]
        guards = {name: score["metrics"][name]-reference["metrics"][name] for name in bayes.GUARDS}
        traces.append(dict(coordinates=record["coordinates"], native_bank=actual["record"]["native_bank"],
            aggregate_J_delta=score["objective"]["J"]-reference["objective"]["J"],
            aggregate_guard_deltas=guards, all_five_point_guards_noninferior=all(value <= 1e-12 for value in guards.values()),
            paired_repeat_accuracy_deltas=[row["guard_deltas"]["accuracy_mae"] for row in record["per_repeat"]],
            every_paired_repeat_accuracy_noninferior=all(row["guard_deltas"]["accuracy_mae"] <= 1e-12 for row in record["per_repeat"]),
            paired_uncertainty_review_required=True, scientific_promotion_allowed=False,
            final_identity_locked=False, accepted=False))
    return traces


def _nominated_R3_review(traces, selected_bridge, latest_bank, registry):
    """Historical failures remain evidence; only the current nominee is reviewed."""
    spec = validate_gain_spec(selected_bridge, int(registry["task"][0]))
    point = np.array([(value-row["center"])/row["step"] for value, row in
                      zip(spec["coordinates"], registry["parameters"], strict=True)])
    matching = [trace for trace in traces if trace["native_bank"]["sha256"] == latest_bank["sha256"]
                and np.allclose(trace["coordinates"], point, rtol=0, atol=1e-8)]
    require(len(matching) == 1, "Latest nominated bridge requires exactly one current actual R3 guard trace")
    nominee = matching[0]
    status = "actual_R3_requires_independent_five_guard_uncertainty_review"
    if not nominee["all_five_point_guards_noninferior"] or not nominee["every_paired_repeat_accuracy_noninferior"]:
        status = "R3_accuracy_or_other_guard_blocks_automatic_promotion"
    return status, nominee


def route(prepared, advance_result, output, *, pending_requests=(), pending_histories=(),
          seed=0, gp_max_seconds=5., authentication_max_seconds=60., candidate_count=64, mc_samples=256):
    require(math.isfinite(authentication_max_seconds) and 0 < authentication_max_seconds <= 120.,
            "Bounded local authentication budget required")
    deadline = time.monotonic()+authentication_max_seconds
    prepared_pin, prepared_doc = _load(prepared)
    advance_pin, advance_doc = _load(advance_result)
    task = advance_doc["task"]
    require(advance_doc["schema"] == frozen.SCHEMA and advance_doc["scope"] == local.SCOPE
            and advance_doc["prepared_run"]["sha256"] == prepared_pin["sha256"]
            and advance_doc["accepted"] is False and advance_doc["remote_submissions"] == 0,
            "Current unaccepted actual advance result required")
    for name in ("controller_source", "planner_source"):
        _file_pin(advance_doc[name])
    state = frozen._target_state(prepared_doc, task)
    _, target, _, registry, _, _, _ = state
    cache = {}
    auth = _authenticate(prepared_pin, prepared_doc, task, advance_doc["actual_history"], state, cache=cache, deadline=deadline)
    require(auth["history"]["rounds"][-1]["native_bank"]["sha256"] == advance_doc["native_bank"]["sha256"],
            "Advance result does not identify its latest actual collected round")
    require(auth["history"].get("next_request") == advance_doc.get("next_request"), "Advance and actual history next-request pins differ")
    latest = auth["collections"][advance_doc["native_bank"]["sha256"]]
    template = latest["request"]
    paths = [*advance_doc.get("pending_requests", []), *pending_requests]
    # Repeated references to the same registered pending receipt are one reservation.
    unique_paths = {}
    for value in paths:
        receipt, _ = _load(value)
        unique_paths[receipt["sha256"]] = receipt
    pending, reservations, pending_pins = _pending(list(unique_paths.values()), pending_histories,
        prepared_pin, prepared_doc, task, state, auth, cache=cache, deadline=deadline, template=template)
    output = Path(output).resolve()
    noise, noise_traces = _r3_noise(auth, state, output)
    promotion = _promotion_traces(auth, noise)
    r1, reference = _observations(auth)
    observations = [bayes.observation_from_score(item["record"], item["score"], reference_score=reference["score"],
        accuracy_margin=target["margins"]["accuracy"], is_reference=item is reference) for item in r1]
    decision = dict(status="authenticated_history_ready", accepted=False, scientific_promotion_allowed=False,
        all_five_guards_required_for_promotion=True, current_frozen_advance_models_only_four_guards=True,
        paired_uncertainty_review_required=True, final_R10_still_required=True)
    envelope = None
    backend = None
    old_next = checked(advance_doc["next_request"]) if advance_doc.get("next_request") else None
    existing_R3 = old_next is not None and old_next.get("kind") == "paired_R3_confirmation"
    if existing_R3:
        point, repeats = _native_request(old_next, state, template)
        if any(reservation["repeats"] == repeats and np.allclose(point, reservation["coordinates"], rtol=0, atol=1e-8)
               for reservation in reservations):
            decision["status"] = "await_registered_paired_R3_before_additional_search"
        else:
            envelope = deepcopy(old_next)
            decision["status"] = "preserved_actual_R1_to_paired_R3_priority"
    elif advance_doc["decision"]["status"] == "bridge_R3_promising_requires_intrinsic_stage":
        require(bool(promotion), "An actual R3 promotion trace is required")
        decision["status"], decision["nominated_R3_guard_trace"] = _nominated_R3_review(
            promotion, advance_doc["decision"]["selected_bridge"], advance_doc["native_bank"], registry)
    elif auth["history"]["plateau_rounds"] >= 2:
        decision["status"] = "two_actual_nonimproving_rounds_require_bottleneck_review"
    else:
        # A real J improvement is investigated at paired R3 before a new GP point,
        # even when point-estimate accuracy needs the separate uncertainty review.
        confirmed = [row["coordinates"] for row in noise if any(row["coordinates"])]
        promising = [item for item in r1 if any(item["record"]["coordinates"])
            and item["score"]["objective"]["J"] < reference["score"]["objective"]["J"]-1e-6
            and not any(np.allclose(item["record"]["coordinates"], point, rtol=0, atol=1e-8) for point in confirmed)
            and not any(p["repeats"] == [0, 1, 2] and np.allclose(item["record"]["coordinates"], p["coordinates"], rtol=0, atol=1e-8)
                        for p in reservations)]
        if promising:
            best = min(promising, key=lambda item: item["score"]["objective"]["J"])
            envelope = frozen._request(template, task, target, registry, best["record"]["coordinates"], [0, 1, 2],
                kind="paired_R3_confirmation", diagnostics=dict(actual_R1_J=best["score"]["objective"]["J"],
                    all_five_guard_uncertainty_review_required=True, predictions_are_not_results=True))
            decision["status"] = "actual_R1_promising_requires_paired_R3_before_Bayesian_step"
        elif any(p["repeats"] == [0, 1, 2] for p in reservations):
            decision["status"] = "await_registered_paired_R3_before_additional_search"
        else:
            backend = bayes.propose(registry, observations, pending=pending, r3_noise=noise,
                trust_radius=min(2., auth["history"]["trust_radius"]), seed=seed,
                candidate_count=candidate_count, mc_samples=mc_samples, max_seconds=gp_max_seconds)
            probe = backend.get("initialization_probe", {}).get("proposal")
            candidate = backend.get("proposal")
            if candidate is not None:
                kind, proposal = "Bayesian_R1_step", candidate
            elif probe is not None:
                kind, proposal = "Bayesian_initialization_R1_probe", probe
            else:
                kind, proposal = None, None
            if proposal is not None:
                envelope = frozen._request(template, task, target, registry, proposal["coordinates"], [0],
                    kind=kind, diagnostics=dict(backend_status=backend["status"],
                        constrained_noisy_expected_improvement=proposal.get("constrained_noisy_expected_improvement"),
                        posterior_mean_J=proposal.get("posterior_mean_J"),
                        expected_gain_is_unknown_for_initialization=kind == "Bayesian_initialization_R1_probe",
                        actual_measurement_and_five_guard_review_required=True))
                decision["status"] = "registered_"+kind+"_requires_actual_native_measurement"
            else:
                decision["status"] = backend["status"]
    source_pins = [pin(__file__), pin(bayes.__file__), pin(frozen.__file__), pin(local.__file__)]
    backend_pin = write_new(output/"Bayesian_diagnostics.json", backend) if backend is not None else None
    noise_pin = write_new(output/"R3_noise_provenance.json", dict(noise=noise, traces=noise_traces))
    promotion_pin = write_new(output/"five_guard_promotion_review.json", dict(guards=list(bayes.GUARDS), traces=promotion,
        actual_R1_accuracy_trace=[dict(coordinates=row["coordinates"], accuracy_mae=row["accuracy_mae"],
            matched_reference_accuracy_mae=row["reference_accuracy_mae"], delta=row["guard_deltas"]["accuracy_mae"]) for row in observations],
        scientific_promotion_allowed=False, paired_uncertainty_review_required=True, accepted=False))
    registration = dict(schema=REGISTRATION_SCHEMA, task=task, scope=local.SCOPE, prepared_run=prepared_pin,
        parent_history=auth["pin"], source_advance=advance_pin, source_pins=source_pins,
        native_request_sha256=digest(envelope["native_request"]) if envelope is not None else None,
        backend_diagnostics=backend_pin, R3_noise_provenance=noise_pin, five_guard_review=promotion_pin,
        exact_cost_ledgers=auth["costs"], remote_submissions=0, accepted=False)
    registration_pin = write_new(output/"proposal_registration.json", registration)
    if envelope is not None:
        envelope["proposal_registration"] = registration_pin
        next_pin = write_new(output/"next_request.json", envelope)
    else:
        next_pin = None
    history = deepcopy(auth["history"])
    history.update(next_request=next_pin, proposal_policy=dict(schema=POLICY, registration=registration_pin,
        source_pins=source_pins, policy="Actual R3 priority; authenticated d+1 bias probe or d+2 full-rank constrained GP; five actual promotion guards.",
        scientific_objective_unchanged=True, predictions_are_not_results=True))
    history_pin = write_new(output/"history.json", history)
    result = dict(schema=SCHEMA, task=task, scope=local.SCOPE, prepared_run=prepared_pin, source_advance=advance_pin,
        parent_history=auth["pin"], actual_history=history_pin, next_request=next_pin,
        registration=registration_pin, decision=decision, backend_diagnostics=backend_pin,
        R3_noise_provenance=noise_pin, five_guard_promotion_review=promotion_pin,
        exact_cost_ledgers=auth["costs"], authenticated_native_banks=[event["native_bank"] for event in history["rounds"]],
        pending_requests=pending_pins, remote_submissions=0, accepted=False, final_identity_locked=False)
    return write_new(output/"route.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--advance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pending-request", type=Path, nargs="*", default=())
    parser.add_argument("--pending-history", type=Path, nargs="*", default=())
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gp-max-seconds", type=float, default=5.)
    args = parser.parse_args()
    print(json.dumps(route(args.prepared, args.advance, args.output, pending_requests=args.pending_request,
        pending_histories=args.pending_history, seed=args.seed, gp_max_seconds=args.gp_max_seconds)))


if __name__ == "__main__":
    main()
