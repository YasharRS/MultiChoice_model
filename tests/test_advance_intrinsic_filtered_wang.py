"""Fabricated endpoint contracts; no neural simulation, files or real-data fits."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from behavioral.research import targeted_wang_search as local
from decision.synaptic_precision import SynapticCircuit
from tools import advance_intrinsic_filtered_wang as fit
from tools.filtered_wang_native import digest, gain_spec
from test_run_filtered_native_wang import make_target


READ_LOCK = fit._read_lock
VERIFY_SOURCE = fit._source


def endpoints(target, repeats=3, *, correct=False, shared=False):
    return [dict(index=index, repeat=rep, label=label, source_id=source, noise_level=noise,
                 choice=(label if correct or label != 0 else 2), tie=False, timeout=False, L_s=.7,
                 native_seed=2026110201 if shared else 100+rep,
                 slot=(index+rep) % 20 if shared else index % 20,
                 geometry_sha256="a"*64, native_protocol_sha256="b"*64, total_neurons=3000)
            for rep in range(repeats) for index in target["image_ids"]
            for source, noise, label in [target["image_metadata"][str(index)]]]


class Memory:
    """Hash-checked, immutable JSON storage keeps tests off the tight disk."""
    def __init__(self):
        self.values = {}

    def put(self, name, value):
        path = str(name)
        data = json.dumps(value, sort_keys=True, allow_nan=False)
        receipt = dict(path=path, sha256=digest(value), bytes=len(data))
        self.values[path] = (deepcopy(value), receipt)
        return receipt

    def read(self, receipt):
        value, actual = self.values[receipt["path"]]
        if receipt["sha256"] != actual["sha256"]:
            raise ValueError("Changed pinned test artifact")
        return deepcopy(value)

    def load(self, value):
        receipt = value if isinstance(value, dict) else self.values[str(value)][1]
        return receipt, self.read(receipt)

    def write(self, name, value):
        path = str(name)
        if path in self.values and self.values[path][0] != value:
            raise ValueError("Immutable test output differs")
        return self.put(path, value)


@pytest.fixture
def memory_stage(monkeypatch):
    memory = Memory()
    monkeypatch.setattr(fit, "checked", memory.read)
    monkeypatch.setattr(fit, "write_new", memory.write)
    monkeypatch.setattr(fit, "_load", memory.load)
    monkeypatch.setattr(fit, "_source", lambda receipt: memory.read(receipt))
    monkeypatch.setattr(fit.bridge_advance, "_cost", lambda bank, inventory: memory.read(bank["cost_ledger"]))
    target = make_target("3class")
    circuit = SynapticCircuit().to_dict()
    spec = gain_spec([0., .05], 3)
    center = {name: value for name, value in circuit.items() if name not in fit.DERIVED}
    center.update(class_log_gain_v1=0., class_log_gain_v2=.05)
    registry = local.parameter_registry("3class", "intrinsic", center=center)
    R3 = endpoints(target)
    R0 = [row for row in R3 if row["repeat"] == 0]
    R0_score = fit.score_native(target, R0, .3, reference_rows=R0)
    baseline = memory.put("original_baseline", dict(test_fixture=True))
    selected = memory.put("selected_R3_bank", dict(deployment=memory.put("selected_deployment", dict(request=dict(
        task="3class", phase="all", registration=memory.put("registration", {}),
        paired_plan_sha256="c"*64, filtered_target_sha256=target["target_sha256"], filtered_target_file_sha256="d"*64,
        base_bridge_sha256="e"*64, base_evidence_sha256="f"*64, baseline_bank_sha256=baseline["sha256"],
        scope="full_current_corpus_filtered_DT3_C1_local_score")))))
    lock = dict(schema=fit.LOCK_SCHEMA, mode=fit.R3_LOCK, selected_reference_repeat_ids=[0, 1, 2],
        task="3class", scope=local.SCOPE, prepared_run=memory.put("prepared", {}),
        target=memory.put("target", target), target_sha256=target["target_sha256"],
        reference_lock=memory.put("clock", {}), DT_offset_s=.3, DT_slope=1.,
        original_baseline_bank=baseline, selected_reference_bank=selected,
        selected_native_record_id="real_bridge_record", selected_physical_trial_identity="selected-physical-id",
        selected_native_validation=memory.put("selected_R3_validation", {"test_fixture": True}),
        selected_R3_endpoints=memory.put("selected_R3_endpoints", R3),
        selected_R0_endpoints=memory.put("selected_R0_endpoints", R0),
        selected_R0_score=memory.put("selected_R0_score", R0_score),
        selected_class_gain_spec=spec, selected_head_sha256=fit._head("e"*64, spec),
        base_bridge_sha256="e"*64, base_evidence_sha256="f"*64, current_intrinsic_parameters=circuit,
        parameter_registry=memory.put("registry", registry),
        geometry=dict(total_neurons=3000, geometry_sha256="a"*64),
        native_protocol=dict(protocol_sha256="b"*64), paired_plan=memory.put("plan", {}),
        bridge_cost_ledgers=[], qualified_for_intrinsic_search=True, final_fit_accepted=False,
        raw_human_upload_allowed=False)
    # The native request must use the same pinned target file representation.
    parent = memory.read(selected)
    deployment = memory.read(parent["deployment"])
    deployment["request"]["filtered_target_file_sha256"] = lock["target"]["sha256"]
    deployment["request"]["paired_plan_sha256"] = lock["paired_plan"]["sha256"]
    parent["deployment"] = memory.put("selected_deployment", deployment)
    lock["selected_reference_bank"] = memory.put("selected_R3_bank", parent)
    lock_pin = memory.put("bridge_lock", lock)
    monkeypatch.setattr(fit, "_read_lock", lambda value: (lock_pin, deepcopy(lock), deepcopy(target), deepcopy(registry)))
    return memory, lock_pin, lock, target, registry


def bank(memory, name, lock_pin, lock, target, registry, request_pin, *, correct=False, latency_shift=0.):
    envelope = memory.read(request_pin)
    request = envelope["native_request"]
    inventory = memory.put(name+"_inventory", dict(backup_complete=True, status="backed_up", session_status="COMPLETE",
                                                  ref="fixture/"+name, version_number=1))
    deployment = memory.put(name+"_deployment", dict(request=request, request_content_sha256=digest(request),
        package_sha256="1"*64, job=dict(kernel_slug="fixture/"+name), submission=dict(version_number=1)))
    identity = dict(schema="filtered_wang_native_identity_v1", executor_schema="filtered_wang_intrinsic_execution_binding_v1",
        reference_mode=lock["mode"], selected_reference_repeat_ids=lock["selected_reference_repeat_ids"],
        task="3class", phase="all", full_images=540, bridge_lock_sha256=lock_pin["sha256"],
        selected_head_sha256=lock["selected_head_sha256"],
        selected_reference_bank_sha256=lock["selected_reference_bank"]["sha256"],
        selected_class_gain_spec=lock["selected_class_gain_spec"],
        reference_selected_physical_trial_identity=lock["selected_physical_trial_identity"],
        geometry_sha256="a"*64, protocol_sha256="b"*64, request_sha256=digest(request), package_sha256="1"*64)
    records = []
    for number, trial in enumerate(request["trials"]):
        count = len(trial["repeat_ids"])
        rows = endpoints(target, count, correct=correct if number else False)
        if number:
            for row in rows:
                row["L_s"] += latency_shift
        physical = digest(dict(circuit=trial["parameters"], head=lock["selected_head_sha256"], repeats=trial["repeat_ids"]))
        validation = memory.put(name+f"_validation{number}", dict(schema="filtered_wang_intrinsic_trial_native_validation_v1",
            reference_mode=lock["mode"], baseline_selected_replay_repeat_ids=(
                [0] if lock["mode"] == fit.RETAINED_LOCK else trial["repeat_ids"]),
            trial=trial["id"], physical_trial_identity=physical, source_identity=identity,
            selected_head_sha256=lock["selected_head_sha256"], bridge_lock_sha256=lock_pin["sha256"],
            class_gain_spec=lock["selected_class_gain_spec"], intrinsic_parameters=trial["parameters"], inventory=inventory,
            actual_native_execution=True, synthetic=False, fantasy=False, **dict.fromkeys(fit.VALIDATION_FLAGS, True)))
        records.append(dict(task="3class", id=trial["id"], intrinsic_parameters=trial["parameters"],
            class_gain_spec=lock["selected_class_gain_spec"], selected_head_sha256=lock["selected_head_sha256"],
            bridge_lock_sha256=lock_pin["sha256"], filtered_target_sha256=target["target_sha256"],
            geometry_sha256="a"*64, protocol_sha256="b"*64, native_controls_eligible=True,
            repeat_ids=trial["repeat_ids"], native_validation=validation, native_validation_sha256=validation["sha256"],
            physical_trial_identity=physical, endpoints=memory.put(name+f"_endpoints{number}", rows)))
    cost = memory.put(name+"_cost", dict(authoritative_job_wall_seconds=None, native_device_seconds=100.))
    return memory.put(name+"_bank", dict(schema=fit.BANK_SCHEMA, status="independently_verified_native_bank",
        reference_mode=lock["mode"], selected_reference_repeat_ids=lock["selected_reference_repeat_ids"],
        baseline_selected_replay_passed=True, raw_human_outcomes_used=False, bridge_lock=lock_pin,
        selected_head_sha256=lock["selected_head_sha256"], selected_reference_bank=lock["selected_reference_bank"],
        baseline_bank=lock["original_baseline_bank"], source=memory.put(name+"_source", {}),
        inventory=inventory, deployment=deployment, source_identity=identity, records=records, cost_ledger=cost))


@pytest.mark.parametrize("shared", [False, True])
def test_bridge_qualification_is_computed_from_actual_paired_five_guard_scores_and_sampling(shared):
    target = make_target("3class")
    reference = endpoints(target, shared=shared)
    candidate = endpoints(target, correct=True, shared=shared)
    review = fit.paired_review(target, candidate, reference, .3)
    assert review["bridge_stage_qualified"] and review["all_five_guards_qualified"]
    assert review["aggregate_J_delta"] < 0 and review["paired_J"]["mean"] < 0
    assert set(review["paired_guards"]) == set(fit.GUARDS)
    assert review["paired_J"]["SD"] == 0 and review["paired_J"]["SEM"] == 0
    assert review["sampling_design"]["unique_seedslot_perimage_min"] == 3
    assert review["sampling_design"]["unique_physical_seed_count"] == (1 if shared else 3)
    assert not review["final_fit_accepted"] and review["final_R10_still_required"]


def test_unresolved_repeat_variability_requests_more_actual_confirmation_not_a_boolean_approval():
    target = make_target("3class")
    reference = endpoints(target)
    candidate = endpoints(target)
    for row in candidate:
        if row["repeat"] == 0:
            row["choice"] = row["label"]
    review = fit.paired_review(target, candidate, reference, .3)
    assert review["aggregate_and_paired_J_improve"] and review["all_five_guards_qualified"]
    assert not review["descriptive_mean_plus_one_SEM_screen_resolved"]
    assert not review["bridge_stage_qualified"]


def test_primary_coordinates_change_real_physical_parameters_and_derive_wminus_on_the_fixed_head(memory_stage):
    _, _, lock, _, registry = memory_stage
    point = [1., -1., 1., .5]
    circuit = fit._physical(registry, point)
    assert circuit["excitatory_tau_ms"] == 21. and circuit["inhibitory_tau_ms"] == 9.5
    assert circuit["w_plus"] == pytest.approx(1.65) and circuit["inhibition_scale"] == pytest.approx(1.025)
    assert circuit["w_minus"] != lock["current_intrinsic_parameters"]["w_minus"]
    np.testing.assert_allclose(fit._coordinates(circuit, registry), point)
    assert registry["fixed_parameters"]["class_log_gain_v2"] == .05
    with pytest.raises(ValueError):
        fit._circuit(dict(circuit, w_minus=.5))
    with pytest.raises(ValueError):
        fit._coordinates(SynapticCircuit(tau_nmda_ms=110.).to_dict(), registry)


def test_selected_head_lock_cannot_relabel_old_tau24_or_neutral_head_as_the_measured_center(memory_stage):
    _, _, lock, _, _ = memory_stage
    actual = dict(class_gain_spec=lock["selected_class_gain_spec"],
                  intrinsic_parameters=lock["current_intrinsic_parameters"],
                  physical_trial_identity=lock["selected_physical_trial_identity"])
    fit._locked_physics(lock, actual)
    altered = dict(lock, current_intrinsic_parameters=SynapticCircuit(excitatory_tau_ms=24.).to_dict())
    with pytest.raises(ValueError, match="actual selected-head physical R3 circuit"):
        fit._locked_physics(altered, actual)
    neutral = dict(actual, class_gain_spec=gain_spec([0., 0.], 3))
    with pytest.raises(ValueError, match="neutral-head archive"):
        fit._locked_physics(lock, neutral)


def test_computable_lock_constructor_and_read_only_verifier_bind_the_exact_actual_r3_record(memory_stage, monkeypatch):
    memory, _, template, target, registry = memory_stage
    selected_rows, reference_rows = endpoints(target, correct=True), endpoints(target)
    selected_pin = memory.put("lock_selected_R3_rows", selected_rows)
    reference_pin = memory.put("lock_reference_R3_rows", reference_rows)
    native = dict(id="selected", class_gain_spec=template["selected_class_gain_spec"],
                  intrinsic_parameters=template["current_intrinsic_parameters"], physical_trial_identity="actual-selected")
    native_bank = memory.put("lock_selected_R3_bank", dict(records=[native]))
    record = dict(id="selected", class_gain_spec=template["selected_class_gain_spec"], native_bank=native_bank,
                  endpoints=selected_pin, native_validation=memory.put("lock_validation", {}))
    selected = dict(record=record, rebuilt=dict(rows=selected_rows))
    reference = dict(rows=reference_rows, endpoints=reference_pin)
    target_pin = memory.put("lock_target", target)
    clock = dict(DT_offset_s=.3, geometry=template["geometry"], native_protocol=template["native_protocol"],
                 native_bank=template["original_baseline_bank"])
    baseline = dict(paired_plan=template["paired_plan"], registration=memory.put("lock_registration", {}))
    state = (dict(target=target_pin, reference_lock=memory.put("lock_clock", clock)), target, clock,
             registry, baseline, [], dict(mapping_sha256=template["base_bridge_sha256"], evidence_sha256=template["base_evidence_sha256"]))
    prepared_pin = memory.put("lock_prepared", {})
    route_pin = memory.put("lock_route", {})
    route_doc = dict(source_advance=memory.put("lock_advance", {}), five_guard_promotion_review=memory.put("lock_review", {}))
    evidence = (prepared_pin, route_pin, route_doc, {}, state, dict(costs=[]), selected, reference)
    monkeypatch.setattr(fit, "_bridge_evidence", lambda prepared, routed: evidence)
    monkeypatch.setattr(fit, "_read_lock", READ_LOCK)
    monkeypatch.setattr(fit, "_source", lambda receipt: memory.read(receipt) if receipt["path"] in memory.values else VERIFY_SOURCE(receipt))
    result = memory.read(fit.lock_bridge(prepared_pin, route_pin, "locked"))
    assert result["status"] == "actual_R3_bridge_qualified_for_intrinsic_search"
    lock_pin, lock, read_target, read_registry = fit._read_lock(result["bridge_lock"])
    assert lock["selected_native_record_id"] == "selected" and lock["selected_physical_trial_identity"] == "actual-selected"
    assert read_target == target and read_registry["phase"] == "intrinsic"
    assert lock["DT_offset_s"] == .3 and lock["DT_slope"] == 1.
    assert memory.read(lock["selected_R0_score"])["objective"]["J"] == pytest.approx(0., abs=1e-12)
    forged = dict(lock, current_intrinsic_parameters=SynapticCircuit(excitatory_tau_ms=24.).to_dict())
    forged_pin = memory.put("forged_actual_lock", forged)
    with pytest.raises(ValueError, match="actual selected-head physical R3 circuit"):
        fit._read_lock(forged_pin)


def test_initial_request_uses_real_selected_r0_center_and_four_primary_axes_without_a_gpu(memory_stage):
    memory, lock_pin, lock, _, registry = memory_stage
    result = memory.read(fit.propose(lock_pin, "memory_initial"))
    history, envelope = memory.read(result["actual_history"]), memory.read(result["next_request"])
    assert len(history["records"]) == 1 and history["rounds"] == []
    reference = history["records"][0]
    assert reference["R0_reused_from_actual_selected_R3"] and memory.read(reference["score"])["objective"]["J"] > 1.
    assert envelope["kind"] == "initial_primary_axes_R1" and len(envelope["points"]) == 4
    assert envelope["native_request"]["scope"] == local.SCOPE
    assert [row["name"] for row in registry["parameters"]] == list(local.PRIMARY)
    assert history["next_request"] == result["next_request"]
    trials = envelope["native_request"]["trials"]
    assert len(trials) == 5 and all(trial["class_gain_spec"] == lock["selected_class_gain_spec"] for trial in trials)
    assert all(trial["repeat_ids"] == [0] and trial["thresholds_hz"] == [25.] for trial in trials)
    assert envelope["native_request"]["selected_head_sha256"] == fit._head(lock["base_bridge_sha256"], lock["selected_class_gain_spec"])
    assert envelope["native_request"]["selected_head_sha256"] != fit._head(lock["base_bridge_sha256"], gain_spec([0., 0.], 3))
    assert not result["accepted"] and result["remote_submissions"] == 0


def test_actual_intrinsic_ingest_then_one_membrane_diagnostic_then_true_gp_after_six_points(memory_stage):
    memory, lock_pin, lock, target, registry = memory_stage
    initial = memory.read(fit.propose(lock_pin, "initial"))
    first_bank = bank(memory, "axes", lock_pin, lock, target, registry, initial["next_request"])
    first = memory.read(fit.ingest(lock_pin, first_bank, initial["actual_history"], initial["next_request"], "first"))
    assert first["decision"]["status"] == "one_actual_membrane_time_diagnostic_before_intrinsic_GP"
    diagnostic = memory.read(first["next_request"])
    assert diagnostic["kind"] == "intrinsic_membrane_diagnostic_R1"
    assert diagnostic["points"][0]["parameters"]["excitatory_tau_ms"] == 19.
    assert diagnostic["diagnostics"]["predicted_J"] is None
    assert memory.read(first["actual_history"])["plateau_rounds"] == 0
    second_bank = bank(memory, "diagnostic", lock_pin, lock, target, registry, first["next_request"])
    second = memory.read(fit.ingest(lock_pin, second_bank, first["actual_history"], first["next_request"], "second"))
    assert second["decision"]["status"] == "intrinsic_Bayesian_R1_requires_actual_native_measurement"
    GP = memory.read(second["decision"]["Bayesian_diagnostics"])
    assert GP["actual_training_observations"] == 6 and GP["identity"]["bridge_sha256"] == lock["selected_head_sha256"]
    assert GP["actual_reference_J"] > 1. and GP["noise"]["R3_rows_added_as_training_observations"] == 0
    assert "initialization_probe" not in GP
    native = memory.read(second["next_request"])["native_request"]
    assert all(trial["class_gain_spec"] == lock["selected_class_gain_spec"] for trial in native["trials"])


@pytest.mark.parametrize("change", ["neutral_head", "wrong_classspec", "wrong_parameter", "wrong_clock", "fantasy", "wrong_seed"])
def test_intrinsic_bank_rejects_foreign_head_archive_and_nonphysical_or_unpaired_endpoints(memory_stage, change):
    memory, lock_pin, lock, target, registry = memory_stage
    initial = memory.read(fit.propose(lock_pin, "initial"))
    receipt = bank(memory, "bad", lock_pin, lock, target, registry, initial["next_request"])
    document = memory.read(receipt)
    if change == "neutral_head":
        document["selected_head_sha256"] = fit._head(lock["base_bridge_sha256"], gain_spec([0., 0.], 3))
    elif change == "wrong_classspec":
        document["records"][1]["class_gain_spec"] = gain_spec([0., 0.], 3)
    elif change == "wrong_parameter":
        document["records"][1]["intrinsic_parameters"]["tau_nmda_ms"] += 10.
    elif change == "wrong_clock":
        document["source_identity"]["protocol_sha256"] = "0"*64
    elif change == "fantasy":
        record = document["records"][1]
        validation = memory.read(record["native_validation"])
        validation["fantasy"] = True
        record["native_validation"] = memory.put("bad_validation_changed", validation)
        record["native_validation_sha256"] = record["native_validation"]["sha256"]
    else:
        record = document["records"][1]
        rows = memory.read(record["endpoints"])
        rows[0]["native_seed"] += 1
        record["endpoints"] = memory.put("bad_endpoint_changed", rows)
    changed = memory.put("bad_bank_changed", document)
    with pytest.raises(ValueError):
        fit.ingest(lock_pin, changed, initial["actual_history"], initial["next_request"], "reject")


def test_membrane_diagnostic_is_not_a_bridge_class_gain_probe(memory_stage):
    _, _, lock, _, registry = memory_stage
    records = [dict(coordinates=[0.]*4, repeat_ids=[0])]
    records.extend(dict(coordinates=point.tolist(), repeat_ids=[0]) for point in np.eye(4))
    diagnostic = fit._diagnostic_axis(registry, records, [], dict(residuals=dict(normalized_DT=[1.]*15)))
    np.testing.assert_array_equal(diagnostic["coordinates"], [-1., 0., 0., 0.])
    assert diagnostic["parameters"]["excitatory_tau_ms"] == 19.
    assert registry["fixed_parameters"]["class_log_gain_v2"] == lock["selected_class_gain_spec"]["coordinates"][1]
    assert diagnostic["expected_improvement"] is None


def test_promising_actual_intrinsic_point_requests_r3_then_hh_plus_five_guards_only_allows_r10_review(memory_stage):
    memory, lock_pin, lock, target, registry = memory_stage
    initial = memory.read(fit.propose(lock_pin, "initial"))
    first_bank = bank(memory, "axes_good", lock_pin, lock, target, registry, initial["next_request"], correct=True)
    first = memory.read(fit.ingest(lock_pin, first_bank, initial["actual_history"], initial["next_request"], "first"))
    assert first["decision"]["status"] == "actual_intrinsic_R1_promising_requires_paired_R3"
    request = memory.read(first["next_request"])
    assert all(trial["repeat_ids"] == [0, 1, 2] for trial in request["native_request"]["trials"])
    confirm_bank = bank(memory, "R3_good", lock_pin, lock, target, registry, first["next_request"], correct=True)
    second = memory.read(fit.ingest(lock_pin, confirm_bank, first["actual_history"], first["next_request"], "second"))
    assert second["decision"]["status"] == "actual_intrinsic_R3_within_HH_requires_independent_final_R10_confirmation"
    review = memory.read(second["decision"]["qualification"])
    assert review["both_HH_components_within_bounds"] and review["all_five_guards_qualified"]
    assert not second["accepted"] and second["next_request"] is None


def retained_context(memory, template, target):
    reference_rows = endpoints(target, repeats=1)
    reference_score = fit.score_native(target, reference_rows, .3, reference_rows=reference_rows)
    collections, events, actual = {}, [], {}
    for number, coordinates in enumerate(([1., 0.], [0., 1.])):
        ref_endpoint = memory.put(f"retained_R0_{number}", reference_rows)
        validation = memory.put(f"retained_validation_{number}", {})
        reference = dict(id="reference-zero", key="zero", coordinates=[0., 0.], class_gain_spec=gain_spec([0., 0.], 3),
                         repeat_ids=[0], rows=reference_rows, endpoints=ref_endpoint, native_validation=validation)
        candidate = dict(id=f"probe{number}", key=f"probe{number}", coordinates=coordinates, repeat_ids=[0],
                         class_gain_spec=gain_spec(np.asarray(coordinates)*.05, 3), rows=reference_rows)
        parent = memory.read(template["selected_reference_bank"])
        native = dict(id="reference-zero", class_gain_spec=reference["class_gain_spec"],
                      intrinsic_parameters=template["current_intrinsic_parameters"], physical_trial_identity=f"actual-reference-{number}")
        receipt = memory.put(f"retained_bank_{number}", dict(records=[native], deployment=parent["deployment"]))
        source = dict(bank=memory.read(receipt), request=dict(trials=[dict(repeat_ids=[0]), dict(repeat_ids=[0])]),
                      reviewed=[reference, candidate])
        collections[receipt["sha256"]] = source
        event = dict(native_bank=receipt, cost_ledger=memory.put(f"retained_cost_{number}", {}))
        events.append(event)
        actual[candidate["key"]] = dict(record=dict(candidate, native_bank=receipt), score=reference_score,
                                         rebuilt=candidate)
    return dict(history=dict(rounds=events), collections=collections, actual=actual)


def test_reference_retention_requires_two_actual_closed_rounds_and_cannot_hide_an_observed_eligible_gain(memory_stage):
    memory, _, template, target, _ = memory_stage
    auth = retained_context(memory, template, target)
    review, reference, _ = fit._retained_review(auth, target, .3)
    assert review["qualified_for_intrinsic_search"] and review["closed_class_R1_round_count"] == 2
    assert not review["class_head_gain_claimed"] and not review["bridge_R3_gain_claimed"]
    assert not review["paired_uncertainty_review_passed"] and review["selected_reference_repeat_ids"] == [0]
    assert reference["class_gain_spec"] == gain_spec([0., 0.], 3)
    one = deepcopy(auth)
    one["history"]["rounds"] = one["history"]["rounds"][:1]
    with pytest.raises(ValueError, match="at least two complete actual"):
        fit._retained_review(one, target, .3)
    good_rows = endpoints(target, repeats=1, correct=True)
    auth["actual"]["probe0"]["score"] = fit.score_native(target, good_rows, .3, reference_rows=reference["rows"])
    blocked, _, _ = fit._retained_review(auth, target, .3)
    assert not blocked["qualified_for_intrinsic_search"]
    assert any(row["eligible_observed_class_gain"] for row in blocked["actual_class_gain_five_guard_traces"])


def test_retained_r1_lock_and_initial_plan_do_not_invent_r3_noise_or_head_improvement(memory_stage, monkeypatch):
    memory, _, template, target, registry = memory_stage
    auth = retained_context(memory, template, target)
    target_pin = memory.put("retained_target", target)
    clock = dict(DT_offset_s=.3, geometry=template["geometry"], native_protocol=template["native_protocol"],
                 native_bank=template["original_baseline_bank"])
    baseline = dict(paired_plan=template["paired_plan"], registration=memory.put("retained_registration", {}))
    state = (dict(target=target_pin, reference_lock=memory.put("retained_clock", clock)), target, clock, registry, baseline,
             [], dict(mapping_sha256=template["base_bridge_sha256"], evidence_sha256=template["base_evidence_sha256"]))
    prepared_pin = memory.put("retained_prepared", {})
    route_pin = memory.put("retained_route", {})
    route_doc = dict(source_advance=memory.put("retained_advance", {}), five_guard_promotion_review=memory.put("retained_review", {}))
    auth["costs"] = [event["cost_ledger"] for event in auth["history"]["rounds"]]
    context = (prepared_pin, route_pin, route_doc, {}, state, auth)
    monkeypatch.setattr(fit, "_bridge_context", lambda prepared, routed: context)
    monkeypatch.setattr(fit, "_read_lock", READ_LOCK)
    monkeypatch.setattr(fit, "_source", lambda receipt: memory.read(receipt) if receipt["path"] in memory.values else VERIFY_SOURCE(receipt))
    route_doc["pending_requests"] = [dict(path="pending", sha256="pending")]
    with pytest.raises(ValueError, match="measurements remain pending"):
        fit.lock_bridge(prepared_pin, route_pin, "pending_not_closed", mode=fit.RETAINED_LOCK)
    route_doc.pop("pending_requests")
    result = memory.read(fit.lock_bridge(prepared_pin, route_pin, "retained_locked", mode=fit.RETAINED_LOCK))
    lock_pin, lock, _, _ = fit._read_lock(result["bridge_lock"])
    assert lock["mode"] == fit.RETAINED_LOCK and lock["selected_reference_repeat_ids"] == [0]
    assert lock["selected_R3_endpoints"] is None and lock["selected_class_gain_spec"] == gain_spec([0., 0.], 3)
    planned = memory.read(fit.propose(lock_pin, "retained_initial"))
    history = memory.read(planned["actual_history"])
    assert history["records"][0]["source_kind"] == "actual_retained_reference_R1"
    assert not history["records"][0]["R0_reused_from_actual_selected_R3"]
    noise = memory.read(planned["decision"]["noise_sampling_provenance"])
    assert noise["noise"] == [] and noise["provenance"] == []
    assert len(memory.read(planned["next_request"])["points"]) == 4
    assert not planned["accepted"]


def test_pending_native_context_checks_target_file_and_evidence_not_just_head(memory_stage):
    memory, lock_pin, lock, _, registry = memory_stage
    envelope = fit._request(lock_pin, lock, registry, [[1., 0., 0., 0.]], [0], kind="test", diagnostics={})
    require_fields = ["filtered_target_file_sha256", "base_evidence_sha256", "scope"]
    records = fit._seed_history(lock_pin, lock, registry)["records"]
    for field in require_fields:
        wrong = deepcopy(envelope)
        wrong["native_request"][field] = "wrong"
        receipt = memory.put("pending_wrong_"+field, wrong)
        with pytest.raises(ValueError, match="full pinned target/file/evidence"):
            fit._pending([receipt], lock_pin, lock, registry, records)


@pytest.mark.parametrize("section,field,wrong", [
    ("bank", "reference_mode", fit.RETAINED_LOCK),
    ("bank", "selected_reference_repeat_ids", [0]),
    ("identity", "reference_mode", fit.RETAINED_LOCK),
    ("identity", "selected_reference_repeat_ids", [0]),
    ("validation", "reference_mode", fit.RETAINED_LOCK),
    ("validation", "baseline_selected_replay_repeat_ids", [0, 1, 2]),
])
@pytest.mark.parametrize("missing", [False, True])
def test_ingest_fails_closed_on_wrong_or_missing_reference_mode_and_ancestral_replay_tiers(memory_stage, section, field, wrong, missing):
    memory, lock_pin, lock, target, registry = memory_stage
    initial = memory.read(fit.propose(lock_pin, "initial"))
    receipt = bank(memory, "mode_proof", lock_pin, lock, target, registry, initial["next_request"])
    document = memory.read(receipt)
    if section == "bank":
        changed = document
    elif section == "identity":
        changed = document["source_identity"]
    else:
        changed = memory.read(document["records"][1]["native_validation"])
    if missing:
        changed.pop(field)
    else:
        changed[field] = wrong
    if section == "validation":
        record = document["records"][1]
        record["native_validation"] = memory.put("mode_proof_changed_validation", changed)
        record["native_validation_sha256"] = record["native_validation"]["sha256"]
    malformed = memory.put("mode_proof_malformed", document)
    with pytest.raises(ValueError):
        fit._verify_bank(malformed, lock_pin, lock, target, registry)


def test_r3_reference_source_and_current_r1_replay_have_different_honest_tiers(memory_stage):
    memory, lock_pin, lock, target, registry = memory_stage
    initial = memory.read(fit.propose(lock_pin, "initial"))
    receipt = bank(memory, "honest_R3_source_R1_run", lock_pin, lock, target, registry, initial["next_request"])
    document = memory.read(receipt)
    validation = memory.read(document["records"][0]["native_validation"])
    assert document["selected_reference_repeat_ids"] == document["source_identity"]["selected_reference_repeat_ids"] == [0, 1, 2]
    assert validation["baseline_selected_replay_repeat_ids"] == [0]
    verified = fit._verify_bank(receipt, lock_pin, lock, target, registry)
    assert verified["records"][0]["repeat_ids"] == [0]
