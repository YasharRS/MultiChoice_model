"""Fabricated RAM endpoints only; no native jobs, disk fixtures or real-data fit."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from tools import exploratory_intrinsic_wang as fit
from tools.filtered_wang_native import gain_spec
from decision.synaptic_precision import SynapticCircuit
from test_advance_intrinsic_filtered_wang import Memory, endpoints
from test_run_filtered_native_wang import make_target

READ_LOCK = fit._read_lock


@pytest.fixture
def stage(monkeypatch):
    memory = Memory()
    monkeypatch.setattr(fit, "checked", memory.read)
    monkeypatch.setattr(fit, "write_new", memory.write)
    monkeypatch.setattr(fit, "_load", memory.load)
    monkeypatch.setattr(fit, "_source", lambda receipt: memory.read(receipt), raising=False)
    monkeypatch.setattr(fit.core.bridge_advance, "_cost", lambda bank, inventory: memory.read(bank["cost_ledger"]))
    target, circuit, spec = make_target("3class"), SynapticCircuit().to_dict(), gain_spec([0., .05], 3)
    registry = fit._registry_for(circuit, spec, "3class")
    rows = endpoints(target)
    original = deepcopy(rows)
    baseline, registration, plan = memory.put("baseline", {}), memory.put("registration", {}), memory.put("plan", {})
    native = dict(task="3class", phase="all", registration=registration, paired_plan_sha256=plan["sha256"],
        filtered_target_sha256=target["target_sha256"], filtered_target_file_sha256="pending", base_bridge_sha256="e"*64,
        base_evidence_sha256="f"*64, baseline_bank_sha256=baseline["sha256"], scope=fit.local.SCOPE)
    target_pin = memory.put("target", target)
    native["filtered_target_file_sha256"] = target_pin["sha256"]
    working_bank = memory.put("working_bank", dict(deployment=memory.put("working_deployment", dict(request=native))))
    ref = dict(schema=fit.LOCK_SCHEMA, mode=fit.MODE, head_noninferiority_qualified=False, admitted_for_exploration_only=True,
        task="3class", scope=fit.local.SCOPE, prepared_run=memory.put("prepared", {}), target=target_pin,
        target_sha256=target["target_sha256"], reference_lock=memory.put("clock", {}), DT_offset_s=.3, DT_slope=1.,
        original_baseline_bank=baseline, working_reference_bank=working_bank, working_native_record_id="fixture_R3",
        working_physical_trial_identity="fixture-physical", working_native_validation=memory.put("working_validation", {}),
        working_reference_repeat_ids=[0,1,2], working_R3_endpoints=memory.put("working_R3", rows),
        original_R3_endpoints=memory.put("original_R3", original), working_R0_endpoints=memory.put("working_R0", rows[:0]),
        working_class_gain_spec=spec, working_head_sha256=fit._head("e"*64, spec), base_bridge_sha256="e"*64,
        base_evidence_sha256="f"*64, current_intrinsic_parameters=circuit, parameter_registry=memory.put("registry", registry),
        geometry=dict(total_neurons=3000, geometry_sha256="a"*64), native_protocol=dict(protocol_sha256="b"*64),
        paired_plan=plan, registration=registration, exploratory_registration=memory.put("exploratory_registration", {}),
        old_failed_qualification=memory.put("old_failed", dict(bridge_stage_qualified=False)),
        old_no_lock_result=memory.put("old_no_lock", dict(bridge_lock=None)), bridge_cost_ledgers=[],
        accepted=False, final_fit_accepted=False, raw_human_upload_allowed=False)
    r0 = [row for row in rows if row["repeat"] == 0]
    ref["working_R0_endpoints"] = memory.put("working_R0", r0)
    ref["working_R0_score"] = memory.put("working_R0_score", fit.score_native(target, r0, .3, reference_rows=r0))
    ref_pin = memory.put("working_reference", ref)
    monkeypatch.setattr(fit, "_read_lock", lambda value: (ref_pin, deepcopy(ref), deepcopy(target), deepcopy(registry)))
    return memory, ref_pin, ref, target, registry


def bank(stage, name, request_pin, *, correct=False, latency_shift=0.):
    memory, ref_pin, ref, target, registry = stage
    request = memory.read(request_pin)["native_request"]
    inventory = memory.put(name+"_inventory", dict(backup_complete=True, status="backed_up", session_status="COMPLETE",
        ref="fixture/"+name, version_number=1))
    deployment = memory.put(name+"_deployment", dict(request=request, request_content_sha256=fit.digest(request), package_sha256="1"*64,
        job=dict(kernel_slug="fixture/"+name), submission=dict(version_number=1)))
    flags = dict(mode=fit.MODE, head_noninferiority_qualified=False, admitted_for_exploration_only=True)
    identity = dict(schema="filtered_wang_native_identity_v1", executor_schema="filtered_wang_exploratory_execution_binding_v1",
        **flags, working_reference_repeat_ids=[0,1,2], task="3class", phase="all", full_images=540,
        working_reference_sha256=ref_pin["sha256"], working_head_sha256=ref["working_head_sha256"],
        working_reference_bank_sha256=ref["working_reference_bank"]["sha256"], working_class_gain_spec=ref["working_class_gain_spec"],
        reference_working_physical_trial_identity=ref["working_physical_trial_identity"], geometry_sha256="a"*64,
        protocol_sha256="b"*64, request_sha256=fit.digest(request), package_sha256="1"*64,
        exploratory_registration_sha256=ref["exploratory_registration"]["sha256"])
    records = []
    for number, trial in enumerate(request["trials"]):
        rows = endpoints(target, len(trial["repeat_ids"]), correct=correct if number else False)
        if number:
            for row in rows:
                row["L_s"] += latency_shift
        physical = fit.digest(dict(parameters=trial["parameters"], repeats=trial["repeat_ids"], head=ref["working_head_sha256"]))
        validation = memory.put(name+f"_validation{number}", dict(schema="filtered_wang_exploratory_intrinsic_trial_native_validation_v1",
            **flags, baseline_working_replay_repeat_ids=trial["repeat_ids"], trial=trial["id"], physical_trial_identity=physical,
            source_identity=identity, working_head_sha256=ref["working_head_sha256"], working_reference_sha256=ref_pin["sha256"],
            exploratory_registration_sha256=ref["exploratory_registration"]["sha256"], class_gain_spec=ref["working_class_gain_spec"],
            intrinsic_parameters=trial["parameters"], inventory=inventory, actual_native_execution=True, synthetic=False, fantasy=False,
            **{flag.replace("baseline_selected_replay", "baseline_working_replay"):True for flag in fit.core.VALIDATION_FLAGS}))
        records.append(dict(task="3class", id=trial["id"], intrinsic_parameters=trial["parameters"],
            class_gain_spec=ref["working_class_gain_spec"], working_head_sha256=ref["working_head_sha256"],
            working_reference_sha256=ref_pin["sha256"], filtered_target_sha256=target["target_sha256"], geometry_sha256="a"*64,
            protocol_sha256="b"*64, native_controls_eligible=True, repeat_ids=trial["repeat_ids"], native_validation=validation,
            native_validation_sha256=validation["sha256"], physical_trial_identity=physical, endpoints=memory.put(name+f"_rows{number}", rows)))
    return memory.put(name+"_bank", dict(schema=fit.BANK_SCHEMA, status="independently_verified_native_bank", **flags,
        working_reference_repeat_ids=[0,1,2], baseline_working_replay_passed=True, raw_human_outcomes_used=False,
        working_reference=ref_pin, working_head_sha256=ref["working_head_sha256"], working_reference_bank=ref["working_reference_bank"],
        exploratory_registration=ref["exploratory_registration"],
        baseline_bank=ref["original_baseline_bank"], source=memory.put(name+"_source", {}), inventory=inventory, deployment=deployment,
        source_identity=identity, records=records, cost_ledger=memory.put(name+"_cost", dict(authoritative_job_wall_seconds=None,native_device_seconds=123.))))


def test_checked_adapter_leaves_qualified_constant_and_sealed_source_unchanged():
    namespace = fit._namespace()
    assert namespace["R3_LOCK"] == "qualified_R3_selected_bridge" and namespace["R3_LOCK"] != fit.MODE
    assert namespace["NATIVE_SCHEMA"] == fit.NATIVE_SCHEMA
    assert "mode == MODE" in fit._adapt_source("_verify_bank")
    assert "qualified_for_intrinsic_search=True" not in fit._adapt_source("_verify_bank")
    fit._checked_core()


def test_propose_all_four_true_axes_explicit_unqualified_mode_and_registered_request(stage):
    memory, rp, ref, target, registry = stage
    result = memory.read(fit.propose(rp, "initial"))
    envelope = memory.read(result["next_request"])
    assert result["schema"] == fit.STATE_SCHEMA and not result["accepted"]
    assert result["head_noninferiority_qualified"] is False and result["admitted_for_exploration_only"]
    assert envelope["schema"] == fit.NEXT_SCHEMA and fit._flags(envelope)
    request = envelope["native_request"]
    assert request["schema"] == fit.NATIVE_SCHEMA and fit._flags(request)
    assert request["exploratory_registration_sha256"] == ref["exploratory_registration"]["sha256"]
    assert [trial["id"] for trial in request["trials"]][0] == "reference-working-head"
    assert len(request["trials"]) == 5 and all(trial["class_gain_spec"] == ref["working_class_gain_spec"] for trial in request["trials"])
    np.testing.assert_allclose([point["coordinates"] for point in envelope["points"]], np.eye(4))
    history = memory.read(result["actual_history"])
    assert len(history["records"]) == 1 and fit._flags(history)
    assert set(history["records"][0]["dual_reference_comparison"]["comparisons"]) == {"original_t11_theta0", "working_head_theta0"}
    assert memory.read(ref["old_failed_qualification"])["bridge_stage_qualified"] is False


def test_ingest_retains_actual_dual_scores_costs_and_nominates_real_R3_only(stage):
    memory, rp, ref, target, registry = stage
    first = memory.read(fit.propose(rp, "initial"))
    actual = bank(stage, "native1", first["next_request"], correct=True)
    result = memory.read(fit.ingest(rp, actual, first["actual_history"], first["next_request"], "ingest"))
    history = memory.read(result["actual_history"])
    assert len(history["records"]) == 5 and len(history["rounds"]) == 1
    assert history["rounds"][0]["cost_ledger"] == memory.read(actual)["cost_ledger"]
    assert all(set(row["dual_reference_comparison"]["comparisons"]) == {"original_t11_theta0", "working_head_theta0"} for row in history["records"])
    next_request = memory.read(result["next_request"])
    assert next_request["native_request"]["trials"][0]["repeat_ids"] == [0,1,2]
    assert not result["accepted"] and not result["head_noninferiority_qualified"]
    fit._history(result["actual_history"], rp, ref, target, registry)


@pytest.mark.parametrize("where,key,value", [("bank","mode","qualified_R3_selected_bridge"),
    ("bank","head_noninferiority_qualified",True), ("identity","working_reference_repeat_ids",[0]),
    ("identity","exploratory_registration_sha256","x"*64), ("validation","head_noninferiority_qualified",True),
    ("validation","baseline_working_replay_repeat_ids",[0,1,2]),
    ("bank","qualified_for_intrinsic_search",True), ("bank","bridge_stage_qualified",True),
    ("bank","accepted",True), ("bank","final_fit_accepted",True),
    ("identity","final_identity_locked",True), ("validation","qualified_for_intrinsic_search",True)])
def test_old_mode_false_qualification_and_mislabeled_ancestry_are_rejected(stage, where, key, value):
    memory, rp, ref, target, registry = stage
    first = memory.read(fit.propose(rp, "initial"))
    bp = bank(stage, "bad", first["next_request"])
    doc = memory.read(bp)
    if where == "bank":
        doc[key] = value
    elif where == "identity":
        doc["source_identity"][key] = value
    else:
        rec = doc["records"][1]
        validation = memory.read(rec["native_validation"])
        validation[key] = value
        rec["native_validation"] = memory.put("changed_validation", validation)
        rec["native_validation_sha256"] = rec["native_validation"]["sha256"]
    bad = memory.put("bad_bank", doc)
    with pytest.raises(ValueError):
        fit._verify_bank(bad, rp, ref, target, registry)


def test_history_reauthenticates_both_reference_reports_and_cannot_fabricate_center(stage):
    memory, rp, ref, target, registry = stage
    first = memory.read(fit.propose(rp, "initial"))
    history = memory.read(first["actual_history"])
    history["records"][0]["dual_reference_comparison"]["comparisons"]["original_t11_theta0"]["J_delta"] = -100.
    bad = memory.put("tampered_history", history)
    with pytest.raises(ValueError, match="Historical original/working"):
        fit._history(bad, rp, ref, target, registry)


def test_history_cannot_reset_failed_round_limit_or_trust_radius(stage):
    memory, rp, ref, target, registry = stage
    initial = memory.read(fit.propose(rp, "initial"))
    history = memory.read(initial["actual_history"])
    history["plateau_rounds"] = 0
    history["trust_radius"] = .5
    with pytest.raises(ValueError, match="cannot be reset"):
        fit._history(memory.put("wrong_radius", history), rp, ref, target, registry)


def test_old_tie_uncertainty_failure_is_explicit_and_cannot_be_relabeled():
    stats = dict(mean=-.01, SEM=0.)
    review = dict(bridge_stage_qualified=False, aggregate_and_paired_J_improve=True, all_five_guards_qualified=True,
        paired_J=dict(mean=-1.,SEM=.1), paired_guards={name:dict(stats) for name in fit.GUARDS})
    review["paired_guards"]["tie_fraction"] = dict(mean=0., SEM=.01)
    fit._tie_only_failed(review)
    for key, value in (("bridge_stage_qualified",True),("all_five_guards_qualified",False)):
        with pytest.raises(ValueError):
            fit._tie_only_failed(dict(review, **{key:value}))
    review["paired_guards"]["timeout_fraction"] = dict(mean=0.,SEM=.01)
    with pytest.raises(ValueError):
        fit._tie_only_failed(review)


def test_freeze_and_read_intake_preserve_failed_no_lock_without_old_qualified_intake(stage, monkeypatch):
    memory, rp, ref, target, registry = stage
    selected_rows = memory.read(ref["working_R3_endpoints"])
    original_rows = memory.read(ref["original_R3_endpoints"])
    source_advance = memory.put("source_advance", {})
    route_pin = memory.put("route", dict(source_advance=source_advance))
    registration = dict(scope="full_selected_DT3_C1_same_cohort_descriptive_fit",
        method_review=memory.put("method_review", {}), actual_independent_review=memory.put("independent_review", {}),
        old_failed_qualification=ref["old_failed_qualification"], old_no_lock_result=ref["old_no_lock_result"])
    reg_pin = memory.put("prospective_registration", registration)
    native = dict(id=ref["working_native_record_id"], class_gain_spec=ref["working_class_gain_spec"],
        intrinsic_parameters=ref["current_intrinsic_parameters"], physical_trial_identity=ref["working_physical_trial_identity"])
    working_bank = memory.read(ref["working_reference_bank"])
    working_bank["records"] = [native]
    bank_pin = memory.put("working_full_bank", working_bank)
    selected = dict(record=dict(id=native["id"], class_gain_spec=native["class_gain_spec"], native_bank=bank_pin,
        native_validation=ref["working_native_validation"], endpoints=ref["working_R3_endpoints"]), rebuilt=dict(rows=selected_rows))
    original = dict(endpoints=ref["original_R3_endpoints"], rows=original_rows)
    clock = dict(DT_offset_s=.3, DT_slope=1., native_bank=ref["original_baseline_bank"],
        geometry=ref["geometry"], native_protocol=ref["native_protocol"])
    state = [dict(target=ref["target"], reference_lock=ref["reference_lock"]), target, clock, None,
             dict(paired_plan=ref["paired_plan"], registration=ref["registration"]), None,
             dict(mapping_sha256=ref["base_bridge_sha256"], evidence_sha256=ref["base_evidence_sha256"])]
    evidence = (reg_pin, registration, ref["prepared_run"], route_pin, memory.read(route_pin), {}, state,
                dict(costs=[]), selected, original, dict(bridge_stage_qualified=False))
    monkeypatch.setattr(fit, "_evidence", lambda *args, **kwargs: evidence)
    monkeypatch.setattr(fit.core, "_read_lock", lambda *args: (_ for _ in ()).throw(AssertionError("Old qualified intake forbidden")))
    old_failed, old_no_lock = memory.read(ref["old_failed_qualification"]), memory.read(ref["old_no_lock_result"])
    result = memory.read(fit.working_reference_freeze(ref["prepared_run"], route_pin, "freeze", registration=reg_pin))
    working_pin = result["working_reference"]
    lock = memory.read(working_pin)
    assert result["bridge_lock"] is None and lock["schema"] == fit.LOCK_SCHEMA
    assert fit._flags(lock) and "qualified_for_intrinsic_search" not in lock
    assert memory.read(ref["old_failed_qualification"]) == old_failed
    assert memory.read(ref["old_no_lock_result"]) == old_no_lock
    actual_pin, actual_lock, actual_target, actual_registry = READ_LOCK(working_pin)
    assert actual_pin == working_pin and actual_registry == registry and actual_target == target
    for key,value in (("head_noninferiority_qualified",True),("DT_offset_s",.9),("mode",fit.core.R3_LOCK)):
        bad = memory.put("bad_freeze_"+key, dict(lock, **{key:value}))
        with pytest.raises(ValueError):
            READ_LOCK(bad)


def test_original_guard_is_additional_and_cannot_be_hidden_by_good_working_comparison():
    target = make_target("3class")
    original = endpoints(target, correct=True)
    working = endpoints(target)
    candidate = deepcopy(working)
    for row in candidate:
        if row["label"] == 0 and row["index"] % 2 == 0:
            row["choice"] = row["label"]
    review = fit.review_promotion(target, candidate, original, working, .3)
    assert review["working_head_theta0"]["aggregate_J_delta"] < 0
    assert review["original_t11_theta0"]["aggregate_guard_deltas"]["accuracy_mae"] > 0
    assert not review["dual_reference_all_promotion_guards_passed"] and not review["eligible_for_final_R10_review"]
    assert not review["accepted"] and not review["head_noninferiority_qualified"]


@pytest.mark.parametrize("repeats", [3,10])
def test_promotion_uses_actual_paired_five_guards_and_keeps_R10_acceptance_external(repeats):
    target = make_target("3class")
    reference = endpoints(target, repeats)
    candidate = endpoints(target, repeats, correct=True)
    review = fit.review_promotion(target, candidate, reference, reference, .3)
    assert review["dual_reference_all_promotion_guards_passed"]
    assert set(review["original_t11_theta0"]["paired_guards"]) == set(fit.GUARDS)
    assert review["working_head_theta0"]["sampling_design"]["unique_seedslot_perimage_min"] == repeats
    assert not review["accepted"] and not review["final_fit_accepted"]


def test_seedslot_mismatch_and_partial_reference_cannot_pass_dual_review():
    target = make_target("3class")
    reference, candidate = endpoints(target), endpoints(target, correct=True)
    reference[0]["slot"] = (reference[0]["slot"]+1)%20
    with pytest.raises(ValueError, match="slot mismatch"):
        fit.review_promotion(target, candidate, reference, endpoints(target), .3)


def test_after_two_actual_failed_adaptive_rounds_planner_stops_without_more_grid(stage):
    memory, rp, ref, target, registry = stage
    state = fit._seed_history(rp, ref, registry)
    state["plateau_rounds"] = 2
    envelope, decision = fit._namespace()["_plan"](rp, ref, target, registry, state, {}, Path("stop"))
    assert envelope is None and decision["status"] == "two_actual_nonimproving_intrinsic_proposals_require_bottleneck_review"
    assert not decision["head_noninferiority_qualified"]


def test_physical_common_parameters_and_bounds_remain_reviewed_PRIMARY4(stage):
    memory, rp, ref, target, registry = stage
    assert [p["name"] for p in registry["parameters"]] == list(fit.local.PRIMARY)
    circuit = fit._physical(registry, [1.,-1.,1.,.5])
    assert circuit["excitatory_tau_ms"] == 21. and circuit["inhibitory_tau_ms"] == 9.5
    assert circuit["w_plus"] == pytest.approx(1.65) and circuit["inhibition_scale"] == pytest.approx(1.025)
    with pytest.raises(ValueError):
        fit._physical(registry, [1000.,0.,0.,0.])
