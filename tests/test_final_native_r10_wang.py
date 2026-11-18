"""Fabricated RAM-only R3/R10 contracts; no real finalist, packet or model run."""
from copy import deepcopy
from pathlib import Path

import pytest

from decision.synaptic_precision import SynapticCircuit
from tools import final_native_r10_wang as final
from tools import final_native_r10_contract as native
from tools.filtered_wang_native import gain_spec,zero_gain_spec
from test_advance_intrinsic_filtered_wang import Memory
from test_run_filtered_native_wang import make_target

READ_LOCK = final._read_final_lock


def endpoints(target,repeats=10,*,correct=False,shared=False):
    return [dict(index=index,repeat=rep,label=label,source_id=source,noise_level=noise,
        choice=label if correct or label!=0 else int(target["task"][0])-1,tie=False,timeout=False,L_s=.7,gap_hz=2.,
        native_seed=2026110201 if shared else 100+rep,slot=(index+rep)%20 if shared else index%20,
        geometry_sha256="a"*64,native_protocol_sha256="b"*64,total_neurons=1000*int(target["task"][0]))
        for rep in range(repeats) for index in target["image_ids"]
        for source,noise,label in [target["image_metadata"][str(index)]]]


def make_stage(monkeypatch,task="3class"):
    memory = Memory()
    monkeypatch.setattr(final,"checked",memory.read)
    monkeypatch.setattr(final,"write_new",memory.write)
    monkeypatch.setattr(final,"_load",memory.load)
    monkeypatch.setattr(final,"pin",lambda path:memory.values[str(path)][1])
    monkeypatch.setattr(final,"_read_json",lambda path:memory.load(str(path))[1])
    monkeypatch.setattr(final.strict,"_source",lambda receipt:memory.read(receipt))
    monkeypatch.setattr(final.strict.bridge_advance,"checked",memory.read)
    source = memory.put("method_source",dict(RAM_fixture=True))
    monkeypatch.setattr(final,"_source_pins",lambda:[source])
    target = make_target(task)
    shared = task=="4class"
    prepared = memory.put("prepared",{})
    source_advance = memory.put("source_advance",{})
    protocol_pin = memory.put("no_image_protocol",dict(role="zero_sensory_DATA_arm",executed=False))
    monkeypatch.setattr(final,"_no_image_protocol",lambda prepared,task:protocol_pin)
    original_parameters = SynapticCircuit().to_dict()
    finalist_parameters = SynapticCircuit(excitatory_tau_ms=21.).to_dict()
    spec = gain_spec([0.,.05],3) if task=="3class" else zero_gain_spec(4)
    plan = dict(repeats=[])
    for rep in range(10):
        batches = []
        for start in range(0,len(target["image_ids"]),20):
            batches.append([dict(index=start+((slot-rep)%20 if shared else slot)) for slot in range(20)])
        plan["repeats"].append(dict(seed=2026110201 if shared else 100+rep,batches=batches))
    plan_pin = memory.put("paired_plan",plan)
    registration,baseline = memory.put("registration",{}),memory.put("baseline",{})
    target_pin,clock_pin = memory.put("target",target),memory.put("clock",{})
    base_bridge = "e"*64
    profiles = {}
    for name,parameters,gains in (("reference-original",original_parameters,zero_gain_spec(int(task[0]))),
        ("reference-working",original_parameters,spec),("finalist",finalist_parameters,spec)):
        if name=="reference-working" and task=="4class":
            continue
        rows = endpoints(target,3,correct=name=="finalist",shared=shared)
        profiles[name] = dict(parameters=parameters,class_gain_spec=gains,head_sha256=final.strict._head(base_bridge,gains),
            physical_trial_identity=native.profile_identity(dict(parameters=parameters,class_gain_spec=gains)),
            source_bank=memory.put(name+"_R3_bank",{}),source_record_id=name+"_R3",
            source_endpoints=memory.put(name+"_R3_endpoints",rows),source_validation=memory.put(name+"_R3_validation",{}),source_repeat_ids=[0,1,2])
    roles = dict(original_reference="reference-original",working_reference="reference-working" if task=="3class" else "reference-original",finalist="finalist")
    reference = dict(target=target_pin,reference_lock=clock_pin,target_sha256=target["target_sha256"],DT_offset_s=.3,DT_slope=1.,
        geometry=dict(total_neurons=1000*int(task[0]),geometry_sha256="a"*64),native_protocol=dict(protocol_sha256="b"*64,stimulus_duration_ms=500.,threshold_hz=25.),
        paired_plan=plan_pin,registration=registration,original_baseline_bank=baseline,base_bridge_sha256=base_bridge,base_evidence_sha256="f"*64)
    parent_request = dict(task=task,phase="all",registration=registration,paired_plan_sha256=plan_pin["sha256"],
        filtered_target_sha256=target["target_sha256"],filtered_target_file_sha256=target_pin["sha256"],
        base_bridge_sha256=base_bridge,base_evidence_sha256="f"*64,baseline_bank_sha256=baseline["sha256"],scope=final.local.SCOPE)
    source_bank = dict(deployment=memory.put("source_deployment",dict(request=parent_request)))
    review = final.qualifying_review(target,memory.read(profiles["finalist"]["source_endpoints"]),
        memory.read(profiles["reference-original"]["source_endpoints"]),memory.read(profiles[roles["working_reference"]]["source_endpoints"]),.3)
    assert review["intrinsic_R3_qualified_for_R10_confirmation"]
    auth = dict(prepared_pin=prepared,prepared={},advance_pin=source_advance,advance={},source_family="exploratory_intrinsic" if task=="3class" else "strict_intrinsic",
        reference_pin=memory.put("source_reference",reference),reference=reference,target=target,registry={"task":task},
        history_pin=memory.put("source_history",{}),history={},collection={},bank_pin=memory.put("qualifying_bank",source_bank),bank=source_bank,
        candidate=dict(id=profiles["finalist"]["source_record_id"]),profiles=profiles,role_map=roles,review=review,source_review=memory.put("source_review",{}))
    def authenticate(prepared_arg,advance_arg):
        assert memory.load(prepared_arg)[0]==prepared and memory.load(advance_arg)[0]==source_advance
        return deepcopy(auth)
    monkeypatch.setattr(final,"authenticate_R3",authenticate)
    return memory,auth


@pytest.fixture
def stage(monkeypatch):
    return make_stage(monkeypatch)


def frozen(stage):
    memory,auth=stage
    result=memory.read(final.freeze_finalist(auth["prepared_pin"],auth["advance_pin"],"future_final"))
    return result,memory.read(result["final_lock"])


def make_bank(stage,result,lock):
    memory,auth=stage
    request=memory.read(result["final_request"])["native_request"]
    inventory=memory.put("final_inventory",dict(backup_complete=True,status="backed_up",session_status="COMPLETE",ref="fixture/final",version_number=1))
    deployment=memory.put(Path("C:/RAM_final/deployment.json"),dict(status="exact_private_v1",job=dict(kernel_slug="fixture/final"),submission=dict(version_number=1),
        request=request,request_content_sha256=final.digest(request),source_fingerprint="pinned_notebook",package_sha256="1"*64))
    memory.put(Path("C:/RAM_final/official_start_attestation.json"),dict(ref="fixture/final",version_number=1,is_private=True,machine_shape="NvidiaTeslaT4",source_fingerprint="pinned_notebook"))
    identity=dict(schema="filtered_wang_native_identity_v1",executor_schema=native.BINDING_SCHEMA,task=lock["task"],phase="all",full_images=len(auth["target"]["image_ids"]),
        package_sha256="1"*64,request_sha256=final.digest(request),role_map=lock["role_map"],trial_profiles=native.portable_profiles(lock["trial_profiles"]),
        **{name:request[name] for name in native.FIELDS},**native.flags())
    records=[]
    for trial in request["trials"]:
        profile=lock["trial_profiles"][trial["id"]]
        validation=memory.put(trial["id"]+"_final_validation",dict(schema=native.VALIDATION_SCHEMA,trial=trial["id"],physical_trial_identity=profile["physical_trial_identity"],
            source_identity=identity,inventory=inventory,intrinsic_parameters=profile["parameters"],class_gain_spec=profile["class_gain_spec"],
            qualifying_prefix_replay_passed=True,qualifying_prefix_replay_repeat_ids=[0,1,2],fresh_technical_replay_passed=True,
            verified_data_control_proof_count=(len(auth["target"]["image_ids"])//20+2)*10,synthetic=False,fantasy=False,
            **dict.fromkeys(final.CONTROL_FLAGS,True),**{name:request[name] for name in native.FIELDS},**native.flags()))
        rows=endpoints(auth["target"],10,correct=trial["id"]=="finalist",shared=lock["task"]=="4class")
        records.append(dict(id=trial["id"],task=lock["task"],repeat_ids=list(range(10)),intrinsic_parameters=profile["parameters"],class_gain_spec=profile["class_gain_spec"],
            physical_trial_identity=profile["physical_trial_identity"],native_controls_eligible=True,filtered_target_sha256=lock["target_sha256"],geometry_sha256="a"*64,protocol_sha256="b"*64,
            native_validation=validation,native_validation_sha256=validation["sha256"],endpoints=memory.put(trial["id"]+"_final_endpoints",rows)))
    cost=memory.put("final_cost",dict(schema="filtered_wang_actual_native_cost_v1",remote=dict(ref="fixture/final",version=1),inventory=inventory,
        authoritative_job_wall_seconds=None,wall_seconds_status="pending_authoritative_remote_runtime",native_device_seconds=123.,completed_full_corpus_trials=len(records),synthetic=False,fantasy=False))
    source=memory.put(str(final.ROOT/"tools/final_native_r10_gpu.py"),dict(fake_source_for_RAM_only=True))
    return memory.put("final_bank",dict(schema=native.BANK_SCHEMA,status="independently_verified_native_bank",final_lock=result["final_lock"],final_identity_sha256=lock["final_identity_sha256"],
        role_map=lock["role_map"],baseline_bank=lock["original_baseline_bank"],baseline_original_replay_passed=True,raw_human_outcomes_used=False,source=source,
        deployment=deployment,inventory=inventory,source_identity=identity,final_request=result["final_request"],records=records,cost_ledger=cost,**native.flags()))


def test_R3_recomputation_requires_HH_and_all_five_against_both_not_unqualified_starting_head():
    target=make_target("3class")
    bad=endpoints(target,3)
    good=endpoints(target,3,correct=True)
    valid=final.qualifying_review(target,good,bad,bad,.3)
    assert valid["intrinsic_R3_qualified_for_R10_confirmation"] and not valid["accepted"]
    assert not final.qualifying_review(target,good,good,bad,.3)["intrinsic_R3_qualified_for_R10_confirmation"]
    delayed=deepcopy(good)
    for row in delayed:row["L_s"]+=1.
    assert not final.qualifying_review(target,delayed,bad,bad,.3)["intrinsic_R3_qualified_for_R10_confirmation"]
    assert valid["starting_head_qualification_changed"] is False


def test_K3_freeze_has_one_finalist_three_physical_arms_and_no_image_deliverable_incomplete(stage):
    memory,auth=stage
    result,lock=frozen(stage)
    assert lock["schema"]==native.LOCK_SCHEMA and len(lock["trial_profiles"])==3
    assert lock["source_family"]=="exploratory_intrinsic" and lock["starting_head_qualification_changed"] is False
    assert not lock["accepted"] and not lock["final_R10_passed"] and not lock["behavioral_no_image_control_complete"]
    request=memory.read(result["final_request"])["native_request"]
    assert native.validate_trials(request,lock["trial_profiles"])==list(range(10))
    assert all(trial["repeat_ids"]==list(range(10)) for trial in request["trials"])
    assert request["no_image_protocol_sha256"]==lock["no_image_protocol"]["sha256"]
    READ_LOCK(result["final_lock"])
    forecast=memory.read(result["output_forecast"])
    assert forecast["total_data_batches"]==810 and forecast["total_nominal_control_batches"]==60
    assert forecast["required_no_image_DATA_paths_not_yet_included"]==5400
    assert not forecast["cache_savings_assumed"] and not forecast["future_execution_admitted"]


def test_W0_neutral_reference_alias_is_explicit_and_not_double_charged(monkeypatch):
    stage=make_stage(monkeypatch,"4class")
    memory,auth=stage
    result,lock=frozen(stage)
    assert len(lock["trial_profiles"])==2 and lock["role_map"]["working_reference"]=="reference-original"
    assert memory.read(result["output_forecast"])["total_data_batches"]==720
    verified=final.verify_final_bank(make_bank(stage,result,lock),result["final_lock"])
    assert verified["records"]["finalist"]["sampling_design"]["unique_seedslot_perimage_min"]==10
    assert verified["records"]["finalist"]["sampling_design"]["sampling_variance_interpretation"]=="shared_seed_schedule_variance"


@pytest.mark.parametrize("field,value",[("DT_offset_s",.4),("DT_slope",1.1),("target_sha256","wrongtarget"),
    ("final_identity_sha256","f"*64),("finalist_parameters",SynapticCircuit(excitatory_tau_ms=22.).to_dict())])
def test_frozen_identity_clock_target_and_parameters_cannot_drift(stage,field,value):
    memory,auth=stage
    result,lock=frozen(stage)
    changed=memory.put("changed_lock",dict(lock,**{field:value}))
    with pytest.raises(ValueError):READ_LOCK(changed)


@pytest.mark.parametrize("repeats",[[0,1,2],list(range(9)),[0,1,2,3,4,5,6,7,8,8],[0,True,2,3,4,5,6,7,8,9]])
def test_R3_missing_duplicate_or_boolean_repeat_labels_never_become_R10(stage,repeats):
    memory,auth=stage
    result,lock=frozen(stage)
    request=memory.read(result["final_request"])["native_request"]
    request["trials"][-1]["repeat_ids"]=repeats
    with pytest.raises(ValueError):native.validate_trials(request,lock["trial_profiles"])


@pytest.mark.parametrize("field,value",[("mode","exploratory_verified_R3_fixed_head"),("mode","qualified_R3_selected_bridge"),("accepted",True),("final_R10_passed",True)])
def test_old_modes_and_premature_acceptance_are_not_final_confirmation(stage,field,value):
    memory,auth=stage
    result,lock=frozen(stage)
    request=memory.read(result["final_request"])["native_request"]
    request[field]=value
    with pytest.raises(ValueError):native.validate_trials(request,lock["trial_profiles"])


def test_final_bank_full_raw_stream_coverage_and_review_remain_unaccepted(stage):
    memory,auth=stage
    result,lock=frozen(stage)
    bp=make_bank(stage,result,lock)
    verified=final.verify_final_bank(bp,result["final_lock"])
    assert len(verified["records"]["finalist"]["rows"])==5400
    assert verified["records"]["finalist"]["sampling_design"]["unique_physical_seed_count"]==10
    review=memory.read(final.review_final(bp,result["final_lock"],"review"))
    assert review["native_R10_accuracy_DT_guards_passed"]
    assert review["behavioral_no_image_superiority"] is None and not review["behavioral_no_image_control_complete"]
    assert not review["all_final_requirements_satisfied"] and not review["accepted"]


@pytest.mark.parametrize("kind",["missing","duplicate","reused_stream","wrong_parameters","wrong_physical_identity","incomplete_control","missing_fresh_replay","wrong_proof_count"])
def test_incomplete_or_wrong_actual_final_bank_fails_closed(stage,kind):
    memory,auth=stage
    result,lock=frozen(stage)
    doc=memory.read(make_bank(stage,result,lock))
    record=doc["records"][-1]
    if kind in ("missing","duplicate","reused_stream"):
        rows=memory.read(record["endpoints"])
        if kind=="missing":rows.pop()
        elif kind=="duplicate":rows[-1]=deepcopy(rows[0])
        else:rows[len(auth["target"]["image_ids"])]["native_seed"]=rows[0]["native_seed"]
        record["endpoints"]=memory.put("bad_rows",rows)
    elif kind=="wrong_parameters":record["intrinsic_parameters"]=SynapticCircuit(excitatory_tau_ms=22.).to_dict()
    elif kind=="wrong_physical_identity":record["physical_trial_identity"]="wrong_actual_physical_identity"
    else:
        validation=memory.read(record["native_validation"])
        field={"incomplete_control":"kinetic_and_dual_gpu_replay_passed","missing_fresh_replay":"fresh_technical_replay_passed","wrong_proof_count":"verified_data_control_proof_count"}[kind]
        validation[field]=0 if kind=="wrong_proof_count" else False
        record["native_validation"]=memory.put("bad_validation",validation)
        record["native_validation_sha256"]=record["native_validation"]["sha256"]
    with pytest.raises(ValueError):final.verify_final_bank(memory.put("bad_final_bank",doc),result["final_lock"])


def test_reference_role_cannot_replace_original_or_duplicate_physical_work(stage):
    memory,auth=stage
    result,lock=frozen(stage)
    request=memory.read(result["final_request"])["native_request"]
    request["role_map"]["original_reference"]="reference-working"
    with pytest.raises(ValueError):native.validate_trials(request,lock["trial_profiles"])
