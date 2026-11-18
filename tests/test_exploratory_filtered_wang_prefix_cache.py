"""RAM-only cache/transport and raw-verifier mocks; no packets or GPU calls."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tools import exploratory_filtered_wang_prefix_cache as cache
from tools.filtered_wang_native import gain_spec
from decision.synaptic_precision import SynapticCircuit
from behavioral.research.roshan_native_protocol import make_protocol
from behavioral.research.wang_accuracy_dt_stage import activity_identity
from test_advance_intrinsic_filtered_wang import Memory


@pytest.fixture
def world(monkeypatch):
    memory=Memory();spec=gain_spec([0.,.05],3)
    monkeypatch.setattr(cache,"read",lambda path:memory.load(path)[1])
    monkeypatch.setattr(cache,"checked",memory.read)
    monkeypatch.setattr(cache,"pin",lambda path:memory.load(path)[0])
    monkeypatch.setattr(cache,"sha",lambda path:cache.LEGACY_SHA256 if str(path) in (str(cache.LEGACY),"collector_source") else memory.load(path)[0]["sha256"])
    physics={"fixed_numeric_source":"a"*64}
    monkeypatch.setattr(cache.adaptive,"physics_hashes",lambda overlay:physics)
    protocol=make_protocol();geometry=dict(geometry_sha256="g"*64,total_neurons=3000)
    plan=dict(phase_manifest_sha256="a"*64,repeats=[dict(seed=100+r,batches=[[dict(index=20*b+i) for i in range(20)] for b in range(27)]) for r in range(3)])
    plan_pin=memory.put("paired_plan",plan);baseline_pin=memory.put("baseline",{})
    reference_pin=memory.put("working_reference",{});head="h"*64
    request=dict(schema=cache.native.REQUEST_SCHEMA,task="3class",phase="all",scope="filtered_DT3_C1_full_cohort_fit",
        registration=memory.put("registration",{}),paired_plan_sha256=plan_pin["sha256"],filtered_target_sha256="t"*64,
        filtered_target_file_sha256="f"*64,base_bridge_sha256="b"*64,base_evidence_sha256="e"*64,baseline_bank_sha256=baseline_pin["sha256"],
        working_head_sha256=head,exploratory_registration_sha256="x"*64)
    parameters=[SynapticCircuit().to_dict(),SynapticCircuit(inhibition_scale=1.05).to_dict()]
    physical=[cache.legacy.adaptive.load_file("filtered_wang_native.py").gain_identity(activity_identity(p,geometry,protocol,plan["phase_manifest_sha256"]),spec) for p in parameters]
    request["trials"]=[dict(id=name,parameters=p,class_gain_spec=spec,repeat_ids=[0,1,2],thresholds_hz=[25.],threshold_hz=25.)
        for name,p in zip(("reference-working-head","candidate"),parameters)]
    archives={};banks=[]
    def make_bank(name,repeats,indices,old=False):
        records=[];verified={};files={}
        for index in indices:
            validation=memory.put(name+f"_validation{index}",dict.fromkeys((*cache.legacy.FLAGS,"seed_slot_and_full_coverage_verified"),True)|dict(synthetic=False,fantasy=False))
            records.append(dict(id=str(index),physical_trial_identity=physical[index],class_gain_spec=spec,intrinsic_parameters=parameters[index],repeat_ids=repeats,
                geometry_sha256=geometry["geometry_sha256"],protocol_sha256=protocol["protocol_sha256"],filtered_target_sha256="t"*64,base_bridge_sha256="b"*64,
                native_controls_eligible=True,native_validation=validation,native_validation_sha256=validation["sha256"],endpoints=memory.put(name+f"_rows{index}",[])))
            for repeat in repeats:
                prefix=f"wang_fit/native/trials/{physical[index]}/repeat-{repeat:02d}/"
                for file in [*(f"batch-{i:04d}/verified.json" for i in range(27)),"control-0/verified.json","control-1/verified.json"]:
                    member=prefix+file;verified[member]=member;files[member]=dict(currently_published=True,backup_status="verified",downloaded_bytes=10,sha256="v"*64)
        session="wang_fit/native/sessions/"+name+"/session.json";verified[session]=session;files[session]=dict(currently_published=True,backup_status="verified",downloaded_bytes=10,sha256="s"*64)
        deployment=memory.put(Path("C:/RAM_prefix")/name/"deployment.json",dict(status="exact_private_v1",job=dict(account="hmohammadi03",kernel_slug="hmohammadi03/"+name,job=name),
            submission=dict(version_number=1),original_payload=dict(sha256="c"*64),request=dict(request),plan=plan_pin,source_fingerprint="fingerprint"))
        memory.put(Path(deployment["path"]).with_name("official_start_attestation.json"),dict(ref="hmohammadi03/"+name,version_number=1,is_private=True,machine_shape="NvidiaTeslaT4",source_fingerprint="fingerprint"))
        inventory=memory.put(name+"_inventory",{})
        doc=dict(schema="filtered_wang_verified_class_gain_bank_v1" if old else cache.native.BANK_SCHEMA,status="independently_verified_native_bank",baseline_replay_passed=True,
            baseline_working_replay_passed=True,working_reference=reference_pin,working_head_sha256=head,baseline_bank=baseline_pin,source=dict(path="collector_source",sha256=cache.LEGACY_SHA256),
            deployment=deployment,inventory=inventory,records=records,**cache.native.flags())
        receipt=memory.put(name+"_bank",doc);archives[inventory["path"]]=SimpleNamespace(verified=verified,files=files);banks.append(receipt)
        return receipt
    working=make_bank("old_class_R3",[0,1,2],[0],True)
    initial=make_bank("new_intrinsic_R1",[0],[0,1])
    ctx=dict(task="3class",request=request,baseline=dict(paired_plan=plan_pin),base=dict(geometry=geometry,native_protocol=protocol,capsule=dict(sha256="c"*64)),
        history_document=dict(rounds=[dict(native_bank=initial)]),working_reference=reference_pin,working_reference_bank=working,reference=dict(working_head_sha256=head))
    audits=[]
    def verify(ctx,record,doc,archive,overlay,repeats,audit,support):
        audits.append((record["physical_trial_identity"],list(repeats)))
        return {name for name in archive.verified if any(name.startswith(f'wang_fit/native/trials/{record["physical_trial_identity"]}/repeat-{r:02d}/') for r in repeats)}
    monkeypatch.setattr(cache,"_verify_prefixes",verify)
    audit=SimpleNamespace(verified_uploaded_overlay=lambda doc:{},complete_inventory=lambda path,*args:(archives[path],{}))
    support=cache.legacy.adaptive.load_file("filtered_wang_native.py")
    return SimpleNamespace(memory=memory,ctx=ctx,bank_paths=[p["path"] for p in banks],banks=banks,archives=archives,audit=audit,support=support,physics=physics,physical=physical,audits=audits)


def test_reuse_reference_R0_R1_R2_and_candidate_R0_without_rerunning_any_actual_prefix(world):
    w=world
    manifest,ancestry=cache.select_cache(w.ctx,"hmohammadi03",list(reversed(w.bank_paths)),w.physics,w.audit,w.support)
    assert manifest["physical_prefixes"][w.physical[0]]["repeat_ids"]==[0,1,2]
    assert manifest["physical_prefixes"][w.physical[1]]["repeat_ids"]==[0]
    assert cache.prefix_count(manifest)==4 and len(ancestry)==2
    assert w.audits==[(w.physical[0],[0,1,2]),(w.physical[1],[0])]
    assert cache.prefix_count(manifest)*27==108
    forecast=cache.future_output_forecast("3class",2,[0,1,2],manifest)
    assert forecast["fresh_physical_repeat_prefixes"]==2 and forecast["cached_physical_repeat_prefixes"]==4
    assert forecast["fresh_physical_repeat_prefixes"]*27==54
    assert forecast["total_output_forecast_bytes"]>=forecast["imported_cache_output_bytes"]


def test_R1_request_does_not_import_unrequested_R1_R2(world):
    w=world
    for trial in w.ctx["request"]["trials"]:trial["repeat_ids"]=[0]
    manifest,_=cache.select_cache(w.ctx,"hmohammadi03",w.bank_paths,w.physics,w.audit,w.support)
    assert cache.prefix_count(manifest)==2 and all(row["repeat_ids"]==[0] for row in manifest["physical_prefixes"].values())


def test_other_owner_cannot_import_private_parent_cache(world):
    w=world
    manifest,_=cache.select_cache(w.ctx,"barekati77",w.bank_paths,w.physics,w.audit,w.support)
    assert cache.prefix_count(manifest)==0 and not manifest["parents"] and not w.audits


@pytest.mark.parametrize("mutation",["parameters","head","target","protocol","controls","synthetic","validation_pin"])
def test_identity_runtime_control_and_actual_native_metadata_must_match(world,mutation):
    w=world
    doc=w.memory.read(w.banks[0]);record=doc["records"][0]
    if mutation=="parameters":record["intrinsic_parameters"]=SynapticCircuit(excitatory_tau_ms=21.).to_dict()
    elif mutation=="head":record["class_gain_spec"]=gain_spec([.05,0.],3)
    elif mutation=="target":record["filtered_target_sha256"]="wrong"
    elif mutation=="protocol":record["protocol_sha256"]="wrong"
    elif mutation=="validation_pin":record["native_validation_sha256"]="wrong"
    else:
        value=w.memory.read(record["native_validation"])
        value["synthetic" if mutation=="synthetic" else "runtime_schedule_and_parameters_verified"]=True if mutation=="synthetic" else False
        record["native_validation"]=w.memory.put("changed_validation",value);record["native_validation_sha256"]=record["native_validation"]["sha256"]
    changed=w.memory.put(w.banks[0]["path"],doc)
    w.ctx["working_reference_bank"]=changed
    with pytest.raises(ValueError):cache.select_cache(w.ctx,"hmohammadi03",w.bank_paths,w.physics,w.audit,w.support)


def test_forecast_counts_prefixes_and_duplicate_members_once():
    source=dict(physical_prefixes={"a":dict(repeat_ids=[0,1,2]),"b":dict(repeat_ids=[0])},parents=[dict(files=[dict(name="same",bytes=20,sha256="x")]),dict(files=[dict(name="same",bytes=20,sha256="x")])])
    result=cache.future_output_forecast("3class",2,[0,1,2],source)
    assert result["imported_cache_output_bytes"]==20 and result["fresh_physical_repeat_prefixes"]==2
    source["physical_prefixes"]["a"]["repeat_ids"]=[0,0]
    with pytest.raises(ValueError):cache.prefix_count(source)


def test_preparation_factory_only_changes_cache_policy_counts_forecast_and_binds_additive_source():
    _,source=cache.prepare_function()
    assert 'cached_batches = prefix_count(cache) * batches' in source
    assert 'exploratory_filtered_wang_prefix_cache.py' in source
    assert 'from tools.exploratory_filtered_wang_hosted_entry import run' in source
    assert 'support.worker_overlay' in source and 'support.staged_overlay' in source
    _,old_collector=cache.legacy.collector_function()
    assert 'fresh_technical_gate_receipt' not in source or 'cache_manifest' in source
    assert cache.collect is cache.legacy.collect and 'reused_native_device_seconds' in old_collector


@pytest.fixture
def raw_prefix(monkeypatch):
    import behavioral.research.final_wang_native as raw_module
    memory=Memory();spec=gain_spec([0.,.05],3)
    plan=dict(repeats=[dict(seed=10+r,batches=[[dict(index=0)]]) for r in range(3)])
    geometry=dict(geometry_sha256="g"*64);protocol=dict(protocol_sha256="p"*64)
    ctx=dict(task="3class",baseline=dict(paired_plan=memory.put("plan",plan)),base=dict(geometry=geometry,native_protocol=protocol))
    rows=[dict(index=0,repeat=r,native_seed=10+r,slot=0) for r in range(3)]
    record=dict(physical_trial_identity="physical",intrinsic_parameters=SynapticCircuit().to_dict(),class_gain_spec=spec,endpoints=memory.put("rows",rows))
    verified={}
    for repeat in range(3):
        prefix=f"wang_fit/native/trials/physical/repeat-{repeat:02d}/"
        for name in ("batch-0000/verified.json","control-0/verified.json","control-1/verified.json"):
            logical=prefix+name;verified[logical]=logical
            memory.put(logical,dict(activity="raw.npz",class_gain_spec=spec))
            verified[logical.removesuffix("verified.json")+"raw.npz"]=logical+"raw"
    monkeypatch.setattr(cache,"read",lambda path:memory.load(path)[1])
    monkeypatch.setattr(cache,"checked",memory.read)
    arrays=dict(class_log_gains=np.array(spec["class_log_gains"]),class_multipliers=np.array(spec["multipliers"]))
    monkeypatch.setattr(raw_module,"load_archive",lambda path:arrays)
    gpu=SimpleNamespace(batch_identity=lambda *a,**k:"batch",trial_identity=lambda *a,**k:"trial")
    controls=[dict(eligible=True) for _ in range(3)]
    audit=SimpleNamespace(gpu=gpu,scan_identity=lambda *a,**k:"scan",archived_inputs=lambda *a:({},dict(geometry=geometry,native_protocol=protocol),plan,np.zeros((1,30,3)),1.),
        sized=SimpleNamespace(audit_seed_replay=lambda *a,**k:{}),verified_kinetic_sources=lambda overlay:{},
        verify_trial=lambda *a:("physical",{}, {25.:dict(controls=controls,outputs=[],streams={})}),verify_rows=lambda *a:rows)
    support=cache.legacy.adaptive.load_file("filtered_wang_native.py")
    return SimpleNamespace(memory=memory,ctx=ctx,record=record,archive=SimpleNamespace(verified=verified),audit=audit,support=support,arrays=arrays,controls=controls,gpu=gpu)


def test_raw_prefixes_verify_data_two_controls_class_vectors_and_restore_callbacks(raw_prefix):
    w=raw_prefix
    before=(w.gpu.batch_identity,w.gpu.trial_identity,w.audit.scan_identity)
    names=cache._verify_prefixes(w.ctx,w.record,dict(preflight=dict(path="fixture"),plan={}),w.archive,{},[0,1,2],w.audit,w.support)
    assert len([name for name in names if name.endswith('verified.json')])==9
    assert before==(w.gpu.batch_identity,w.gpu.trial_identity,w.audit.scan_identity)


@pytest.mark.parametrize("mutation",["control","missing_proof","class_vector","endpoint"])
def test_raw_prefix_failure_is_not_a_cache_hit_and_always_restores_callbacks(raw_prefix,mutation):
    w=raw_prefix
    before=(w.gpu.batch_identity,w.gpu.trial_identity,w.audit.scan_identity)
    if mutation=="control":w.controls[1]["eligible"]=False
    elif mutation=="missing_proof":w.archive.verified.pop("wang_fit/native/trials/physical/repeat-01/control-1/verified.json")
    elif mutation=="class_vector":w.arrays["class_log_gains"]=np.array([0.,0.,0.])
    else:w.audit.verify_rows=lambda *a:[]
    with pytest.raises(ValueError):cache._verify_prefixes(w.ctx,w.record,dict(preflight=dict(path="fixture"),plan={}),w.archive,{},[0,1,2],w.audit,w.support)
    assert before==(w.gpu.batch_identity,w.gpu.trial_identity,w.audit.scan_identity)
