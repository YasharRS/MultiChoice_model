"""Synthetic RAM-only W0 cache/preparation transport; no real preparation."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import intrinsic_filtered_wang_prefix_cache as cache
from tools.filtered_wang_native import zero_gain_spec
from decision.synaptic_precision import SynapticCircuit
from behavioral.research.roshan_native_protocol import make_protocol
from behavioral.research.wang_accuracy_dt_stage import activity_identity
from test_advance_intrinsic_filtered_wang import Memory


@pytest.fixture
def world(monkeypatch):
    m=Memory();spec=zero_gain_spec(4)
    monkeypatch.setattr(cache,"read",lambda path:m.load(path)[1])
    monkeypatch.setattr(cache,"checked",m.read)
    monkeypatch.setattr(cache,"pin",lambda path:m.load(path)[0])
    monkeypatch.setattr(cache.reviewed,"read",lambda path:m.load(path)[1])
    monkeypatch.setattr(cache.reviewed,"pin",lambda path:m.load(path)[0])
    def sha(path):
        if str(path) in (str(cache.HERE/"intrinsic_filtered_wang_gpu.py"),"collector_source"):
            return cache.DEPENDENCIES["intrinsic_filtered_wang_gpu.py"]
        return m.load(path)[0]["sha256"]
    monkeypatch.setattr(cache,"sha",sha)
    physics={"fixed_worker":"a"*64}
    monkeypatch.setattr(cache.adaptive,"physics_hashes",lambda overlay:physics)
    geometry=dict(geometry_sha256="g"*64,total_neurons=4000)
    protocol=make_protocol()
    plan=dict(phase_manifest_sha256="b"*64,repeats=[dict(seed=2026110201,batches=[
        [dict(index=20*batch+((slot-rep)%20),expected_slot=slot) for slot in range(20)] for batch in range(36)]) for rep in range(3)])
    pp=m.put("plan",plan);bp=m.put("baseline",{})
    selected=m.put("selected_reference",{});lock=m.put("bridge_lock",{})
    head="h"*64
    request=dict(schema=cache.native.REQUEST_SCHEMA,task="4class",phase="all",scope="filtered_DT3_C1_full_cohort_fit",
        registration=m.put("registration",{}),paired_plan_sha256=pp["sha256"],filtered_target_sha256="t"*64,
        filtered_target_file_sha256="f"*64,base_bridge_sha256="b"*64,base_evidence_sha256="e"*64,baseline_bank_sha256=bp["sha256"],
        bridge_lock_sha256=lock["sha256"],selected_head_sha256=head,selected_reference_bank_sha256=selected["sha256"])
    parameters=[SynapticCircuit().to_dict(),SynapticCircuit(w_plus=1.65).to_dict(),SynapticCircuit(inhibitory_tau_ms=10.5).to_dict()]
    support=cache.adaptive.load_file("filtered_wang_native.py")
    physical=[support.gain_identity(activity_identity(p,geometry,protocol,plan["phase_manifest_sha256"]),spec) for p in parameters]
    request["trials"]=[dict(id=name,parameters=p,class_gain_spec=spec,repeat_ids=[0,1,2],threshold_hz=25.,thresholds_hz=[25.])
        for name,p in zip(("reference-selected-head","candidate-wplus"),parameters)]
    archives={};banks=[]
    def bank(name,repeats,indices):
        inventory=m.put(name+"_inventory",{})
        identity=dict(actual_source=True)
        records=[];verified={};files={}
        for index in indices:
            validation=m.put(name+f"_validation{index}",dict.fromkeys(cache.legacy.FLAGS,True)|dict(synthetic=False,fantasy=False))
            records.append(dict(id=str(index),task="4class",physical_trial_identity=physical[index],class_gain_spec=spec,
                intrinsic_parameters=parameters[index],repeat_ids=list(repeats),geometry_sha256=geometry["geometry_sha256"],
                protocol_sha256=protocol["protocol_sha256"],filtered_target_sha256="t"*64,base_bridge_sha256="b"*64,
                native_controls_eligible=True,native_validation=validation,native_validation_sha256=validation["sha256"],endpoints=m.put(name+f"_endpoints{index}",[])))
            for rep in repeats:
                prefix=f"wang_fit/native/trials/{physical[index]}/repeat-{rep:02d}/"
                for leaf in [*(f"batch-{b:04d}" for b in range(36)),"control-0","control-1"]:
                    logical=prefix+leaf+"/verified.json";verified[logical]=logical
                    files[logical]=dict(currently_published=True,backup_status="verified",downloaded_bytes=10,sha256="a"*64)
        session="wang_fit/native/sessions/"+name+"/approval.json";verified[session]=session
        files[session]=dict(currently_published=True,backup_status="verified",downloaded_bytes=10,sha256="s"*64)
        dp=m.put(Path("C:/RAM_W0_prefix")/name/"deployment.json",dict(status="exact_private_v1",job=dict(account="barekati77",kernel_slug="barekati77/"+name,job=name),
            submission=dict(version_number=1),original_payload=dict(sha256="c"*64),request=deepcopy(request),plan=pp,source_fingerprint="fingerprint"))
        m.put(Path(dp["path"]).with_name("official_start_attestation.json"),dict(ref="barekati77/"+name,version_number=1,is_private=True,machine_shape="NvidiaTeslaT4",source_fingerprint="fingerprint"))
        document=dict(schema=cache.native.BANK_SCHEMA,status="independently_verified_native_bank",baseline_selected_replay_passed=True,
            bridge_lock=lock,selected_reference_bank=selected,selected_head_sha256=head,reference_mode=cache.native.RETAINED_REFERENCE,
            selected_reference_repeat_ids=[0],baseline_bank=bp,source=dict(path="collector_source",sha256=cache.DEPENDENCIES["intrinsic_filtered_wang_gpu.py"]),
            deployment=dp,inventory=inventory,records=records)
        receipt=m.put(name+"_bank",document);banks.append(receipt)
        archives[inventory["path"]]=SimpleNamespace(verified=verified,files=files)
        return receipt
    initial=bank("actual_initial_R1",[0],[0,1,2])
    current=bank("actual_R3",[0,1,2],[0,2])
    ctx=dict(task="4class",request=request,baseline=dict(paired_plan=pp),base=dict(geometry=geometry,native_protocol=protocol,capsule=dict(sha256="c"*64)),
        history_document=dict(rounds=[dict(native_bank=initial),dict(native_bank=current)]),selected_reference_bank=selected,bridge_lock=lock,
        bridge=dict(selected_head_sha256=head,mode=cache.native.RETAINED_REFERENCE,selected_reference_repeat_ids=[0]))
    calls=[]
    def verify(ctx,record,doc,archive,overlay,repeats,*args):
        calls.append((record["physical_trial_identity"],list(repeats)))
        return {n for n in archive.verified if any(n.startswith(f'wang_fit/native/trials/{record["physical_trial_identity"]}/repeat-{r:02d}/') for r in repeats)}
    monkeypatch.setattr(cache,"_verify_prefixes",verify)
    audit=SimpleNamespace(verified_uploaded_overlay=lambda doc:{},complete_inventory=lambda path,*a:(archives[path],{}))
    return SimpleNamespace(m=m,ctx=ctx,banks=banks,paths=[p["path"] for p in banks],archives=archives,physical=physical,calls=calls,
        physics=physics,support=support,audit=audit,initial=initial,current=current)


def test_reference_R3_plus_measured_wplus_R0_reuses_four_actual_prefixes(world):
    w=world
    manifest,ancestry=cache.select_cache(w.ctx,"barekati77",w.paths,w.physics,w.audit,w.support)
    assert cache.prefix_count(manifest)==4
    assert manifest["physical_prefixes"][w.physical[0]]["repeat_ids"]==[0,1,2]
    assert manifest["physical_prefixes"][w.physical[1]]["repeat_ids"]==[0]
    assert w.physical[2] not in manifest["physical_prefixes"]
    assert sorted(w.calls)==sorted([(w.physical[0],[0,1,2]),(w.physical[1],[0])])
    names=[f["name"] for parent in manifest["parents"] for f in parent["files"]]
    assert sum("/batch-" in n for n in names)==144 and sum("/control-" in n for n in names)==8
    forecast=cache.future_output_forecast("4class",2,[0,1,2],manifest)
    assert forecast["fresh_physical_repeat_prefixes"]==2 and forecast["fresh_output_forecast_bytes"]==99090432
    assert manifest["selected_head_sha256"]==w.ctx["request"]["selected_head_sha256"] and "mode" not in manifest


def test_other_private_owner_runs_fresh_without_cross_owner_attachments(world):
    w=world
    manifest,ancestry=cache.select_cache(w.ctx,"hmohammadi03",w.paths,w.physics,w.audit,w.support)
    assert not manifest["parents"] and not manifest["physical_prefixes"] and not ancestry and not w.calls


@pytest.mark.parametrize("mutation", ["head","lock","mode","ancestral_tier","source","synthetic","validation_pin","class_spec","parameters"])
def test_changed_intrinsic_ancestry_or_actual_physical_metadata_fails_closed(world,mutation):
    w=world;bank=w.m.read(w.current)
    if mutation=="head":bank["selected_head_sha256"]="wrong"
    elif mutation=="lock":bank["bridge_lock"]=w.m.put("wrong_lock",{})
    elif mutation=="mode":bank["reference_mode"]="exploratory_verified_R3_fixed_head"
    elif mutation=="ancestral_tier":bank["selected_reference_repeat_ids"]=[0,1,2]
    elif mutation=="source":bank["source"]["sha256"]="wrong"
    elif mutation=="synthetic":
        validation=w.m.read(bank["records"][0]["native_validation"]);validation["synthetic"]=True
        p=w.m.put("synthetic_validation",validation);bank["records"][0]["native_validation"]=p;bank["records"][0]["native_validation_sha256"]=p["sha256"]
    elif mutation=="validation_pin":bank["records"][0]["native_validation_sha256"]="wrong"
    elif mutation=="class_spec":bank["records"][0]["class_gain_spec"]=zero_gain_spec(3)
    else:bank["records"][0]["intrinsic_parameters"]=SynapticCircuit(excitatory_tau_ms=21.).to_dict()
    changed=w.m.put(w.current["path"],bank);w.ctx["history_document"]["rounds"][-1]["native_bank"]=changed
    with pytest.raises(ValueError):cache.select_cache(w.ctx,"barekati77",w.paths,w.physics,w.audit,w.support)


@pytest.mark.parametrize("repeats", [[0,1],[False,1,2],[0,0,1]])
def test_partial_or_relabelled_repeat_tiers_cannot_create_R3_cache(world,repeats):
    w=world;bank=w.m.read(w.current);bank["records"][0]["repeat_ids"]=repeats
    updated=w.m.put(w.current["path"],bank);w.ctx["history_document"]["rounds"][-1]["native_bank"]=updated
    with pytest.raises(ValueError):cache.select_cache(w.ctx,"barekati77",w.paths,w.physics,w.audit,w.support)


def test_raw_control_failure_is_propagated_before_any_cache_hit(world,monkeypatch):
    def reject(*a):raise ValueError("actual nominal control failed")
    monkeypatch.setattr(cache,"_verify_prefixes",reject)
    with pytest.raises(ValueError,match="control failed"):
        cache.select_cache(world.ctx,"barekati77",world.paths,world.physics,world.audit,world.support)


def test_R1_only_request_never_imports_extra_R1_R2_rotations(world):
    w=world
    for trial in w.ctx["request"]["trials"]:trial["repeat_ids"]=[0]
    manifest,_=cache.select_cache(w.ctx,"barekati77",w.paths,w.physics,w.audit,w.support)
    assert cache.prefix_count(manifest)==2 and all(r["repeat_ids"]==[0] for r in manifest["physical_prefixes"].values())


def test_preparer_changes_counts_and_adds_own_source_without_changing_worker_or_collector():
    _,source=cache.prepare_function()
    assert 'cached_batches = prefix_count(cache) * batches' in source
    assert 'intrinsic_filtered_wang_prefix_cache.py' in source
    assert 'exploratory_filtered_wang_prefix_cache.py' in source
    assert 'from tools.intrinsic_filtered_wang_hosted_entry import run' in source
    assert cache.collect is cache.legacy.collect and cache._verify_prefixes is cache.reviewed._verify_prefixes
    assert 'schema=native.BINDING_SCHEMA' in source and 'schema="intrinsic_filtered_wang_local_preparation_v1"' in source
    assert 'support.worker_overlay' in source and 'support.staged_overlay' in source
