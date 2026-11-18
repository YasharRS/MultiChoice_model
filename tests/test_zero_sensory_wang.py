"""RAM-only zero-DATA contracts; no actual final lock, model, packet or API."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from decision.synaptic_precision import SynapticCircuit
from tools import filtered_wang_native as visual
from tools import zero_sensory_wang_native as native
from tools import zero_sensory_wang_gpu as gpu
from tools import score_zero_sensory_wang as score
from test_run_filtered_native_wang import make_target
from test_final_native_r10_wang import endpoints,make_stage,frozen
from test_advance_intrinsic_filtered_wang import Memory

ROOT=Path(native.__file__).resolve().parents[1]
APPROVED=ROOT.parent/"Multichoice_goal38_approved_c119e37"


def request_fixture(task="3class"):
    k=int(task[0])
    profile=dict(parameters=SynapticCircuit(excitatory_tau_ms=21.).to_dict(),
        class_gain_spec=visual.gain_spec([.05]+[0.]*(k-2),k),head_sha256="1"*64,physical_trial_identity="2"*64)
    request=dict(schema=native.REQUEST_SCHEMA,task=task,phase="all",scope="filtered_DT3_C1_full_cohort_fit",
        filtered_target_sha256="4"*64,**dict.fromkeys(native.FIELDS,"3"*64),**native.flags())
    request.update(no_image_protocol_sha256=native.PROTOCOL_SHA256,zero_evidence_identity_sha256=native.EVIDENCE_IDENTITY,
        zero_physical_trial_identity=native.zero_data_identity(profile["physical_trial_identity"]))
    request["trials"]=[dict(id="zero-sensory-DATA",parameters=profile["parameters"],class_gain_spec=profile["class_gain_spec"],
        repeat_ids=list(range(10)),threshold_hz=25.,thresholds_hz=[25.])]
    return request,profile


@pytest.mark.parametrize("task",["3class","4class"])
def test_explicit_R10_identity_and_no_fixture_alias(task):
    request,profile=request_fixture(task)
    assert native.validate_request(request,profile)==list(range(10))
    assert native.zero_data_identity(profile["physical_trial_identity"])!=profile["physical_trial_identity"]
    assert native.zero_data_identity("key",mode="anchor")==native.zero_data_identity("key",mode="control")=="key"
    binding=dict(schema=native.BINDING_SCHEMA,finalist_profile=profile,**{name:request[name] for name in native.FIELDS},**native.flags())
    assert native.identity_extra(request,binding)["finalist_profile"]==profile


@pytest.mark.parametrize("change",["repeat_missing","repeat_duplicate","repeat_bool","parameters","gains","threshold","protocol","visual_schema","technical_fixture","accepted","independence"])
def test_request_fails_closed(change):
    request,profile=request_fixture();trial=request["trials"][0]
    if change=="repeat_missing":trial["repeat_ids"].pop()
    elif change=="repeat_duplicate":trial["repeat_ids"][-1]=8
    elif change=="repeat_bool":trial["repeat_ids"][0]=False
    elif change=="parameters":trial["parameters"]=SynapticCircuit().to_dict()
    elif change=="gains":trial["class_gain_spec"]=visual.zero_gain_spec(3)
    elif change=="threshold":trial["threshold_hz"]=20.
    elif change=="protocol":request["no_image_protocol_sha256"]="f"*64
    elif change=="visual_schema":request["schema"]="filtered_wang_final_R10_native_requests_v1"
    elif change=="technical_fixture":request["technical_fixture_is_behavioral_DATA"]=True
    elif change=="accepted":request["accepted"]=True
    else:request["schedule_labels_are_independent_blank_images"]=True
    with pytest.raises(ValueError):native.validate_request(request,profile)


def test_zero_after_class_strength_has_no_extra_input_or_mutation():
    source=np.arange(20*30*3,dtype=np.float64).reshape(20,30,3)/50.
    saved=source.copy();scaled=visual.scale_data_evidence(source,visual.gain_spec([.05,0.],3))
    assert np.count_nonzero(native.zero_data_evidence(scaled))==0
    assert np.array_equal(source,saved)
    assert np.array_equal(native.zero_data_evidence(np.zeros_like(source)),np.zeros_like(source))
    for bad in (source.astype(np.float32),np.full_like(source,np.nan),-np.ones_like(source),source[:,0,:]):
        with pytest.raises(ValueError):native.zero_data_evidence(bad)


@pytest.mark.parametrize("k",[3,4])
def test_actual_schedule_zero_rates_and_unchanged_nominal_positive_control(k):
    from decision.config import WangConfig
    from decision.inputs import RateSchedule
    from behavioral.research import roshan_native_protocol as timing
    cfg=WangConfig(n_choices=k,total_neurons=1000*k,stim_off_ms=550.)
    protocol=timing.make_protocol(positive_control=timing.DIRECT_PREFERRED_CONTROL)
    data=native.zero_data_evidence(np.ones((20,30,k),dtype=np.float64))
    schedule=timing.stimulus_schedule(data,40.,cfg,protocol)
    assert schedule.shape==(30000,20,k) and not schedule.any()
    assert not RateSchedule(schedule).packed(cfg).any()
    evidence=timing.control_evidence_for_protocol(dict(control="preferred",preferred=0),k,40.,protocol)
    positive=timing.stimulus_schedule(np.broadcast_to(evidence,(20,30,k)),40.,cfg,protocol,control=True)
    assert np.array_equal(positive[500,0],np.array([240.]+[40.]*(k-1)))
    assert not positive[:500].any() and not positive[5500:].any()


def test_checked_production_overlays_preserve_nominal_controls_and_gates():
    worker=native.worker_overlay((APPROVED/"tools/final_wang_kaggle_gpu.py").read_text())
    staged=native.staged_overlay((APPROVED/"tools/staged_wang_native_runner.py").read_text())
    tree=ast.parse(worker)
    nodes=[node for node in ast.walk(tree) if isinstance(node,ast.If) and ast.unparse(node.test)=='mode == \'data\'']
    assert any([ast.unparse(n) for n in node.body]==[
        'evidence = scale_data_evidence(evidence, class_gain_spec)','evidence = zero_data_evidence(evidence)'] for node in nodes)
    assert worker.count('evidence = zero_data_evidence(evidence)')==1
    assert 'RateSchedule(schedule)' in worker
    assert 'crossings <= 1 and favoured["eligible"]' in staged
    assert 'if not active:\n                continue' in staged
    assert 'row["rows"] = []' in staged
    assert 'list(range(10))' in staged
    compile(worker,"worker","exec");compile(staged,"staged","exec")
    with pytest.raises(ValueError):native.worker_overlay(worker)


def stage_runner(*,eligible):
    """Execute the real transformed run_stage, stubbing measurement only."""
    from tools import staged_wang_native_runner as original
    source=native.staged_overlay((APPROVED/"tools/staged_wang_native_runner.py").read_text())
    cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef))
    space=dict(original.__dict__,zero_data_identity=native.zero_data_identity,EVIDENCE_IDENTITY=native.EVIDENCE_IDENTITY,
        ROLE=native.ROLE,gain_identity=visual.gain_identity,threshold_protocols=lambda *a:{25.:dict(threshold_hz=25.,protocol_sha256="b"*64)},
        phase_batches=lambda *a:1,image_ids_for_phase=lambda *a:list(range(20)),native_config=lambda *a:SimpleNamespace(batch_size=20,n_choices=3),
        preferred_response=lambda *a,**k:dict(eligible=eligible),positive_control_name=lambda p:"nominal",native_tags=lambda *a:{})
    exec(compile(ast.Module(body=[cls],type_ignores=[]),"real_zero_stage","exec"),space)
    runner=object.__new__(space[cls.name]);runner.task="3class";runner.geometry=dict(geometry_sha256="a"*64);runner.protocol={}
    runner.root=Path("C:/RAM/native");runner.class_gain_spec=visual.zero_gain_spec(3)
    runner.plan=dict(phase_manifest_sha256="a"*64,repeats=[dict(seed=100+r,batches=[[dict(index=i) for i in range(20)]]) for r in range(10)])
    runner._checked_parameters=lambda p:p
    runner._control_specs=lambda folder:[dict(items=[{}],path=str(folder/"control-0")),dict(items=[{}],path=str(folder/"control-1"))]
    calls=[]
    runner._measure=lambda mode,p,record,specs:(calls.append(mode) or [{} for s in specs])
    runner._replay_thresholds=lambda *a:{25.:dict(timeout=np.ones(20,dtype=bool),choice=np.full(20,-1))}
    space.update(activity_identity=lambda *a:"a"*64,trial_identity=lambda *a:"b"*64,endpoint=lambda item,value,slot,seed:dict(item,repeat=seed-100))
    return runner,calls


def test_complete_timeout_DATA_valid_but_nominal_failure_suppresses_DATA():
    runner,calls=stage_runner(eligible=True)
    result=runner.run_stage({},list(range(10)),"all",[25.])
    assert result["input_role"]==native.ROLE and result["readouts"][25.]["native_controls_eligible"] is True
    assert len(result["readouts"][25.]["rows"])==200 and calls.count("data")==10
    runner,calls=stage_runner(eligible=False)
    result=runner.run_stage({},list(range(10)),"all",[25.])
    assert result["readouts"][25.]["native_controls_eligible"] is False and result["readouts"][25.]["rows"]==[]
    assert "data" not in calls


def input_fixture(kind="data"):
    spec=visual.gain_spec([.05,0.],3)
    proof=dict(class_gain_spec=spec,input_role=native.ROLE if kind=="data" else "nominal_technical_fixture",
        zero_evidence_identity_sha256=native.EVIDENCE_IDENTITY if kind=="data" else None,native_start=1.,native_end=3.)
    raw=dict(class_log_gains=np.array(spec["class_log_gains"]),class_multipliers=np.array(spec["multipliers"]),
        zero_sensory_DATA=np.asarray(kind=="data"),zero_evidence_identity=np.asarray(native.EVIDENCE_IDENTITY if kind=="data" else ""),
        input_evidence=np.zeros((20,30,3),dtype=np.float64) if kind=="data" else np.ones((20,30,3),dtype=np.float64))
    return proof,raw,spec


def test_raw_proof_requires_zero_DATA_but_preserves_positive_control():
    for kind in ("data","control"):
        proof,raw,spec=input_fixture(kind)
        assert gpu.verify_input_metadata(proof,raw,spec,kind)==2.


@pytest.mark.parametrize("change",["sensory","float32","role","evidence_identity","gains","technical","interval"])
def test_raw_zero_input_proof_rejects_relabelled_or_changed_input(change):
    proof,raw,spec=input_fixture()
    if change=="sensory":raw["input_evidence"][0,0,0]=1.
    elif change=="float32":raw["input_evidence"]=raw["input_evidence"].astype(np.float32)
    elif change=="role":proof["input_role"]="technical_zero_fixture"
    elif change=="evidence_identity":proof["zero_evidence_identity_sha256"]="f"*64
    elif change=="gains":raw["class_log_gains"][0]+=.01
    elif change=="technical":raw["zero_sensory_DATA"]=np.asarray(False)
    else:proof["native_end"]=float("nan")
    with pytest.raises(ValueError):gpu.verify_input_metadata(proof,raw,spec,"data")


def test_prepare_factory_is_checked_fresh_R10_only(monkeypatch):
    gpu.verify_sources()
    function,source=gpu.prepare_function()
    assert callable(function)
    assert "zero_sensory_wang_hosted_entry" in source and "zero_sensory_wang_local_preparation_v1" in source
    request,_=request_fixture();ctx=dict(request=request)
    checks=[]
    monkeypatch.setattr(gpu,"verify_physics",lambda *a,**kw:checks.append(kw))
    audit=SimpleNamespace(__file__=str(APPROVED/"tools/review_wang_accuracy_dt_native.py"))
    manifest,ancestry=gpu.no_cache(ctx,"owner",[],{},audit,None)
    assert manifest["parents"]==[] and manifest["physical_prefixes"]=={} and ancestry==[]
    assert checks==[dict(expected_physics={})]
    with pytest.raises(ValueError):gpu.no_cache(ctx,"owner",["visual_R3"],{},None,None)


@pytest.mark.parametrize("controls_pass,cache",[(True,False),(False,False),(True,True)])
def test_hosted_R10_uses_locked_profile_and_never_bypasses_controls(monkeypatch,controls_pass,cache):
    from tools import zero_sensory_wang_hosted_entry as hosted
    request,profile=request_fixture();request["paired_plan_sha256"]="5"*64
    code,output=Path("C:/RAM/code"),Path("C:/RAM/output")
    binding=dict(schema=native.BINDING_SCHEMA,task="3class",version_number=1,ref="fixture/zero",native_request_sha256="5"*64,
        cache_manifest_sha256=None,cached_data_batches=0,finalist_profile=profile,**{name:request[name] for name in native.FIELDS},**native.flags())
    objects={str(code/"base_job.json"):dict(tasks=["3class"]),str(code/"accuracy_dt_native_request.json"):request,str(code/"adaptive_execution_binding.json"):binding}
    written={};calls=[]
    monkeypatch.setattr(hosted,"read",lambda p:deepcopy(objects[str(p)]))
    monkeypatch.setattr(hosted,"sha",lambda p:"5"*64)
    monkeypatch.setattr(hosted,"write",lambda p,v:written.update({str(p):deepcopy(v)}))
    monkeypatch.setattr(Path,"exists",lambda p:cache if p.name=="import_native_cache.json" else False)
    monkeypatch.setattr(Path,"mkdir",lambda *a,**k:None)
    monkeypatch.setattr(hosted,"native_geometry",lambda *a:dict(geometry_sha256=request["geometry_sha256"]))
    monkeypatch.setattr(hosted,"protocol_for_job",lambda *a:dict(protocol_sha256=request["protocol_sha256"],threshold_hz=25.))
    monkeypatch.setattr(hosted,"emit_progress",lambda *a:None)
    class Runner:
        def __init__(self,*a):
            self.plan=dict(repeats=[dict(seed=100+r) for r in range(10)])
            self.work=output/"native/sessions"/("a"*32)
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def _pair(self,seed):calls.append(("pair",seed))
        def run_stage(self,params,repeats,phase,thresholds):
            assert params==profile["parameters"] and self.class_gain_spec==profile["class_gain_spec"]
            assert repeats==list(range(10)) and phase=="all" and thresholds==[25.]
            calls.append(("stage",repeats))
            return dict(input_role=native.ROLE,zero_evidence_identity_sha256=native.EVIDENCE_IDENTITY,
                physical_identity=request["zero_physical_trial_identity"],readouts={"25.0":dict(native_controls_eligible=controls_pass)})
    monkeypatch.setattr(hosted,"StagedNativeRunner",Runner)
    if cache or not controls_pass:
        with pytest.raises(ValueError):hosted.run(code,output,deadline=float("inf"),package_sha256="6"*64)
        assert str(output/"stage_result.json") not in written
    else:
        result=hosted.run(code,output,deadline=float("inf"),package_sha256="6"*64)
        assert result["accepted"] is False and result["recommended"] is None
        assert len([v for name,v in calls if name=="pair"])==10
        assert written[str(output/"source_identity.json")]["finalist_profile"]==profile


@pytest.mark.parametrize("shared",[False,True])
def test_timeout_control_valid_raw_choices_undefined_DT_J(shared):
    target=make_target("4class" if shared else "3class")
    image=endpoints(target,10,correct=True,shared=shared);control=deepcopy(image)
    for row in control:row.update(choice=-1,tie=False,timeout=True,L_s=None,gap_hz=None)
    report=score.score_pair(target,image,control,.3)
    assert report["zero_sensory_DATA"]["complete_coverage"] is True
    assert report["zero_sensory_DATA"]["metrics"]["timeout_fraction"]==1.
    assert report["control_DT_undefined"] and report["control_J_undefined"] and not report["J_comparison_defined"]
    assert report["aggregate_image_minus_control"]["J"] is None
    assert report["paired_metric_deltas"]["J"]["mean"] is None and report["paired_metric_deltas"]["J"]["defined_repeat_count"]==0
    assert report["actual_control_stream_bank_size"]==(20 if shared else 200)
    assert report["scheduled_image_paths"]==len(control)>report["actual_control_stream_bank_size"]
    assert report["schedule_labels_are_independent_blank_images"] is False and report["accepted"] is False


def test_finite_J_only_when_actual_unique_DT_exists_and_partial_repeat_not_imputed():
    target=make_target("3class");image=endpoints(target,10,correct=True);control=deepcopy(image)
    report=score.score_pair(target,image,control,.3)
    assert report["J_comparison_defined"] and report["aggregate_image_minus_control"]["J"]==0.
    assert report["paired_metric_deltas"]["J"]["SEM"]==0.
    for row in control:
        if row["repeat"]==0:row.update(choice=-1,tie=True,timeout=False,L_s=None,gap_hz=None)
    report=score.score_pair(target,image,control,.3)
    assert report["J_comparison_defined"]
    assert report["paired_metric_deltas"]["J"]["defined_repeat_count"]==9
    assert report["paired_metric_deltas"]["J"]["mean"] is None
    assert report["zero_sensory_DATA"]["metrics"]["tie_fraction"]==.1


@pytest.mark.parametrize("change",["seed","slot","missing","duplicate","repeat_stream"])
def test_score_pair_rejects_unpaired_or_fabricated_streams(change):
    target=make_target("3class");image=endpoints(target,10,correct=True);control=deepcopy(image)
    if change=="seed":control[0]["native_seed"]+=1
    elif change=="slot":control[0]["slot"]+=1
    elif change=="missing":control.pop()
    elif change=="duplicate":control[-1]=deepcopy(control[-2])
    else:
        for row in image+control:row["native_seed"]=100
    with pytest.raises(ValueError):score.score_pair(target,image,control,.3)


def bank_fixture(monkeypatch):
    memory,auth=make_stage(monkeypatch)
    result,lock=frozen((memory,auth));lock_pin=result["final_lock"]
    monkeypatch.setattr(score,"checked",memory.read);monkeypatch.setattr(score,"_load",memory.load)
    monkeypatch.setattr(score,"write_new",memory.write)
    monkeypatch.setattr(score,"pin",lambda path:memory.load(str(path))[0])
    review=memory.put("method_review",{})
    monkeypatch.setattr(score,"method_review",lambda:review)
    for path in (score.__file__,native.__file__,score.final.__file__):memory.put(str(path),{"RAM_source_fixture":True})
    envelope=score._envelope(lock_pin,lock,review);request_pin=memory.put("zero_request",envelope)
    monkeypatch.setattr(score,"read_request",lambda value:(request_pin,envelope,lock_pin,lock,auth["target"],{}))
    body=envelope["native_request"];profile=score.final_contract.portable_profiles(lock["trial_profiles"])["finalist"]
    inventory=memory.put("zero_inventory",dict(backup_complete=True,status="backed_up",session_status="COMPLETE",ref="fixture/zero",version_number=1))
    deployment_path=Path("C:/RAM_zero/deployment.json")
    deployment=memory.put(deployment_path,dict(request=body,request_content_sha256=score.digest(body),status="exact_private_v1",
        job=dict(kernel_slug="fixture/zero"),submission=dict(version_number=1),package_sha256="6"*64,source_fingerprint="fixture_pinned_source"))
    memory.put(deployment_path.with_name("official_start_attestation.json"),dict(ref="fixture/zero",version_number=1,is_private=True,
        machine_shape="NvidiaTeslaT4",source_fingerprint="fixture_pinned_source"))
    identity=dict(schema="filtered_wang_native_identity_v1",executor_schema=native.BINDING_SCHEMA,task=lock["task"],phase="all",full_images=len(auth["target"]["image_ids"]),
        request_sha256=score.digest(body),package_sha256="6"*64,finalist_profile=profile,**{name:body[name] for name in native.FIELDS},**native.flags())
    validation=memory.put("zero_validation",dict(schema=native.VALIDATION_SCHEMA,trial="zero-sensory-DATA",physical_trial_identity=body["zero_physical_trial_identity"],
        source_identity=identity,inventory=inventory,intrinsic_parameters=profile["parameters"],class_gain_spec=profile["class_gain_spec"],
        all_DATA_sensory_evidence_and_runtime_rates_zero=True,nominal_controls_and_original_anchors_preserved=True,fresh_technical_replay_passed=True,
        verified_DATA_proofs=270,verified_nominal_control_proofs=20,synthetic=False,fantasy=False,
        **dict.fromkeys(score.final.CONTROL_FLAGS,True),**{name:body[name] for name in native.FIELDS},**native.flags()))
    rows=endpoints(auth["target"],10,correct=True)
    for row in rows:row.update(choice=-1,tie=False,timeout=True,L_s=None,gap_hz=None)
    record=dict(id="zero-sensory-DATA",task=lock["task"],repeat_ids=native.REPEATS,intrinsic_parameters=profile["parameters"],class_gain_spec=profile["class_gain_spec"],
        physical_trial_identity=body["zero_physical_trial_identity"],filtered_target_sha256=lock["target_sha256"],geometry_sha256="a"*64,protocol_sha256="b"*64,
        input_role=native.ROLE,native_controls_eligible=True,native_validation=validation,native_validation_sha256=validation["sha256"],endpoints=memory.put("zero_endpoints",rows))
    source=memory.put(str(ROOT/"tools/zero_sensory_wang_gpu.py"),dict(RAM_source_fixture=True))
    monkeypatch.setattr(score.final.strict.bridge_advance,"_cost",lambda bank,inv:memory.read(bank["cost_ledger"]))
    bank=dict(schema=native.BANK_SCHEMA,status="independently_verified_native_bank",final_lock=lock_pin,final_identity_sha256=lock["final_identity_sha256"],
        no_image_protocol=dict(sha256=native.PROTOCOL_SHA256),independent_method_review=review,raw_human_outcomes_used=False,source=source,
        zero_sensory_request=request_pin,deployment=deployment,inventory=inventory,source_identity=identity,records=[record],
        cost_ledger=memory.put("cost",dict(native_device_seconds=500.)),**native.flags())
    return memory,lock_pin,bank


def test_bank_all_timeouts_is_measured_control_not_technical_failure(monkeypatch):
    memory,lock,bank=bank_fixture(monkeypatch)
    verified=score.verify_control_bank(memory.put("bank",bank),lock)
    assert len(verified["rows"])==5400 and all(row["timeout"] for row in verified["rows"])
    assert verified["record"]["native_controls_eligible"] is True


@pytest.mark.parametrize("change",["target","clock","parameters","native_control","missing_repeat","technical_evidence","proof_count","source_attestation"])
def test_bank_failclosed_immutable_identity_and_full_controls(monkeypatch,change):
    memory,lock,bank=bank_fixture(monkeypatch);record=bank["records"][0]
    if change=="target":record["filtered_target_sha256"]="9"*64
    elif change=="clock":bank["source_identity"]["fixed_clock_sha256"]="9"*64
    elif change=="parameters":record["intrinsic_parameters"]=SynapticCircuit().to_dict()
    elif change=="native_control":record["native_controls_eligible"]=False
    elif change=="missing_repeat":record["repeat_ids"]=list(range(9))
    elif change=="source_attestation":
        path=Path(bank["deployment"]["path"]).with_name("official_start_attestation.json")
        value=memory.load(path)[1];value["source_fingerprint"]="another_source";memory.put(path,value)
    else:
        value=memory.read(record["native_validation"])
        value["all_DATA_sensory_evidence_and_runtime_rates_zero" if change=="technical_evidence" else "verified_nominal_control_proofs"]=False if change=="technical_evidence" else 19
        record["native_validation"]=memory.put("changed_validation",value);record["native_validation_sha256"]=record["native_validation"]["sha256"]
    with pytest.raises(ValueError):score.verify_control_bank(memory.put("bad_bank",bank),lock)


@pytest.mark.parametrize("missing_control",[False,True])
def test_collector_mock_full_R10_zero_input_route_and_callback_restoration(monkeypatch,missing_control):
    """No raw CUDA claim: stub the existing raw verifier, test new wiring."""
    from behavioral.research import final_wang_native as raw_api
    memory=Memory();request,profile=request_fixture();target=make_target("3class")
    plan=dict(repeats=[dict(seed=100+r,batches=[[]]*27) for r in range(10)])
    lock=memory.put("final_lock",{});protocol=dict(path="protocol",sha256=native.PROTOCOL_SHA256)
    envelope=memory.put("envelope",{});method=memory.put("method",{})
    ctx=dict(task="3class",request=request,profile=profile,final_lock=lock,next_request=envelope,
        final=dict(no_image_protocol=protocol),envelope=dict(independent_method_review=method))
    request["no_image_protocol_sha256"]=protocol["sha256"]
    sealed=dict(zero_sensory_request=envelope,request=request,request_content_sha256=visual.digest(request),
        package_sha256="7"*64,preflight=dict(path="preflight"),plan=memory.put("plan",plan),original_payload=dict(sha256="c"*64))
    ctx["base"]=dict(capsule=dict(sha256="c"*64));ctx["baseline"]=dict(requests=memory.put("baseline_requests",dict(preflight=sealed["preflight"])))
    ctx["final"]["paired_plan"]=sealed["plan"]
    deploy_path=Path("C:/RAM_collect/deployment.json");memory.put(deploy_path,sealed)
    memory.put(deploy_path.with_name("local_preparation.json"),dict(prepared_run=dict(path="prepared"),final_lock=lock,no_image_protocol=protocol))
    inventory=memory.put("inventory",{})
    binding=dict(schema=native.BINDING_SCHEMA,finalist_profile=profile,**{name:request[name] for name in native.FIELDS},**native.flags())
    extra=native.identity_extra(request,binding)
    identity=dict(schema="filtered_wang_native_identity_v1",task="3class",package_sha256="7"*64,
        request_sha256=sealed["request_content_sha256"],phase="all",full_images=540,**extra)
    physical=request["zero_physical_trial_identity"]
    archive=SimpleNamespace(verified={},files={})
    def member(name,value):
        receipt=memory.put(name,value);archive.verified[name]=name;archive.files[name]=dict(sha256=receipt["sha256"])
    member("wang_fit/source_identity.json",identity)
    member("wang_fit/native_stage_measurements.json",{"zero-sensory-DATA":dict(input_role=native.ROLE,zero_evidence_identity_sha256=native.EVIDENCE_IDENTITY)})
    member("wang_fit/stage_result.json",dict(identity=identity,accepted=False,recommended=None,status="native_stage_measured",input_role=native.ROLE,
        measurements_sha256=archive.files["wang_fit/native_stage_measurements.json"]["sha256"],trials=["zero-sensory-DATA"]))
    raws={}
    for repeat in range(10):
        prefix=f"wang_fit/native/trials/{physical}/repeat-{repeat:02d}/"
        for name,kind in [(f"batch-{i:04d}","data") for i in range(27)]+[(f"control-{i}","control") for i in range(2)]:
            if missing_control and repeat==9 and name=="control-1":continue
            proof,raw,spec=input_fixture(kind);proof["class_gain_spec"]=profile["class_gain_spec"]
            raw["class_log_gains"]=np.array(profile["class_gain_spec"]["class_log_gains"])
            raw["class_multipliers"]=np.array(profile["class_gain_spec"]["multipliers"])
            proof["activity"]="activity.npz";member(prefix+name+"/verified.json",proof)
            key=prefix+name+"/activity.npz";archive.verified[key]=key;raws[key]=raw
    uploaded={"tools/"+name:(ROOT/"tools"/name).read_bytes() for name in
        ("zero_sensory_wang_native.py","zero_sensory_wang_hosted_entry.py","intrinsic_filtered_wang_native.py","filtered_wang_native.py")}
    import json
    uploaded["adaptive_execution_binding.json"]=json.dumps(binding)
    rows=endpoints(target,10,correct=True)
    for row in rows:row.update(choice=-1,tie=False,timeout=True,L_s=None,gap_hz=None)
    calls=[];original=np.ones((540,30,3),dtype=np.float64)
    callbacks=SimpleNamespace(batch_identity=lambda *a,**k:"batch",trial_identity=lambda *a,**k:"trial")
    batch_before,trial_before=callbacks.batch_identity,callbacks.trial_identity
    audit=SimpleNamespace(gpu=callbacks,scan_identity=lambda *a:"physical",read_deployment=lambda s:dict(remote=dict(ref="fixture/zero",version=1)),
        complete_inventory=lambda *a:(archive,inventory),verified_uploaded_overlay=lambda *a:uploaded,
        archived_inputs=lambda *a:({},dict(geometry={}),plan,original,4.),verified_kinetic_sources=lambda *a:{},
        verify_rows=lambda *a:rows,verify_producer_summary=lambda *a:calls.append("summary"))
    scan_before=audit.scan_identity
    def seed_replay(archive,job,p,evidence,gain,overlay,**kw):
        assert evidence is original and kw["required_seeds"]==set(range(100,110));calls.append("original_anchors")
        return {}
    audit.sized=SimpleNamespace(audit_seed_replay=seed_replay)
    def verify_trial(archive,approvals,parameters,repeats,phase,thresholds,job,p,evidence,gain):
        assert not evidence.any() and evidence is not original and repeats==tuple(range(10))
        assert callbacks.batch_identity("anchor")==visual.gain_identity("batch",visual.zero_gain_spec(3),mode="anchor")
        assert callbacks.batch_identity("data")!=visual.gain_identity("batch",profile["class_gain_spec"],mode="data")
        calls.append("zero_DATA_raw_redecode")
        return physical,{25.:{}},{25.:dict(controls=[dict(eligible=True)]*10,outputs=[],streams={})}
    audit.verify_trial=verify_trial
    monkeypatch.setattr(gpu.adaptive,"modules",lambda b:(None,audit))
    monkeypatch.setattr(gpu.adaptive,"_check_collected_package",lambda *a:set())
    monkeypatch.setattr(gpu.adaptive,"load_file",lambda name:visual)
    monkeypatch.setattr(gpu,"verify_physics",lambda *a,**kw:None)
    monkeypatch.setattr(gpu,"context",lambda *a:ctx)
    monkeypatch.setattr(gpu,"checked",memory.read)
    monkeypatch.setattr(gpu,"read",lambda path:memory.load(str(path))[1])
    monkeypatch.setattr(gpu,"pin",lambda path:memory.load(str(path))[0])
    monkeypatch.setattr(gpu,"write_json_new",memory.write)
    monkeypatch.setattr(raw_api,"load_archive",lambda path:raws[str(path)])
    monkeypatch.setattr(Path,"mkdir",lambda *a,**k:None)
    monkeypatch.setattr(Path,"exists",lambda p:False if str(p).startswith("C:\\RAM_collect") else True)
    memory.put(gpu.__file__,dict(RAM_source_fixture=True))
    if missing_control:
        with pytest.raises(ValueError,match="both control"):gpu.collect(APPROVED,deploy_path,"inventory","C:/RAM_collect/review")
    else:
        bank=gpu.collect(APPROVED,deploy_path,"inventory","C:/RAM_collect/review")
        validation=memory.read(bank["records"][0]["native_validation"])
        assert validation["verified_DATA_proofs"]==270 and validation["verified_nominal_control_proofs"]==20
        assert len(memory.read(bank["records"][0]["endpoints"]))==5400
        assert memory.read(bank["cost_ledger"])["native_device_seconds"]==580.
        assert bank["accepted"] is False
    assert callbacks.batch_identity is batch_before and callbacks.trial_identity is trial_before and audit.scan_identity is scan_before
    assert calls==["original_anchors","zero_DATA_raw_redecode","summary"]


@pytest.mark.parametrize("change",[None,"graph","worker","runner","input_override","nominal_helper","capsule","qualifying_R3_physics"])
def test_exact_approved_physics_with_only_declared_zero_input_overlay(monkeypatch,change):
    """Self-consistent modified source packages must still fail admission."""
    from tools import deploy_wang_accuracy_dt as deployment
    memory=Memory()
    source_doc=memory.put("R3deployment",dict(original_payload=dict(sha256="c"*64)))
    source_bank=memory.put("R3bank",dict(deployment=source_doc))
    ctx=dict(final=dict(qualifying_R3_bank=source_bank),base=dict(capsule=dict(sha256="c"*64)))
    visual_sources=gpu.expected_sources(APPROVED,zero_DATA=False)
    uploaded={name:(APPROVED/name).read_bytes() for name in deployment.NATIVE_FILES}
    uploaded.update(gpu.expected_sources(APPROVED,zero_DATA=True))
    helpers=("filtered_wang_native.py","intrinsic_filtered_wang_native.py","adaptive_filtered_wang_hosted_entry.py",
        "zero_sensory_wang_native.py","zero_sensory_wang_hosted_entry.py")
    uploaded.update({"tools/"+name:(ROOT/"tools"/name).read_bytes() for name in helpers})
    uploaded["tools/accuracy_dt_wang_hosted_entry.py"]=b"from tools.zero_sensory_wang_hosted_entry import run\n"
    uploaded.update(dict.fromkeys(("base_job.json","paired_plan.json","accuracy_dt_native_request.json","adaptive_execution_binding.json"),b"{}"))
    audit=SimpleNamespace(verified_uploaded_overlay=lambda doc:visual_sources)
    monkeypatch.setattr(gpu,"checked",memory.read)
    monkeypatch.setattr(gpu.adaptive,"modules",lambda base:(deployment,audit))
    if change=="capsule":ctx["base"]["capsule"]["sha256"]="d"*64
    elif change=="qualifying_R3_physics":visual_sources["decision/config.py"]+=b"\n# changed prior source"
    elif change=="input_override":uploaded["decision/inputs.py"]=b"# unapproved sensory source"
    elif change is not None:
        name={"graph":"decision/synaptic_precision_graph.py","worker":"tools/final_wang_kaggle_gpu.py",
            "runner":"tools/staged_wang_native_runner.py","nominal_helper":"tools/filtered_wang_native.py"}[change]
        uploaded[name]+=b"\n# self-consistent but undeclared change"
    if change is None:
        result=gpu.verify_physics(ctx,audit,APPROVED,uploaded=uploaded)
        assert result==gpu.adaptive.physics_hashes(gpu.expected_sources(APPROVED,zero_DATA=True))
    else:
        with pytest.raises(ValueError):gpu.verify_physics(ctx,audit,APPROVED,uploaded=uploaded)

