"""Exploratory-only transport/identity mocks; no plan, packet, API or GPU run."""
import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import types

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
APPROVED = ROOT.parent/"Multichoice_goal38_approved_c119e37"


def load(name):
    path=ROOT/"tools"/name
    spec=importlib.util.spec_from_file_location("test_exploratory_"+path.stem,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


GPU=load("exploratory_filtered_wang_gpu.py")
NATIVE=load("exploratory_filtered_wang_native.py")
SUPPORT=load("filtered_wang_native.py")
from decision.synaptic_precision import SynapticCircuit


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding="utf-8")
    return GPU.pin(path)


def circuit(**kw):
    return SynapticCircuit(**kw).to_dict()


def request(repeats=(0,),points=1):
    spec=SUPPORT.gain_spec([0.,.05],3)
    params=[circuit(),circuit(excitatory_tau_ms=21.),circuit(inhibitory_tau_ms=11.),circuit(w_plus=1.7),circuit(inhibition_scale=1.1)]
    return dict(schema=NATIVE.REQUEST_SCHEMA,task="3class",phase="all",trials=[dict(id="reference-working-head" if i==0 else "probe"+str(i),
        parameters=p,class_gain_spec=spec,repeat_ids=list(repeats),threshold_hz=25.,thresholds_hz=[25.]) for i,p in enumerate(params[:points+1])],**NATIVE.flags())


@pytest.mark.parametrize("repeats",[(0,),(0,1,2)])
@pytest.mark.parametrize("points",[1,2,4])
def test_explicit_exploratory_primary_block_keeps_actual_working_head(repeats,points):
    q=request(repeats,points)
    assert NATIVE.validate_trials(q,circuit(),q["trials"][0]["class_gain_spec"])==list(repeats)
    assert q["head_noninferiority_qualified"] is False


@pytest.mark.parametrize("key,value",[("mode","qualified_R3_selected_bridge"),("head_noninferiority_qualified",True),("admitted_for_exploration_only",False),
    ("qualified_for_intrinsic_search",True),("bridge_stage_qualified",True),("accepted",True),("final_fit_accepted",True),("final_identity_locked",True)])
def test_exploration_cannot_claim_qualified_status(key,value):
    q=request();q[key]=value
    with pytest.raises(ValueError,match="relabeled"):
        NATIVE.validate_trials(q,circuit(),q["trials"][0]["class_gain_spec"])


@pytest.mark.parametrize("mutate",[
    lambda q:q.update(task="4class"),
    lambda q:q.update(schema="filtered_wang_intrinsic_native_requests_v1"),
    lambda q:q["trials"][0].update(id="reference-selected-head"),
    lambda q:q["trials"][1].update(class_gain_spec=SUPPORT.gain_spec([.05,0.],3)),
    lambda q:q["trials"][1].update(parameters=circuit(tau_nmda_ms=110.)),
    lambda q:q["trials"][1]["parameters"].update(w_plus=1.9),
    lambda q:q["trials"][1].update(repeat_ids=[0,1,2]),
    lambda q:q["trials"][1].update(thresholds_hz=[26.]),
    lambda q:q["trials"][1].update(parameters=circuit()),
])
def test_head_circuit_readout_and_schema_cannot_drift(mutate):
    q=request();mutate(q)
    with pytest.raises(ValueError):NATIVE.validate_trials(q,circuit(),q["trials"][0]["class_gain_spec"])


def test_sealed_strict_mode_still_rejects_exploratory_request():
    strict=load("intrinsic_filtered_wang_native.py");q=request()
    with pytest.raises(ValueError):strict.validate_trials(q,circuit(),q["trials"][0]["class_gain_spec"],NATIVE.MODE)


def binding(q):
    q.update({key:key for key in GPU.FIELDS})
    return dict(schema=NATIVE.BINDING_SCHEMA,**{key:q[key] for key in GPU.FIELDS},working_reference_repeat_ids=[0,1,2],
        reference_working_physical_trial_identity="unit_physical",**NATIVE.flags())


@pytest.mark.parametrize("field",list(GPU.FIELDS)+["working_reference_repeat_ids"])
def test_identity_binds_actual_reference_registration_and_r3_ancestry(field):
    q=request();b=binding(q);b[field]=[0] if field.endswith("repeat_ids") else "different"
    with pytest.raises(ValueError):NATIVE.identity_extra(q,b)


def test_package_and_collector_reuse_sealed_physics_without_qualification_coercion():
    _,source=GPU.prepare_function();_,collector=GPU.collector_function()
    assert 'support.worker_overlay(' in source and 'support.staged_overlay(' in source
    assert 'from tools.exploratory_filtered_wang_hosted_entry import run' in source
    assert 'working_reference=ctx["working_reference"]' in source
    assert 'schema=native.BINDING_SCHEMA' in source
    assert 'reference_record[\'physical_trial_identity\']' in collector
    assert "baseline['physical_trial_identity']" not in collector
    assert 'zero_spec if mode == "anchor" else current_spec' in collector
    assert 'baseline_working_replay_passed=zero_passed' in collector
    assert 'baseline_selected_replay_passed' not in collector
    assert 'reused_native_device_seconds' in collector
    worker=(APPROVED/"tools/final_wang_kaggle_gpu.py").read_text()
    diagnostic=GPU.adaptive.telemetry_overlay(SUPPORT.worker_overlay(worker))
    assert diagnostic.replace(GPU.adaptive.TELEMETRY,"")==SUPPORT.worker_overlay(worker)
    assert 'zero_gain_spec(int(self.task[0])) if mode == "anchor"' in SUPPORT.worker_overlay(worker)


def test_working_authentication_uses_only_new_readonly_contract(tmp_path,monkeypatch):
    method=tmp_path/"exploratory_intrinsic_wang.py";method.write_text("# unit-only fixture\n")
    reference=put(tmp_path/"mock_reference.json",dict(source_pins=[GPU.pin(method)]))
    history=put(tmp_path/"mock_history.json",dict(unit_fixture=True))
    monkeypatch.setattr(GPU,"HERE",tmp_path)
    calls=[]
    def run(args,**kw):
        calls.append((args,kw))
        return types.SimpleNamespace(returncode=0,stdout=json.dumps(dict(working_reference_sha256=reference["sha256"])),stderr="")
    monkeypatch.setattr(GPU.subprocess,"run",run)
    GPU.working_intake(reference,history)
    args,kw=calls[0]
    assert args[1:3]==["-B","-c"] and 'from tools import exploratory_intrinsic_wang' in args[3]
    assert 'a._read_lock' in args[3] and 'a._history' in args[3] and 'advance_intrinsic_filtered_wang' not in args[3]
    assert args[-2:]==[reference["path"],history["path"]] and kw["timeout"]<=60 and kw["env"]["OMP_NUM_THREADS"]=="1"


@pytest.fixture
def reference_case(tmp_path,monkeypatch):
    monkeypatch.setattr(GPU,"working_intake",lambda *a,**k:None) # isolate local structural gates only
    spec=SUPPORT.gain_spec([0.,.05],3);rows=[dict(index=i,repeat=r) for r in range(3) for i in range(540)]
    endpoints=put(tmp_path/"mock_endpoints.json",rows);r0=put(tmp_path/"mock_R0.json",rows[:540])
    original=put(tmp_path/"mock_original_bank.json",dict(unit_fixture=True))
    identity=dict(unit_fixture=True)
    inventory=put(tmp_path/"mock_inventory.json",dict(unit_fixture=True))
    validation=put(tmp_path/"mock_validation.json",dict(schema="filtered_wang_trial_native_validation_v1",baseline_replay_passed=True,
        **dict.fromkeys(GPU.FLAGS,True),synthetic=False,fantasy=False,physical_trial_identity="unit_physical",source_identity=identity,inventory=inventory))
    record=dict(id="actual-working-fixture",task="3class",repeat_ids=[0,1,2],native_controls_eligible=True,class_gain_spec=spec,
        intrinsic_parameters=circuit(),physical_trial_identity="unit_physical",endpoints=endpoints,native_validation=validation,native_validation_sha256=validation["sha256"])
    parent=put(tmp_path/"mock_parent_bank.json",dict(schema="filtered_wang_verified_class_gain_bank_v1",status="independently_verified_native_bank",
        baseline_replay_passed=True,raw_human_outcomes_used=False,baseline_bank=original,source=GPU.pin(ROOT/"tools/adaptive_filtered_wang_gpu.py"),
        source_identity=identity,inventory=inventory,records=[record]))
    failed=put(tmp_path/"preserved_failed_strict_review.json",dict(bridge_stage_qualified=False,paired_uncertainty_review_passed=False))
    no_lock=put(tmp_path/"preserved_no_lock.json",dict(status="additional_actual_confirmation_required",bridge_lock=None))
    method=put(tmp_path/"mock_method_review.json",dict(unit_fixture=True));independent=put(tmp_path/"mock_actual_review.json",dict(unit_fixture=True))
    registration=put(tmp_path/"mock_prospective_registration.json",dict(schema="registered_exploratory_verified_R3_fixed_head_v1",accepted=False,
        new_neural_evaluations_at_registration=0,old_failed_qualification=failed,old_no_lock_result=no_lock,method_review=method,actual_independent_review=independent,
        working_reference=dict(native_bank=parent,class_gain_spec=spec)))
    monkeypatch.setattr(GPU,"REGISTERED",registration["sha256"])
    reference=dict(schema="filtered_wang_exploratory_working_reference_v1",task="3class",working_reference_repeat_ids=[0,1,2],
        final_fit_accepted=False,exploratory_registration=registration,old_failed_qualification=failed,old_no_lock_result=no_lock,
        method_review=method,actual_independent_review=independent,working_reference_bank=parent,original_baseline_bank=original,
        working_native_record_id=record["id"],working_class_gain_spec=spec,base_bridge_sha256="mapping",
        working_head_sha256=SUPPORT.digest(dict(base_bridge_sha256="mapping",class_gain_spec=spec)),
        current_intrinsic_parameters=circuit(),working_physical_trial_identity="unit_physical",working_R3_endpoints=endpoints,
        working_native_validation=validation,working_R0_endpoints=r0,**NATIVE.flags())
    return tmp_path,reference,record


def test_structural_working_reference_remains_unqualified(reference_case):
    path,reference,record=reference_case
    assert GPU.working_reference(put(path/"mock_working_reference.json",reference))[2]==record
    assert reference["head_noninferiority_qualified"] is False


@pytest.mark.parametrize("field,value",[("head_noninferiority_qualified",True),("admitted_for_exploration_only",False),
    ("mode","qualified_R3_selected_bridge"),("qualified_for_intrinsic_search",True),("working_reference_repeat_ids",[0])])
def test_working_freeze_cannot_gain_scientific_qualification(reference_case,field,value):
    path,reference,_=reference_case;reference[field]=value
    with pytest.raises(ValueError):GPU.working_reference(put(path/"mock_working_reference.json",reference))


def test_old_failed_screen_cannot_be_rewritten_as_passed(reference_case):
    path,reference,_=reference_case
    failed=GPU.checked(reference["old_failed_qualification"]);failed["bridge_stage_qualified"]=True
    reference["old_failed_qualification"]=put(path/"old_but_changed.json",failed)
    registration=GPU.checked(reference["exploratory_registration"]);registration["old_failed_qualification"]=reference["old_failed_qualification"]
    reference["exploratory_registration"]=put(path/"changed_registration.json",registration)
    # Even a locally pinned alternate registration is forbidden in production.
    with pytest.raises(ValueError,match="exact prospective"):
        GPU.working_reference(put(path/"mock_working_reference.json",reference))


def test_working_baseline_replay_compares_every_requested_actual_repeat(reference_case):
    _,reference,_=reference_case;rows=GPU.checked(reference["working_R3_endpoints"])
    assert GPU.reference_endpoints_match(rows,reference,[0,1,2])
    changed=deepcopy(rows);changed[-1]["index"]=999
    assert not GPU.reference_endpoints_match(changed,reference,[0,1,2])


def test_unregistered_cache_parent_rejects_without_archive_or_remote_access(reference_case):
    path,reference,_=reference_case;parent=reference["working_reference_bank"]
    ctx=dict(working_reference_bank=parent,working_reference=put(path/"mock_working_reference.json",reference),reference=reference)
    wrong=put(path/"wrong_bank.json",dict(schema=NATIVE.BANK_SCHEMA,**{**NATIVE.flags(),"head_noninferiority_qualified":True}))
    with pytest.raises(ValueError):GPU.select_cache(ctx,"hmohammadi03",[wrong["path"]],{},None,SUPPORT)


def test_all_isolated_accounts_and_frozen_sources_remain_available():
    assert len(GPU.ACCOUNTS)==7 and GPU.adaptive.account_identity("yasharrshahir")["profile"]=="personal"
    assert all(GPU.sha(ROOT/"tools"/name)==expected for name,expected in GPU.SEALED.items())


def test_exact_prospective_registration_preserves_failed_strict_screen():
    path=ROOT/"research/K3_EXPLORATORY_INTRINSIC_REGISTRATION_20261118.json"
    assert GPU.sha(path)==GPU.REGISTERED
    registration=GPU.read(path)
    assert registration["working_reference"]["head_is_noninferiority_qualified"] is False
    assert registration["old_screen_result_preserved"]["bridge_stage_qualified"] is False
    assert registration["new_neural_evaluations_at_registration"]==0


@pytest.fixture
def cache_case(tmp_path):
    fixture_path=ROOT/"tests/test_adaptive_filtered_wang_gpu.py"
    s=importlib.util.spec_from_file_location("sealed_physical_cache_fixture",fixture_path)
    fixture=importlib.util.module_from_spec(s);s.loader.exec_module(fixture)
    ctx,_,bank,archive,audit,overlay,old_physical=fixture.cache_case.__wrapped__(tmp_path)
    from behavioral.research.wang_accuracy_dt_stage import activity_identity
    spec=SUPPORT.gain_spec([0.,.05],3)
    q=request();q.update({key:key for key in GPU.adaptive.NATIVE_FIELDS-{"trials","schema"}})
    q.update(task="3class",phase="all",scope="filtered_DT3_C1_full_cohort_fit",filtered_target_sha256="3"*64,
             base_bridge_sha256="4"*64,baseline_bank_sha256="5"*64,**{key:key for key in GPU.FIELDS})
    q["exploratory_registration_sha256"]=GPU.REGISTERED
    plan=GPU.checked(ctx["baseline"]["paired_plan"])
    physical=SUPPORT.gain_identity(activity_identity(circuit(),ctx["base"]["geometry"],ctx["base"]["native_protocol"],plan["phase_manifest_sha256"]),spec)
    archive.verified={k.replace(old_physical,physical):v for k,v in archive.verified.items()}
    archive.files={k.replace(old_physical,physical):v for k,v in archive.files.items()}
    bank["records"][0].update(class_gain_spec=spec,intrinsic_parameters=circuit(),physical_trial_identity=physical)
    doc=GPU.checked(bank["deployment"])
    doc["request"]={k:v for k,v in q.items() if k in GPU.adaptive.NATIVE_FIELDS}
    doc["request"].update(schema="wang_accuracy_dt_native_requests_v1",scope="prior_display_scope")
    bank["deployment"]=put(Path(bank["deployment"]["path"]),doc)
    parent=put(tmp_path/"mock_actual_working_parent.json",bank)
    ctx.update(request=q,working_reference_bank=parent,working_reference=dict(sha256="working-reference"),
               reference=dict(working_head_sha256=q["working_head_sha256"]),history_document=dict(rounds=[]))
    return ctx,parent,bank,archive,audit,overlay,physical


def test_working_r0_cache_uses_exact_physical_prefix_and_new_registration(cache_case):
    ctx,parent,_,_,audit,overlay,physical=cache_case
    manifest,_=GPU.select_cache(ctx,"hmohammadi03",[parent["path"]],GPU.adaptive.physics_hashes(overlay),audit,SUPPORT)
    assert set(manifest["physical_prefixes"])=={physical}
    assert manifest["working_head_sha256"]==ctx["request"]["working_head_sha256"]
    assert manifest["exploratory_registration_sha256"]==GPU.REGISTERED
    assert manifest["head_noninferiority_qualified"] is False
    names={f["name"] for f in manifest["parents"][0]["files"]}
    assert any("control-0/verified.json" in n for n in names)
    assert any("runtime_arguments.readback.npz" in n for n in names)
    assert any(n.startswith("native/sessions/") for n in names)


@pytest.mark.parametrize("field",["filtered_target_sha256","filtered_target_file_sha256","base_bridge_sha256",
                                  "base_evidence_sha256","baseline_bank_sha256","registration","paired_plan_sha256"])
def test_display_scope_exception_never_relaxes_input_target_or_plan(cache_case,field):
    ctx,parent,bank,_,audit,overlay,_=cache_case
    doc=GPU.checked(bank["deployment"]);doc["request"][field]="different"
    bank["deployment"]=put(Path(bank["deployment"]["path"]),doc)
    parent=put(Path(parent["path"]),bank);ctx["working_reference_bank"]=parent
    with pytest.raises(ValueError,match="target, evidence, source plan or protocol"):
        GPU.select_cache(ctx,"hmohammadi03",[parent["path"]],GPU.adaptive.physics_hashes(overlay),audit,SUPPORT)


def test_new_owner_gets_no_private_working_parent_cache(cache_case):
    ctx,parent,_,_,audit,overlay,_=cache_case
    manifest,_=GPU.select_cache(ctx,"barekati77",[parent["path"]],GPU.adaptive.physics_hashes(overlay),audit,SUPPORT)
    assert manifest["parents"]==[] and manifest["physical_prefixes"]=={}


@pytest.mark.parametrize("repeats",[(0,),(0,1,2)])
def test_hosted_orchestration_runs_fresh_zero_anchors_before_working_head_data(tmp_path,repeats):
    q=request(repeats,4);b=binding(q);code=tmp_path/"mock_code";output=tmp_path/"mock_output"
    put(code/"base_job.json",dict(tasks=["3class"]))
    q["paired_plan_sha256"]=put(code/"paired_plan.json",dict(unit_fixture=True))["sha256"]
    b.update(task="3class",version_number=1,ref="hmohammadi03/mock-exploration",current_intrinsic_parameters=circuit(),
        working_class_gain_spec=q["trials"][0]["class_gain_spec"],cache_manifest_sha256=None,cached_data_batches=0,
        native_request_sha256=put(code/"accuracy_dt_native_request.json",q)["sha256"])
    put(code/"adaptive_execution_binding.json",b)
    events=[]
    class Runner:
        def __init__(self,code,root,deadline):
            events.append("one_runner")
            self.work=root/"sessions"/("0"*32)
            self.plan=dict(repeats=[dict(seed=10+i) for i in range(3)])
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def _pair(self,seed):
            events.append(("gate",seed));put(self.work/str(seed)/"replay/approved.json",dict(seed=seed,unit_fixture=True))
        def run_stage(self,parameters,repeat_ids,phase,thresholds):
            events.append(("data",parameters,self.class_gain_spec,list(repeat_ids)))
            return dict(readouts={"25.0":dict(native_controls_eligible=True)})
    source=(ROOT/"tools/exploratory_filtered_wang_hosted_entry.py").read_text()
    fn=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="run")
    namespace=dict(Path=Path,time=types.SimpleNamespace(monotonic=lambda:0),read=GPU.read,sha=GPU.sha,write=put,
        require=GPU.require,validate_gain_spec=SUPPORT.validate_gain_spec,BINDING_SCHEMA=NATIVE.BINDING_SCHEMA,
        flags=NATIVE.flags,identity_extra=NATIVE.identity_extra,validate_trials=NATIVE.validate_trials,
        native_geometry=lambda *a:dict(geometry_sha256="geometry"),protocol_for_job=lambda *a:dict(protocol_sha256="protocol",threshold_hz=25.),
        StagedNativeRunner=Runner,emit_progress=lambda *a:None)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),"mock_exploratory_entry","exec"),namespace)
    result=namespace["run"](code,output,deadline=1000,package_sha256="package")
    assert result["accepted"] is False and result["recommended"] is None and result["head_noninferiority_qualified"] is False
    assert events[:1+len(repeats)]==["one_runner"]+[("gate",10+i) for i in repeats]
    data=[e for e in events if isinstance(e,tuple) and e[0]=="data"]
    assert len(data)==5 and all(e[2]==q["trials"][0]["class_gain_spec"] and e[3]==list(repeats) for e in data)
    actual=GPU.read(output/"source_identity.json")
    assert actual["mode"]==NATIVE.MODE and actual["head_noninferiority_qualified"] is False
    assert len(GPU.read(output/"fresh_technical_gate_receipt.json")["sessions"])==len(repeats)


def test_planner_request_constructor_matches_new_executor_contract_only(tmp_path):
    parent={k:k for k in GPU.adaptive.NATIVE_FIELDS-{"trials","schema"}}
    parent.update(task="3class",phase="all",scope="old_display_scope")
    doc=put(tmp_path/"mock_parent.json",dict(request=parent));bank=put(tmp_path/"mock_bank.json",dict(deployment=doc))
    ref=dict(task="3class",working_reference_bank=bank,current_intrinsic_parameters=circuit(),working_class_gain_spec=SUPPORT.gain_spec([0.,.05],3),
        working_head_sha256="head",target_sha256="target",parameter_registry={},exploratory_registration=dict(sha256=GPU.REGISTERED))
    p=put(tmp_path/"mock_constructor_input.json",ref)
    script=("import json,sys; from tools import exploratory_intrinsic_wang as a; "
            "l=json.load(open(sys.argv[1])); c={k:v for k,v in l['current_intrinsic_parameters'].items() if k not in a.core.DERIVED}; "
            "c.update(class_log_gain_v1=0.,class_log_gain_v2=.05); r=a.local.parameter_registry('3class','intrinsic',center=c); "
            "print(json.dumps(a._request({'path':sys.argv[1],'sha256':'workingref'},l,r,[[.1,0,0,0]],[0],kind='contract_only',diagnostics={})))")
    result=subprocess.run([sys.executable,"-B","-c",script,p["path"]],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stderr
    envelope=json.loads(result.stdout);q=envelope["native_request"]
    assert set(q)==GPU.NATIVE_FIELDS and q["scope"]=="filtered_DT3_C1_full_cohort_fit"
    assert envelope["schema"]=="filtered_wang_exploratory_next_native_request_v1"
    assert NATIVE.validate_trials(q,circuit(),ref["working_class_gain_spec"])==[0]
    assert not list(tmp_path.rglob("fit.ipynb"))
