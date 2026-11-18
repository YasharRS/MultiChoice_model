"""CPU/RAM-only production input routing; no native outcomes are simulated."""
import ast
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import sys,importlib.util
REPO=Path(r"C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart")
if str(REPO) not in sys.path:sys.path.insert(0,str(REPO))
source=Path(__file__).with_name("shared_W0_CupPear_wang_native.py")
spec=importlib.util.spec_from_file_location("tools.shared_W0_CupPear_wang_native",source)
native=importlib.util.module_from_spec(spec);sys.modules[spec.name]=native;spec.loader.exec_module(native)
from tools import filtered_wang_native as classes
from tools.final_wang_kaggle_gpu import native_config
from behavioral.research import roshan_native_protocol as short
from behavioral.research.intrinsic_plan import control_evidence
from bridge.schedule import construct_schedule
from decision.synaptic_precision import SynapticCircuit

APPROVED = REPO.parent/"Multichoice_goal38_approved_c119e37"


def json_request(identity):
    return dict(schema=native.REQUEST_SCHEMA,task="4class",mode=native.MODE,accepted=False,repeat_ids=[0],
        roles=list(native.ROLES),input_identity=identity,input_identity_sha256=native.digest(identity),
        paired_plan_sha256=identity["paired_plan"],geometry_sha256=identity["geometry"]["geometry_sha256"],
        protocol_sha256=identity["native_protocol"]["protocol_sha256"],registration_sha256="c"*64,
        ref="cpu-fixture/rank-one",version_number=1)


@pytest.fixture
def fixture(monkeypatch):
    original=np.arange(720*30*4,dtype=np.float64).reshape(720,30,4)/10000.
    candidate=original.copy();candidate[:,:,2]*=1.01;candidate[:,:,3]*=.99
    gain=283.06957658674565
    buffer=BytesIO();np.savez_compressed(buffer,index=np.arange(720,dtype=np.int64),input_evidence=original,gain_hz=np.asarray(gain))
    technical=buffer.getvalue();buffer=BytesIO();np.save(buffer,candidate,allow_pickle=False);candidate_file=buffer.getvalue()
    monkeypatch.setitem(native.FIXED,"original_technical_evidence",native._sha(technical))
    params=SynapticCircuit(nmda_conductance_scale=.8705756446119527,tau_nmda_ms=115.).to_dict()
    geometry=dict(schema="sized_wang_native_geometry_v1",task="4class",total_neurons=4000,center=params)
    geometry["geometry_sha256"]=native.digest(geometry)
    protocol=short.make_protocol(threshold_hz=25.,positive_control="preferred_240_hz_rivals_40_hz")
    plan=dict(phase_manifest_sha256="a"*64,repeats=[dict(repeat=0,seed=2026110201,batches=[[dict(index=i*20+j) for j in range(20)] for i in range(36)])])
    identity=dict(schema="prospective_shared_W0_CupPear_rank_one_native_input_identity_v1",task="4class",**native.FIXED,**native.SUPERVISION,
        direction="d"*64,candidate_head="e"*64,candidate_evidence=native._sha(candidate_file),
        candidate_evidence_canonical_float64_C_order_sha256=native.array_sha256(candidate),
        candidate_head_canonical_float64_C_order_sha256="f"*64,paired_plan=native.digest(plan),
        class_gain_spec=classes.zero_gain_spec(4),intrinsic_parameters=params,geometry=geometry,native_protocol=protocol,
        static_q95=1.1304641207245285,global_gain=8.,gain_hz=gain,contrast=1.,DT_slope=1.,DT_offset_s=.40484409904298024)
    request=json_request(identity)
    root=Path("rank_one_RAM_only").resolve()
    job=dict(tasks=["4class"],descriptive_evidence=dict(relative_directory="frozen"))
    files={root/native.REQUEST_FILE:json.dumps(request).encode(),root/native.ASSET_FILE:candidate_file,
        root/"frozen/manifest.json":json.dumps(dict(evidence_sha256=native._sha(technical))).encode(),
        root/"frozen/evidence.npz":technical}
    original_read_bytes,original_read_text=Path.read_bytes,Path.read_text
    monkeypatch.setattr(Path,"read_bytes",lambda p:files[p.resolve()] if p.resolve() in files else original_read_bytes(p))
    monkeypatch.setattr(Path,"read_text",lambda p,*a,**k:files[p.resolve()].decode() if p.resolve() in files else original_read_text(p,*a,**k))
    original_load=np.load
    def ram_load(path,*a,**k):
        if isinstance(path,Path) and path.resolve() in files:path=BytesIO(files[path.resolve()])
        return original_load(path,*a,**k)
    monkeypatch.setattr(np,"load",ram_load)
    capsule=SimpleNamespace(evidence=original,gain=gain)
    return SimpleNamespace(**locals())


def production_render():
    """Extract the exact evidence/schedule nodes from the transformed worker."""
    source=native.worker_overlay((APPROVED/"tools/final_wang_kaggle_gpu.py").read_text())
    worker=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="worker")
    batch=next(n for n in worker.body if isinstance(n,ast.FunctionDef) and n.name=="batch")
    start=next(i for i,n in enumerate(batch.body) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="evidence")
    finish=next(i for i,n in enumerate(batch.body[start:],start) if isinstance(n,ast.If) and "deadline" in ast.unparse(n.test))
    function=ast.parse("def render(mode, values, selected_slots, capsule, cfg, protocol, head_inputs, head_role, class_gain_spec): pass").body[0]
    function.body=deepcopy(batch.body[start:finish])+[ast.Return(ast.Tuple([ast.Name("evidence",ast.Load()),ast.Name("schedule",ast.Load())],ast.Load()))]
    tree=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    scope=dict(np=np,control_evidence=control_evidence,short_stimulus=lambda:short,construct_schedule=construct_schedule,
        route_evidence=native.route_evidence,scale_data_evidence=classes.scale_data_evidence,require=native.require)
    exec(compile(tree,"<exact_production_input_nodes>","exec"),scope)
    return scope["render"]


def test_readonly_candidate_and_original_exact_file_validation(fixture):
    s=fixture
    loaded=native.load_inputs(s.root,s.capsule,s.job,s.geometry,s.protocol,s.plan)
    assert loaded.request==s.request and loaded.candidate.flags.writeable is False
    np.testing.assert_array_equal(loaded.candidate,s.candidate)
    np.testing.assert_array_equal(s.capsule.evidence,s.original)


@pytest.mark.parametrize("change",["file","canonical_array","original_file","original_tensor","gain","plan","geometry"])
def test_changed_input_or_original_technical_sources_rejected(fixture,change):
    s=fixture
    if change=="file":s.files[s.root/native.ASSET_FILE]+=b"changed"
    elif change=="canonical_array":
        s.request["input_identity"]["candidate_evidence_canonical_float64_C_order_sha256"]="0"*64
        s.request["input_identity_sha256"]=native.digest(s.request["input_identity"])
        s.files[s.root/native.REQUEST_FILE]=json.dumps(s.request).encode()
    elif change=="original_file":s.files[s.root/"frozen/evidence.npz"]+=b"changed"
    elif change=="original_tensor":s.capsule.evidence=s.original.copy();s.capsule.evidence[0,0,0]=1.
    elif change=="gain":s.capsule.gain+=1.
    elif change=="plan":s.plan["phase_manifest_sha256"]="b"*64
    else:s.geometry=deepcopy(s.geometry);s.geometry["total_neurons"]=2000
    with pytest.raises(ValueError):native.load_inputs(s.root,s.capsule,s.job,s.geometry,s.protocol,s.plan)


@pytest.mark.parametrize("role",native.ROLES)
def test_production_DATA_schedules_scale_once_preserve_500ms_dose_and_slots(fixture,role):
    s=fixture;render=production_render();inputs=native.HeadInputs(s.request,s.candidate)
    values=[dict(index=i) for i in range(20)];slots=[0,2,6,19]
    cfg=native_config("4class",2026110201,s.geometry,s.protocol)
    evidence,schedule=render("data",values,slots,s.capsule,cfg,s.protocol,inputs,role,s.identity["class_gain_spec"])
    expected=np.zeros((20,30,4));source=s.candidate if role=="candidate" else s.original
    expected[slots]=source[slots]*np.exp([0.,0.,0.,0.])
    np.testing.assert_array_equal(evidence,expected)
    assert schedule.shape==(30000,20,4) and not schedule[:500].any() and not schedule[5500:].any()
    assert not schedule[:,[i for i in range(20) if i not in slots]].any()
    legacy=np.diff(short.bin_ticks(.1,1000.))*.1
    np.testing.assert_allclose(schedule.sum(axis=0)*.1,(expected*s.gain*legacy[None,:,None]).sum(axis=1),rtol=1e-12,atol=1e-9)


def test_technical_anchors_are_original_and_controls_are_unscaled_nominal(fixture):
    s=fixture;render=production_render();inputs=native.HeadInputs(s.request,s.candidate)
    cfg=native_config("4class",2026110201,s.geometry,s.protocol)
    items=[dict(index=i) for i in range(20)]
    original,schedule=render("anchor",items,list(range(20)),s.capsule,cfg,s.protocol,inputs,"technical-anchor",classes.zero_gain_spec(4))
    np.testing.assert_array_equal(original,s.original[:20])
    np.testing.assert_array_equal(schedule,short.stimulus_schedule(s.original[:20],s.gain,cfg,s.protocol))
    controls=[dict(control="preferred",preferred=i%4) for i in range(20)]
    ref,rs=render("control",controls,list(range(20)),s.capsule,cfg,s.protocol,inputs,"reference",s.identity["class_gain_spec"])
    cand,cs=render("control",controls,list(range(20)),s.capsule,cfg,s.protocol,inputs,"candidate",s.identity["class_gain_spec"])
    np.testing.assert_array_equal(ref,cand);np.testing.assert_array_equal(rs,cs)
    np.testing.assert_array_equal(cs[500,0],[240.,40.,40.,40.])


def test_zero_original_row_does_not_gain_a_bias_and_padding_remains_zero(fixture):
    s=fixture;zero=np.zeros((30,4),dtype=np.float64)
    candidate=np.zeros_like(s.candidate);inputs=native.HeadInputs(s.request,candidate)
    np.testing.assert_array_equal(native.route_evidence("data",zero,0,"candidate",inputs),zero)
    np.testing.assert_array_equal(native.route_evidence("anchor",zero,0,"technical-anchor",inputs),zero)


def test_physical_batch_trial_keys_roles_and_request_are_distinct(fixture):
    q=fixture.request
    assert native.head_identity("gain-bound",q,"reference")!=native.head_identity("gain-bound",q,"candidate")
    assert native.head_identity("gain-bound",q,"candidate",mode="control")!=native.head_identity("gain-bound",q,"reference",mode="control")
    assert native.head_identity("anchor-gain-bound",q,"technical-anchor",mode="anchor")=="anchor-gain-bound"
    changed=deepcopy(q);changed["registration_sha256"]="a"*64
    assert native.head_identity("gain-bound",changed,"candidate")!=native.head_identity("gain-bound",q,"candidate")


@pytest.mark.parametrize("mode,role,applied",[("data","reference",False),("data","candidate",True),
    ("control","candidate",False),("anchor","technical-anchor",False)])
def test_proof_and_actual_NPZ_fields_bind_roles_without_reclassifying_controls(fixture,mode,role,applied):
    p=native.proof_metadata(fixture.request,role,mode);raw=native.raw_metadata(fixture.request,role,mode)
    assert p["head_DATA_applied"] is applied
    buffer=BytesIO();np.savez_compressed(buffer,**raw);buffer.seek(0)
    with np.load(buffer,allow_pickle=False) as archive:
        for name,value in p.items():
            assert archive[name].shape==()
            assert archive[name].item()==("" if value is None else value)


@pytest.mark.parametrize("change",["R3","wrong_gains","changed_theta","wrong_task","other_stage","extra_field","accepted"])
def test_portable_request_and_command_fail_closed(fixture,change):
    s=fixture;q=deepcopy(s.request)
    if change=="R3":q["repeat_ids"]=[0,1,2]
    elif change=="wrong_gains":q["input_identity"]["class_gain_spec"]=classes.gain_spec([.01,0.,0.],4)
    elif change=="changed_theta":q["input_identity"]["intrinsic_parameters"]["w_plus"]=1.65
    elif change=="wrong_task":q["task"]="3class"
    elif change=="other_stage":q["mode"]="qualified_R3_selected_bridge"
    elif change=="extra_field":q["human_targets"]=[]
    else:q["accepted"]=True
    q["input_identity_sha256"]=native.digest(q["input_identity"])
    with pytest.raises(ValueError):native.validate_request(q)


def test_configure_role_and_stage_reject_unconfigured_scaling_or_partial_schedule(fixture):
    s=fixture;runner=SimpleNamespace(head_inputs=native.HeadInputs(s.request,s.candidate),class_gain_spec=classes.zero_gain_spec(4))
    native.configure_role(runner,"candidate")
    native.validate_stage(s.request,runner.head_role,runner.class_gain_spec,s.params,[0],"all",[25.])
    with pytest.raises(ValueError):native.validate_stage(s.request,"candidate",classes.gain_spec([.01,0.,0.],4),s.params,[0],"all",[25.])
    with pytest.raises(ValueError):native.validate_stage(s.request,"candidate",runner.class_gain_spec,s.params,[0],"pilot",[25.])


def test_pristine_and_layered_overlays_identical_and_numeric_lifecycle_unchanged():
    worker=(APPROVED/"tools/final_wang_kaggle_gpu.py").read_text();staged=(APPROVED/"tools/staged_wang_native_runner.py").read_text()
    transformed=native.worker_overlay(worker)
    assert transformed==native.worker_overlay(classes.worker_overlay(worker))
    assert native.staged_overlay(staged)==native.staged_overlay(classes.staged_overlay(staged))
    def member(source,cls,name):
        tree=ast.parse(source);c=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
        return ast.dump(next(n for n in c.body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
    assert member(worker,"NativeRunner","_pair")==member(transformed,"NativeRunner","_pair")
    assert member(worker,"NativeRunner","_close_pair")==member(transformed,"NativeRunner","_close_pair")
    assert member(staged,"StagedNativeRunner","_replay_thresholds")==member(native.staged_overlay(staged),"StagedNativeRunner","_replay_thresholds")
    for s,fun in [(transformed,native.worker_overlay),(worker+'\n# changed',native.worker_overlay)]:
        with pytest.raises(ValueError):fun(s)


def test_actual_command_lifecycle_uses_original_anchor_and_role_specific_DATA(fixture):
    """Execute unchanged dispatch lifecycle with RAM writes, never CUDA workers."""
    source=native.worker_overlay((APPROVED/"tools/final_wang_kaggle_gpu.py").read_text())
    cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=="NativeRunner")
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="_command")
    tree=ast.fix_missing_locations(ast.Module(body=[deepcopy(method)],type_ignores=[]));written=[]
    scope=dict(write=lambda path,value:written.append(deepcopy(value)),zero_gain_spec=classes.zero_gain_spec)
    exec(compile(tree,"<exact_native_command>","exec"),scope)
    s=fixture;runner=SimpleNamespace(task="4class",head_inputs=native.HeadInputs(s.request,s.candidate),
        _wait=lambda paths,pair:[dict(ok=True,records=[]) for p in paths])
    pair=dict(sequence=0,folders=[Path("gpu0"),Path("gpu1")])
    for role in native.ROLES:
        native.configure_role(runner,role)
        scope["_command"](runner,pair,"data",s.params,[[],[]])
        assert all(x["head_role"]==role and x["class_gain_spec"]==s.identity["class_gain_spec"] for x in written[-2:])
        scope["_command"](runner,pair,"anchor",s.params,[[],[]])
        assert all(x["head_role"]=="technical-anchor" and x["class_gain_spec"]==classes.zero_gain_spec(4) for x in written[-2:])
    assert pair["sequence"]==4


@pytest.mark.parametrize("field,value",[("supervision_scope","visual_only"),("human_target_data_uploaded",True),("DT_offset_s",.6),("contrast",.25),("gain_hz",596.),("static_q95",1.),("global_gain",16.)])
def test_no_scope_relabeling_or_clock_gain_renormalization(fixture,field,value):
    q=deepcopy(fixture.request);q["input_identity"][field]=value
    q["input_identity_sha256"]=native.digest(q["input_identity"])
    with pytest.raises(ValueError):native.validate_request(q)


def test_source_keeps_exact_reference_not_phi_reconstruction():
    s=Path(native.__file__).read_text()
    assert 'np.array_equal(archive["input_evidence"], capsule.evidence)' in s
    assert 'phi @' not in s and 'phi@' not in s
    assert native.SUPERVISION["reference_evidence_origin"]=="byte_exact_original_capsule_DATA"
