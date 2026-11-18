from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import sys
import subprocess

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import review_shared_rank_one_wang_native as r
from tools import shared_rank_one_wang_native as native
from tools import filtered_wang_native as support
from behavioral.research.roshan_native_protocol import make_protocol
from decision.synaptic_precision import SynapticCircuit


def test_standalone_CLI_help():
    result=subprocess.run([sys.executable,"-B",r.__file__,"--help"],capture_output=True,text=True,timeout=20)
    assert result.returncode==0,result.stderr
    assert "--input-manifest" in result.stdout


@pytest.fixture
def arrays():
    phi=np.zeros((540,30,256));phi[:,:,:3]=[.5,.7,.9];phi[:,:,3]=.2
    base=np.zeros((256,3));base[:3]=np.eye(3)
    a=np.zeros(256);a[3]=.01;b=np.array([0.,1.,-1.])
    head=base+a[:,None]*b
    old=r.exported.evidence_from_head(phi,base,.25)
    candidate=r.exported.evidence_from_head(phi,head,.25)
    index=np.arange(540,dtype=np.int64);gain=np.array(596.4574827747628)
    buffer=BytesIO();np.savez(buffer,index=index,input_evidence=old,gain_hz=gain)
    identity=dict(candidate_evidence_canonical_float64_C_order_sha256=r.digest(candidate.tobytes()),
        candidate_head_canonical_float64_C_order_sha256=r.digest(head.tobytes()),
        original_index_canonical_int64_sha256=r.digest(index.tobytes()),gain_hz=float(gain),
        native_protocol=make_protocol(positive_control="preferred_240_hz_rivals_40_hz"))
    manifest=dict(identity=identity,full_schedule_domain=r.exported.scheduled_domain(candidate,float(gain),identity["native_protocol"],[0.,.05,-.05]))
    direction=dict(a=a.tolist(),b=b.tolist(),bound=dict(early_action_limit=.05,whole_schedule_action_limit=.05))
    return manifest,direction,phi,base,head,candidate,buffer.getvalue()


def test_full_shared_head_and_evidence_reconstruction(arrays):
    result=r.check_arrays(*arrays)
    assert result["candidate_evidence"].shape==(540,30,3)
    assert result["domain"]["maximum_dt_times_rate"]<1


@pytest.mark.parametrize("change",["baked_scaling","foreign_head","canonical_hash","late_bound","technical_index"])
def test_artifact_rejects_hidden_scaling_foreign_or_unbounded_input(arrays,change):
    manifest,direction,phi,base,head,candidate,technical=arrays
    if change=="baked_scaling":candidate=candidate*np.exp([0,.05,-.05])
    if change=="foreign_head":head=head.copy();head[4,1]=1
    if change=="canonical_hash":manifest["identity"]["candidate_evidence_canonical_float64_C_order_sha256"]="0"*64
    if change=="late_bound":direction["bound"]["whole_schedule_action_limit"]=.0001
    if change=="technical_index":
        data=BytesIO();index=np.arange(540);index[0]=1
        with np.load(BytesIO(technical)) as old:np.savez(data,index=index,input_evidence=old["input_evidence"],gain_hz=old["gain_hz"])
        technical=data.getvalue()
    with pytest.raises(ValueError):r.check_arrays(manifest,direction,phi,base,head,candidate,technical)


@pytest.mark.parametrize("change",["missing","extra","changed"])
def test_complete_python_overlay_is_exact_not_self_asserted(change):
    expected={"worker.py":b"approved","graph.py":b"approvedgraph"};actual=dict(expected)
    if change=="missing":actual.pop("graph.py")
    if change=="extra":actual["unknown_physics.py"]=b"extra"
    if change=="changed":actual["graph.py"]=b"changed"
    with pytest.raises(ValueError):r.verify_python_overlay(actual,expected)


def plan_and_rows():
    plan=dict(repeats=[dict(seed=2026110201,batches=[[dict(index=i) for i in range(b*20,(b+1)*20)] for b in range(27)])])
    rows=[dict(index=i,repeat=0,native_seed=2026110201,slot=i%20) for i in range(540)]
    return plan,rows


@pytest.mark.parametrize("change",["missing","duplicate","slot","seed","repeat"])
def test_full540_exact_seedslot_admission(change):
    plan,rows=plan_and_rows()
    if change=="missing":rows.pop()
    if change=="duplicate":rows[-1]=dict(rows[0])
    if change=="slot":rows[0]["slot"]=1
    if change=="seed":rows[0]["native_seed"]=1
    if change=="repeat":rows[0]["repeat"]=1
    with pytest.raises(ValueError):r.verify_streams(rows,plan,[0])


def request_fixture(candidate,plan):
    buffer=BytesIO();np.save(buffer,candidate,allow_pickle=False);asset=buffer.getvalue()
    params=SynapticCircuit().to_dict()
    geometry=dict(schema="sized_wang_native_geometry_v1",task="3class",total_neurons=3000,center=params)
    geometry["geometry_sha256"]=native.digest(geometry)
    proto=make_protocol(positive_control="preferred_240_hz_rivals_40_hz")
    identity=dict(schema="prospective_shared_K3_rank_one_native_input_identity_v1",task="3class",**native.FIXED,
        direction="a"*64,candidate_head="b"*64,candidate_evidence=r.digest(asset),
        candidate_evidence_canonical_float64_C_order_sha256=r.digest(candidate.tobytes()),
        candidate_head_canonical_float64_C_order_sha256="c"*64,paired_plan=native.digest(plan),
        class_gain_spec=support.gain_spec([0.,.05],3),intrinsic_parameters=params,geometry=geometry,native_protocol=proto,
        static_q95=1.0730018794008156,global_gain=16.,gain_hz=596.4574827747628,contrast=.25,
        DT_slope=1.,DT_offset_s=.59814051609296)
    request=dict(schema=native.REQUEST_SCHEMA,task="3class",mode=native.MODE,accepted=False,repeat_ids=[0],
        roles=["reference","candidate"],input_identity=identity,input_identity_sha256=native.digest(identity),
        paired_plan_sha256=native.digest(plan),geometry_sha256=geometry["geometry_sha256"],protocol_sha256=proto["protocol_sha256"],
        registration_sha256="d"*64,ref="amiralikoohpayeh/k3-rankone-test",version_number=1)
    native.validate_request(request)
    return request,asset


@pytest.fixture
def core_fixture(monkeypatch):
    plan,rows=plan_and_rows();original=np.full((540,30,3),.1);candidate=np.full((540,30,3),.2)
    request,asset=request_fixture(candidate,plan);identity=request["input_identity"];role="candidate"
    calls={};gpu=SimpleNamespace(batch_identity=lambda *a,**k:"batch",trial_identity=lambda *a,**k:"trial")
    audit=SimpleNamespace(gpu=gpu,scan_identity=lambda *a,**k:"scan")
    originals=(gpu.batch_identity,gpu.trial_identity,audit.scan_identity)
    physical=native.head_identity(support.gain_identity("scan",identity["class_gain_spec"]),request,role)
    prefix=f"wang_fit/native/trials/{physical}/repeat-00/"
    proofs={};raws={};verified={}
    for leaf in [*(f"batch-{i:04d}" for i in range(27)),"control-0","control-1"]:
        mode="control" if leaf.startswith("control") else "data";path=prefix+leaf+"/"
        proofs[path+"verified.json"]=dict(activity="activity.npz",class_gain_spec=identity["class_gain_spec"],**native.proof_metadata(request,role,mode))
        raws[path+"activity.npz"]=dict(class_log_gains=np.array([0.,.05,-.05]),
            class_multipliers=np.exp([0.,.05,-.05]),**native.raw_metadata(request,role,mode))
        verified[path+"verified.json"]=path+"verified.json";verified[path+"activity.npz"]=path+"activity.npz"
    monkeypatch.setattr(r,"read",lambda path:proofs[str(path)])
    job=dict(geometry=identity["geometry"],native_protocol=identity["native_protocol"])
    audit.archived_inputs=lambda *a:(None,job,plan,original,identity["gain_hz"])
    def seeds(*args,**kw):
        assert np.array_equal(args[3],original);calls["seeds_original"]=True
        assert kw["required_seeds"]=={2026110201}
        # Anchor identity must remain gain-bound original, no head intervention.
        assert audit.gpu.batch_identity("anchor")==support.gain_identity("batch",support.zero_gain_spec(3),mode="anchor")
        return {2026110201:{}}
    audit.sized=SimpleNamespace(audit_seed_replay=seeds)
    audit.verified_kinetic_sources=lambda overlay:dict(physics=b"approved")
    def verify(*args):
        assert np.array_equal(args[8],candidate*np.exp([0.,.05,-.05]))
        calls["candidate_once"]=True
        return audit.scan_identity(),{25.:identity["native_protocol"]},{25.:dict(controls=[dict(eligible=True)],outputs=[],streams={})}
    audit.verify_trial=verify;audit.verify_rows=lambda *a:rows
    py={"tools/shared_rank_one_wang_native.py":Path(native.__file__).read_bytes()}
    overlay={**py,"candidate_evidence.npy":asset,"shared_K3_connector_request.json":r.encoded(request)}
    inputs=dict(identity=identity,input_identity_sha256=native.digest(identity),plan=plan,
        original_evidence=original,candidate_evidence=candidate,gain_hz=identity["gain_hz"])
    deployment=dict(preflight=dict(path="fixture_preflight"),plan={},request=request,job=dict(kernel_slug=request["ref"]))
    kwargs=dict(request=request,role=role,inputs=inputs,deployment=deployment,archive=SimpleNamespace(verified=verified),
        overlay=overlay,approved_python_sources=py,audit=audit,support=support,native=native,raw_loader=lambda path:raws[str(path)])
    return kwargs,calls,proofs,raws,originals


def test_raw_core_calls_original_seed_replay_and_once_scaled_candidate(core_fixture):
    kwargs,calls,_,_,originals=core_fixture
    result=r.raw_trial_core(**kwargs)
    assert calls==dict(seeds_original=True,candidate_once=True)
    assert len(result["proof_names"])==29 and len(result["rows"])==540
    assert result["native_bank_emitted"] is False and result["accepted"] is False
    assert (kwargs["audit"].gpu.batch_identity,kwargs["audit"].gpu.trial_identity,kwargs["audit"].scan_identity)==originals


@pytest.mark.parametrize("change",["missing_control","foreign_proof","foreign_raw","bad_class_scaling","asset_changed","failed_controls"])
def test_raw_core_fails_closed_and_restores_hooks(core_fixture,change):
    kwargs,_,proofs,raws,originals=core_fixture
    if change=="missing_control":
        key=next(k for k in kwargs["archive"].verified if "/control-1/verified" in k);kwargs["archive"].verified.pop(key)
    if change=="foreign_proof":next(iter(proofs.values()))["head_input_identity_sha256"]="0"*64
    if change=="foreign_raw":next(iter(raws.values()))["head_candidate_evidence_file_sha256"]=np.asarray("0"*64)
    if change=="bad_class_scaling":next(iter(raws.values()))["class_log_gains"]=np.zeros(3)
    if change=="asset_changed":kwargs["overlay"]["candidate_evidence.npy"]=b"foreign"
    if change=="failed_controls":
        old=kwargs["audit"].verify_trial
        def bad(*a):
            value=old(*a);value[2][25.]["controls"][0]["eligible"]=False;return value
        kwargs["audit"].verify_trial=bad
    with pytest.raises(ValueError):r.raw_trial_core(**kwargs)
    assert (kwargs["audit"].gpu.batch_identity,kwargs["audit"].gpu.trial_identity,kwargs["audit"].scan_identity)==originals
