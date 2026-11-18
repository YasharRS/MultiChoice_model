from contextlib import nullcontext
import json
from base64 import b64encode
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import collect_shared_rank_one_wang as c


def parser_fixture(tmp_path):
    path=Path(c.__file__).resolve().parents[2]/"Multichoice_goal38_approved_c119e37/tools/review_wang_accuracy_dt_native.py"
    spec=importlib.util.spec_from_file_location("_approved_overlay_parser_fixture",path)
    audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
    overlays={"paired_plan.json":b"{}","shared_K3_connector_request.json":b'{"schema":"newfamily"}',"worker.py":b"approved"}
    hashes={k:hashlib.sha256(v).hexdigest() for k,v in overlays.items()}
    payload="a"*64;package=audit.gpu.digest(dict(base_sha256=payload,overlay_sha256=hashes))
    source="\n".join(f"{k} = {v!r}" for k,v in dict(OVERLAY={k:b64encode(v).decode() for k,v in overlays.items()},
        OVERLAY_SHA256=hashes,PACKAGE_SHA256=package,PAYLOAD_SHA256=payload).items())
    path=tmp_path/"packet.ipynb";path.write_text(json.dumps(dict(cells=[dict(cell_type="code",source=source)])))
    sealed=dict(notebook=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()),package_sha256=package,
        original_payload=dict(sha256=payload),plan=dict(sha256=hashes["paired_plan.json"]),request_content_sha256=hashes["shared_K3_connector_request.json"])
    return audit,sealed,overlays


def test_rank_one_request_key_adaptation_keeps_overlay_hash_validation(tmp_path):
    audit,sealed,overlays=parser_fixture(tmp_path);original=audit.verified_uploaded_overlay
    with pytest.raises(KeyError,match="accuracy_dt_native_request"):
        original(sealed)
    assert c.rank_one_uploaded_overlay(audit,sealed)==overlays
    assert audit.verified_uploaded_overlay is original
    assert "accuracy_dt_native_request.json" not in overlays


def test_adapted_parser_still_rejects_changed_source_blob(tmp_path):
    audit,sealed,_=parser_fixture(tmp_path)
    path=Path(sealed["notebook"]["path"]);book=json.loads(path.read_text())
    book["cells"][0]["source"]=book["cells"][0]["source"].replace(b64encode(b"approved").decode(),b64encode(b"foreign").decode())
    path.write_text(json.dumps(book));sealed["notebook"]["sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):c.rank_one_uploaded_overlay(audit,sealed)


def test_parser_adaptation_rejects_unreviewed_implementation(tmp_path):
    path=tmp_path/"unreviewed.py";path.write_text("unreviewed")
    with pytest.raises(ValueError,match="implementation"):
        c.rank_one_uploaded_overlay(SimpleNamespace(__file__=str(path)),{})


def test_parser_adaptation_rejects_changed_literal_boundary(tmp_path,monkeypatch):
    audit,sealed,_=parser_fixture(tmp_path)
    monkeypatch.setattr(c.inspect,"getsource",lambda function:'def verified_uploaded_overlay(sealed):\n    return {}\n')
    with pytest.raises(ValueError,match="boundary"):
        c.rank_one_uploaded_overlay(audit,sealed)


def write(path,value):
    path.write_text(json.dumps(value),encoding="utf-8")
    return c.pin(path)


def score(accuracy=.1,J=1.3,bias=.02):
    return dict(metrics=dict(accuracy_mae=accuracy,DT_mean_mae_s=.04,choice_jsd=.02,max_response_bias=bias,
        tie_fraction=.01,timeout_fraction=.0),objective=dict(J=J,normalized=dict(accuracy_mae=J,DT_mean_mae_s=.3)),actual_native_objective=True)


def test_separate_accuracy_guard_cannot_hide_behind_lower_J():
    candidate=score(.11,1.2);reference=score(.1,1.4)
    result=c.compare(candidate,reference)
    assert result["actual_R1_J_improved"] is True
    assert result["guard_deltas"]["accuracy_mae"]>0
    assert result["all_five_point_guards_nonworse"] is False
    assert result["promotion_qualified"] is False


def test_undefined_native_DT_J_is_not_imputed_or_accepted():
    candidate=score();candidate["objective"]=None;candidate["metrics"]["DT_mean_mae_s"]=None
    result=c.compare(candidate,score())
    assert result["J_delta"] is None and result["actual_R1_J_improved"] is False
    assert result["promotion_qualified"] is False


@pytest.mark.parametrize("a,b",[(2,1),(-1,1),(0,float("nan")),(False,1)])
def test_actual_device_interval_fails_closed(a,b):
    with pytest.raises(ValueError):c.device_seconds(dict(native_start=a,native_end=b))


def test_device_interval_is_measured_not_job_runtime():
    assert c.device_seconds(dict(native_start=1.,native_end=2.5))==1.5


def test_cli_help():
    result=subprocess.run([sys.executable,"-B",c.__file__,"--help"],capture_output=True,text=True,timeout=20)
    assert result.returncode==0,result.stderr
    assert "--inventory" in result.stdout and "--base-repo" in result.stdout


@pytest.fixture
def stage_fixture(tmp_path):
    request=dict(ref="owner/k3-rank-one",input_identity_sha256="a"*64,geometry_sha256="b"*64,protocol_sha256="c"*64)
    sealed=dict(package_sha256="d"*64,request_content_sha256="e"*64)
    identity=dict(schema="shared_K3_connector_native_stage_identity_v1",task="3class",package_sha256="d"*64,
        request_sha256="e"*64,phase="all",full_images=540,input_identity_sha256="a"*64,geometry_sha256="b"*64,protocol_sha256="c"*64)
    measurement=write(tmp_path/"measurements.json",dict(reference={},candidate={}))
    stage=dict(schema="shared_K3_connector_native_stage_v1",status="native_stage_measured",identity=identity,
        accepted=False,raw_human_outcomes_uploaded=False,trials=["reference","candidate"],measurements_sha256=measurement["sha256"])
    gate=dict(schema="shared_K3_connector_fresh_technical_gate_v1",request_sha256="e"*64,ref=request["ref"],version_number=1,
        seed=123,original_anchor_approval="native/sessions/s/123/replay/approved.json",original_anchor_approval_sha256="f"*64)
    paths={"wang_fit/native_stage_measurements.json":Path(measurement["path"])}
    for name,value in [("stage_result",stage),("source_identity",identity),("fresh_technical_gate_receipt",gate)]:
        p=tmp_path/(name+".json");write(p,value);paths["wang_fit/"+name+".json"]=p
    anchor="wang_fit/"+gate["original_anchor_approval"];paths[anchor]=tmp_path/"approved.json"
    files={"wang_fit/native_stage_measurements.json":dict(sha256=measurement["sha256"]),anchor:dict(sha256="f"*64)}
    ctx=dict(request=request,sealed=sealed,inputs=dict(plan=dict(repeats=[dict(seed=123)])))
    return SimpleNamespace(verified=paths,files=files),ctx


def test_exact_terminal_stage_and_fresh_approval(stage_fixture):
    published,gate,identity=c.verify_stage(*stage_fixture)
    assert set(published)=={"reference","candidate"}
    assert gate["seed"]==123 and identity["full_images"]==540


@pytest.mark.parametrize("change",["stage_identity","accepted","measurement_hash","wrong_roles","gate_seed","foreign_approval"])
def test_missing_or_foreign_terminal_identity_and_gates_rejected(stage_fixture,change):
    archive,ctx=stage_fixture
    if change in ("stage_identity","accepted","measurement_hash","wrong_roles"):
        path=archive.verified["wang_fit/stage_result.json"];value=c.read(path)
        if change=="stage_identity":value["identity"]["input_identity_sha256"]="0"*64
        if change=="accepted":value["accepted"]=True
        if change=="measurement_hash":value["measurements_sha256"]="0"*64
        if change=="wrong_roles":value["trials"]=["candidate"]
    else:
        path=archive.verified["wang_fit/fresh_technical_gate_receipt.json"];value=c.read(path)
        if change=="gate_seed":value["seed"]=456
        if change=="foreign_approval":value["original_anchor_approval_sha256"]="0"*64
    write(path,value)
    with pytest.raises(ValueError):c.verify_stage(archive,ctx)


def test_capture_approved_arm_without_changing_return_and_restore(monkeypatch):
    audit=SimpleNamespace(verify_trial=lambda *a:("physical",{25.:{}},{25.:dict(controls=[])}))
    original=audit.verify_trial
    def raw(**kwargs):
        returned=kwargs["audit"].verify_trial()
        assert returned[0]=="physical"
        return dict(rows=[])
    monkeypatch.setattr(c.core,"raw_trial_core",raw)
    result=c.decode_role(dict(audit=audit,request={},inputs={},sealed={},uploaded={},expected={}),None,"reference")
    assert result["arm"]==dict(controls=[]) and audit.verify_trial is original


def test_capture_restores_audit_on_decoder_failure(monkeypatch):
    audit=SimpleNamespace(verify_trial=lambda *a:None);original=audit.verify_trial
    def fail(**kw):raise ValueError("rawfailure")
    monkeypatch.setattr(c.core,"raw_trial_core",fail)
    with pytest.raises(ValueError):c.decode_role(dict(audit=audit,request={},inputs={},sealed={},uploaded={},expected={}),None,"candidate")
    assert audit.verify_trial is original


@pytest.fixture
def terminal_collection(tmp_path,monkeypatch):
    from tools import monitor_intrinsic_filtered_wang as monitor
    from behavioral.research import filtered_wang_target as target_module
    monkeypatch.setattr(monitor,"numerical_slot",lambda *a:nullcontext())
    prepared=tmp_path/"prepared.json";targetpin=write(tmp_path/"target.json",dict(target_sha256="t"*64))
    prep_pin=write(prepared,dict(tasks={"3class":dict(target=targetpin)}))
    deployment=tmp_path/"deployment.json";write(deployment,{})
    write(tmp_path/"local_preparation.json",{})
    inputs=dict(plan=dict(repeats=[dict(seed=123)]),identity=dict(intrinsic_parameters={},class_gain_spec=c.support.gain_spec([0.,.05],3),geometry={}))
    identity=inputs["identity"];identity.update(candidate_evidence="a"*64,candidate_evidence_canonical_float64_C_order_sha256="b"*64)
    request=dict(input_identity=identity,input_identity_sha256="i"*64)
    reference=[dict(index=i,repeat=0,arm="reference") for i in range(540)]
    candidate=[dict(index=i,repeat=0,arm="candidate") for i in range(540)]
    original=[dict(index=i,repeat=0,arm="original") for i in range(540)]
    files={};results={}
    for role,rows in (("reference",reference),("candidate",candidate)):
        names=[]
        for i in range(29):
            p=tmp_path/f"{role}_proof_{i}.json";write(p,dict(native_start=0.,native_end=1.));files[str(p)]=p;names.append(str(p))
        results[role]=dict(rows=rows,physical_trial_identity=role,protocol={},arm={},proof_names=names,
            approved_seed_replay={123:["wang_fit/native/sessions/s/123"]})
    archive=SimpleNamespace(verified=files)
    inventory=write(tmp_path/"inventory.json",{})
    gpu=SimpleNamespace(batch_identity=lambda *a:None,trial_identity=lambda *a:None)
    calls=[]
    audit=SimpleNamespace(complete_inventory=lambda *a:(archive,inventory),gpu=gpu,scan_identity=lambda *a:None,
        verify_producer_summary=lambda *a:calls.append(a[4]))
    ctx=dict(audit=audit,request=request,inputs=inputs,sealed={},uploaded={},expected={},remote=dict(ref="owner/job",version=1),
        preparation=dict(prepared_run=prep_pin,candidate_input=targetpin,study=targetpin),attestation=targetpin)
    monkeypatch.setattr(c,"intake",lambda *a:ctx)
    published={role:c.native.proof_metadata(request,role,"data") for role in results}
    monkeypatch.setattr(c,"verify_stage",lambda *a:(published,dict(original_anchor_approval="native/sessions/s/123/replay/approved.json"),{}))
    monkeypatch.setattr(c,"references",lambda *a:(dict(target_sha256="t"*64),dict(DT_offset_s=.59814051609296),
        dict(working=dict(rows=reference,native_bank=targetpin,endpoints=targetpin),original_neutral=dict(rows=original,native_bank=targetpin,endpoints=targetpin)),[]))
    monkeypatch.setattr(c,"decode_role",lambda ctx,archive,role:results[role])
    def score_rows(target,rows,*a,**kw):
        return {"reference":score(.11,1.4,.02),"candidate":score(.10,1.3,.03),"original":score(.24,2.9,.3)}[rows[0]["arm"]]
    monkeypatch.setattr(target_module,"score_native",score_rows)
    return dict(tmp=tmp_path,deployment=deployment,inventory=inventory,ctx=ctx,results=results,calls=calls,targetpin=targetpin,target_module=target_module)


def test_complete_outer_collector_writes_distinct_unaccepted_bank_and_both_comparators(terminal_collection):
    f=terminal_collection;out=f["tmp"]/"review"
    bankpin=c.collect(f["tmp"],f["deployment"],f["inventory"]["path"],out);bank=c.read(bankpin["path"])
    assert bank["schema"]==c.BANK_SCHEMA and bank["accepted"] is False
    assert bank["target"]==f["targetpin"] and bank["actual_R1_only_no_paired_uncertainty"] is True
    assert f["calls"]==["reference","candidate"]
    assert c.read(bank["cost_ledger"]["path"])["native_device_seconds"]==58.
    candidate=bank["records"][1]
    assert set(candidate["comparisons"])=={"paired_working_reference","archived_original_neutral_R0"}
    assert candidate["comparisons"]["paired_working_reference"]["actual_R1_J_improved"] is True
    assert candidate["comparisons"]["paired_working_reference"]["all_five_point_guards_nonworse"] is False
    with pytest.raises(ValueError):c.collect(f["tmp"],f["deployment"],f["inventory"]["path"],out)


def test_fresh_reference_mismatch_rejects_without_output(terminal_collection):
    f=terminal_collection;f["results"]["reference"]["rows"]=list(f["results"]["reference"]["rows"])
    f["results"]["reference"]["rows"][0]=dict(index=0,repeat=0,arm="foreign")
    with pytest.raises(ValueError,match="archived"):c.collect(f["tmp"],f["deployment"],f["inventory"]["path"],f["tmp"]/"bad")
    assert not (f["tmp"]/"bad").exists()


def test_undefined_objective_is_preserved_in_valid_measured_bank(terminal_collection,monkeypatch):
    f=terminal_collection;original=f["target_module"].score_native
    def undefined(target,rows,*a,**kw):
        value=original(target,rows,*a,**kw)
        if rows[0]["arm"]=="candidate":value["objective"]=None;value["actual_native_objective"]=False;value["metrics"]["DT_mean_mae_s"]=None
        return value
    monkeypatch.setattr(f["target_module"],"score_native",undefined)
    pin=c.collect(f["tmp"],f["deployment"],f["inventory"]["path"],f["tmp"]/"undefined")
    bank=c.read(pin["path"]);candidate=bank["records"][1]
    assert candidate["objective_defined"] is False and candidate["both_HH_components_within_bounds"] is False
    assert candidate["comparisons"]["paired_working_reference"]["J_delta"] is None
    assert bank["accepted"] is False
