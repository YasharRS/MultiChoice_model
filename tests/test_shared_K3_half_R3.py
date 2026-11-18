from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from test_review_shared_rank_one_wang_native import request_fixture
from tools import shared_rank_one_wang_native as R1
from tools import shared_rank_one_wang_R3_native as R3
from tools import filtered_wang_native as scaling
from tools import review_shared_rank_one_wang_native as core
from tools import collect_shared_K3_half_R3 as repeated
from tools import prepare_shared_K3_half_R3 as preparation


def request_and_plan():
    plan=dict(repeats=[dict(repeat=r,seed=2026110201+r,batches=[[dict(index=i) for i in range(b*20,(b+1)*20)] for b in range(27)]) for r in range(3)])
    candidate=np.full((540,30,3),.2)
    req,asset=request_fixture(candidate,plan)
    req.update(schema=R3.REQUEST_SCHEMA,mode=R3.MODE,repeat_ids=[0,1,2])
    R3.validate_request(req)
    return req,plan,candidate,asset


def test_strict_separate_R3_contract_rejects_partial_or_changed_decision():
    req,_,_,_=request_and_plan();identity=req['input_identity']
    with pytest.raises(ValueError):R1.validate_request(req)
    for reps in ([0],[0,1],[0,1,1],[0,1,3],[0,1,2.0]):
        wrong=deepcopy(req);wrong['repeat_ids']=reps
        with pytest.raises(ValueError):R3.validate_request(wrong)
    R3.validate_stage(req,'candidate',identity['class_gain_spec'],identity['intrinsic_parameters'],[0,1,2],'all',[25.])
    for reps,phase,threshold in [([0],'all',[25.]),([0,1,2],'pilot',[25.]),([0,1,2],'all',[20.])]:
        with pytest.raises(ValueError):R3.validate_stage(req,'candidate',identity['class_gain_spec'],identity['intrinsic_parameters'],reps,phase,threshold)


def test_R3_keeps_exact_same_physiological_worker_and_input_routing_bytes():
    base=Path(__file__).resolve().parents[2]/'Multichoice_goal38_approved_c119e37'
    for file,method in [('final_wang_kaggle_gpu.py','worker_overlay'),('staged_wang_native_runner.py','staged_overlay')]:
        source=(base/'tools'/file).read_text()
        assert getattr(R1,method)(source)==getattr(R3,method)(source)


def test_all_R3_adapters_compile_against_exact_existing_sources():
    half=SimpleNamespace(load_half_export=lambda *a:None,verify_half_bootstrap=lambda *a:None,half_notebook=lambda *a:None)
    namespace,sources,raw=repeated.collector(half)
    function,builder=preparation.builder(half)
    assert callable(function) and callable(namespace['collect'])
    assert 'len(result["proof_names"])==87' in sources['collect']
    assert 'repeat_ids=[0,1,2]' in sources['collect']
    assert 'total_data_batches=162' in builder
    assert 'required_seeds={r["seed"]' in raw


@pytest.fixture
def raw_fixture(monkeypatch):
    req,plan,candidate,asset=request_and_plan();identity=req['input_identity'];original=np.full_like(candidate,.1)
    role='candidate';physical=R3.head_identity(scaling.gain_identity('scan',identity['class_gain_spec']),req,role)
    rows=[dict(index=i,repeat=r,native_seed=2026110201+r,slot=i%20) for r in range(3) for i in range(540)]
    proofs,raws,verified={},{},{}
    for rep in range(3):
        prefix=f'wang_fit/native/trials/{physical}/repeat-{rep:02d}/'
        for leaf in [*(f'batch-{i:04d}' for i in range(27)),'control-0','control-1']:
            path=prefix+leaf+'/';mode='control' if leaf.startswith('control') else 'data'
            proofs[path+'verified.json']=dict(activity='activity.npz',class_gain_spec=identity['class_gain_spec'],**R3.proof_metadata(req,role,mode))
            raws[path+'activity.npz']=dict(class_log_gains=np.array([0.,.05,-.05]),class_multipliers=np.exp([0.,.05,-.05]),**R3.raw_metadata(req,role,mode))
            verified[path+'verified.json']=path+'verified.json';verified[path+'activity.npz']=path+'activity.npz'
    monkeypatch.setattr(core,'read',lambda p:proofs[str(p)])
    calls={};gpu=SimpleNamespace(batch_identity=lambda *a,**k:'batch',trial_identity=lambda *a,**k:'trial')
    audit=SimpleNamespace(gpu=gpu,scan_identity=lambda *a,**k:'scan')
    audit.archived_inputs=lambda *a:(None,dict(geometry=identity['geometry'],native_protocol=identity['native_protocol']),plan,original,identity['gain_hz'])
    def seeds(*args,**kw):
        assert kw['required_seeds']=={2026110201,2026110202,2026110203}
        assert np.array_equal(args[3],original);calls['all_three_original_seed_replays']=True
        return {s:{} for s in kw['required_seeds']}
    audit.sized=SimpleNamespace(audit_seed_replay=seeds);audit.verified_kinetic_sources=lambda overlay:{}
    def verify(*args):
        assert args[3]==(0,1,2) and np.array_equal(args[8],candidate*np.exp([0.,.05,-.05]))
        calls['all_three_once_scaled_candidate_paths']=True
        return audit.scan_identity(),{25.:identity['native_protocol']},{25.:dict(controls=[dict(eligible=True) for _ in range(3)],outputs=[],streams={})}
    audit.verify_trial=verify;audit.verify_rows=lambda *a:rows
    py={'tools/shared_rank_one_wang_native.py':Path(R3.__file__).read_bytes()}
    overlay=dict(py,**{'candidate_evidence.npy':asset,'shared_K3_connector_request.json':core.encoded(req)})
    kwargs=dict(request=req,role=role,inputs=dict(identity=identity,input_identity_sha256=R3.digest(identity),plan=plan,original_evidence=original,candidate_evidence=candidate,gain_hz=identity['gain_hz']),deployment=dict(preflight=dict(path='RAM_ONLY'),plan={},request=req,job=dict(kernel_slug=req['ref'])),archive=SimpleNamespace(verified=verified),overlay=overlay,approved_python_sources=py,audit=audit,support=scaling,native=R3,raw_loader=lambda p:raws[str(p)])
    return kwargs,calls,proofs


def test_R3_raw_core_audits_every_seed_81_DATA_six_controls_and_1620_rows(raw_fixture):
    kwargs,calls,_=raw_fixture;function,_=repeated.repeated_raw_core();result=function(**kwargs)
    assert len(result['proof_names'])==87 and len(result['rows'])==1620
    assert calls==dict(all_three_original_seed_replays=True,all_three_once_scaled_candidate_paths=True)
    assert result['accepted'] is False


@pytest.mark.parametrize('change',['missing_last_seed_control','wrong_stream','missing_repeat','failed_repeat_control'])
def test_R3_fails_closed_on_incomplete_or_foreign_repetitions(raw_fixture,change):
    kwargs,_,proofs=raw_fixture
    if change=='missing_last_seed_control':
        key=next(k for k in kwargs['archive'].verified if 'repeat-02/control-1/verified' in k);kwargs['archive'].verified.pop(key)
    elif change=='wrong_stream':kwargs['audit'].verify_rows=lambda *a:[dict(index=i,repeat=r,native_seed=2026110201,slot=i%20) for r in range(3) for i in range(540)]
    elif change=='missing_repeat':kwargs['request']['repeat_ids']=[0,1]
    else:
        old=kwargs['audit'].verify_trial
        def bad(*args):
            value=old(*args);value[2][25.]['controls'][2]['eligible']=False;return value
        kwargs['audit'].verify_trial=bad
    function,_=repeated.repeated_raw_core()
    with pytest.raises(ValueError):function(**kwargs)
