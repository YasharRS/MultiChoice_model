"""Input/protocol provenance checks, not evidence of neural correctness."""
import copy
import json
import subprocess
from pathlib import Path
import numpy as np
import pytest
from behavioral.pilot.common import sha
from behavioral.research.frozen_case_protocol import candidates
from tools import build_frozen_case_human_bank as bank


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')
    return path


def protocol_fixture(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(bank,'ROOT',repo)
    code=repo/'behavioral/research/gated_sustained_readout.py';code.parent.mkdir(parents=True)
    code.write_text('# synthetic provenance fixture, not a neural simulation\n')
    root=tmp_path/'work/iterative_human_fit/20261031t201300z'
    save(root/'kernel_R10/gated_readout_hypothesis.json',dict(configs=bank.configurations(),code_sha256=sha(code)))
    return repo,save(root/'protocol.json',dict(schema='registered_matched_SNN_case_Wang_screen_v1',native_settings=candidates()))


def test_lightweight_protocol_exactly_matches_submitted_builder():
    pytest.importorskip('nbformat')
    from tools.build_frozen_case_wang import candidates as submitted_candidates
    assert candidates()==submitted_candidates()
    assert json.dumps(candidates(),sort_keys=True)==json.dumps(submitted_candidates(),sort_keys=True)


def test_cpu_bank_import_has_no_notebook_authoring_or_torch_dependency(tmp_path):
    repo=Path(__file__).resolve().parents[1]
    python=repo.parent/'work/bridge_cpu_runtime/Scripts/python.exe'
    if not python.exists():pytest.skip('Task-specific CPU runtime is unavailable')
    command="import sys;sys.path.insert(0,sys.argv[1]);import tools.build_frozen_case_human_bank;assert 'nbformat' not in sys.modules;assert 'torch' not in sys.modules;assert 'brian2' not in sys.modules"
    result=subprocess.run([str(python),'-I','-c',command,str(repo)],cwd=tmp_path,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stderr


@pytest.mark.parametrize('task,h',[('3class',20.),('4class',30.)])
def test_legacy_reference_policy_and_causal_family_have_separate_identities(task,h):
    old=bank.policies(task,False);expanded=bank.policies(task,True)
    assert len(old)==1 and old[0]['rule']=='legacy_threshold_gate'
    assert old[0]['threshold_hz']==h and old[0]['gate_fraction']==.75 and old[0]['dwell_ms']==0
    assert expanded[0]==old[0] and expanded[1:]==bank.configurations()
    assert len(expanded)==33 and len({p['id'] for p in expanded})==33


def test_changed_physical_registration_is_rejected_before_reading_native_outcomes(tmp_path,monkeypatch):
    _,protocol=protocol_fixture(tmp_path,monkeypatch);value=json.loads(protocol.read_text())
    value['native_settings'][0]['gain']=9.;save(protocol,value)
    monkeypatch.setattr(bank,'checked_source',lambda *a:pytest.fail('Outcomes must not be accessed after registration changed'))
    with pytest.raises(ValueError,match='registration'):
        bank.derive('reference',['original','physical_initial','trained'],'3class',protocol,tmp_path/'output')
    assert not (tmp_path/'output').exists()


@pytest.mark.parametrize('names',[['original','physical_initial'],['original','physical_initial','original'],['original','physical_initial','unknown']])
def test_missing_or_duplicate_snn_cases_cannot_become_a_complete_comparison(tmp_path,monkeypatch,names):
    _,protocol=protocol_fixture(tmp_path,monkeypatch)
    def checked(path,task):
        return dict(snn_case=path,frozen_case_comparison=True,native_plan=dict(candidates=candidates(),sources_per_class=10)),None,None,None
    monkeypatch.setattr(bank,'checked_source',checked)
    with pytest.raises(ValueError,match='Three exact|Duplicate|threshold-only'):
        bank.derive('reference',names,'3class',protocol,tmp_path/'output')
    assert not (tmp_path/'output').exists()


def historical_fixture(tmp_path,monkeypatch):
    repo,_=protocol_fixture(tmp_path,monkeypatch)
    root=tmp_path/'work/iterative_human_fit/20261031t201300z/kernel_human_comparison'
    producer=repo/'tools/synthetic_bank_producer.py';producer.parent.mkdir(parents=True);producer.write_text('# fixture\n')
    setting=dict(gain=8.,window_ms=1000.,evidence_case='reference-global-temporal')
    rows=[dict(phase='intrinsic_search',source_id='cow/second',noise_level=.68,repeat=0,slot=1,label=0,setting=setting),
          dict(phase='intrinsic_search',source_id='cow/first',noise_level=.68,repeat=0,slot=0,label=0,setting=setting)]
    row_path=save(root/'bank_3class/physical_rows.json',{'coupling-0':rows})
    arrays=dict(choice=np.array([[1,0]],dtype=np.int16),tie=np.array([[False,False]]),timeout=np.array([[False,False]]),
                neural_latency_ms=np.array([[250.,400.]]),confidence_rate_gap_hz=np.array([[2.,3.]]))
    outcomes=root/'bank_3class/views.npz';np.savez_compressed(outcomes,**arrays)
    m=dict(source_proof_sha256='a'*64,human_outcomes_used=False,physical_rows=str(row_path),physical_rows_sha256=sha(row_path),
           outcomes=str(outcomes),outcomes_sha256=sha(outcomes),producer_tool='tools/synthetic_bank_producer.py',code_sha256=sha(producer),
           views=[dict(bank.policies('3class',False)[0],physical_candidate='coupling-0')])
    path=save(root/'bank_3class/manifest.json',m)
    save(root/'review_3class_02/comparison.json',dict(status='verified',task='3class',proof=dict(bank_sha256=sha(path))))
    order=sorted(range(len(rows)),key=lambda i:bank.stimulus_key(rows[i]))
    return [copy.deepcopy(rows[i]) for i in order],{f:a[:,order].copy() for f,a in arrays.items()},dict(proof_sha256='a'*64)


def test_historical_baseline_reproduces_all_fields_after_source_order_alignment(tmp_path,monkeypatch):
    rows,arrays,binding=historical_fixture(tmp_path,monkeypatch)
    proof=bank.verify_historical_reference('3class',rows,arrays,binding)
    assert proof['all_original_baseline_outcomes_reproduced']
    assert len(proof['bank_sha256'])==len(proof['review_sha256'])==64


@pytest.mark.parametrize('field',['choice','neural_latency_ms','confidence_rate_gap_hz'])
def test_a_changed_historical_decision_time_or_confidence_cannot_reuse_the_old_reference(tmp_path,monkeypatch,field):
    rows,arrays,binding=historical_fixture(tmp_path,monkeypatch);arrays[field][0,0]+=1
    with pytest.raises(ValueError,match='baseline outcome'):
        bank.verify_historical_reference('3class',rows,arrays,binding)


@pytest.mark.parametrize('changed',['slot','source_id','label','setting'])
def test_paired_native_slot_image_label_and_physical_setting_are_bound(tmp_path,monkeypatch,changed):
    rows,arrays,binding=historical_fixture(tmp_path,monkeypatch)
    if changed=='setting':rows[0]['setting']['gain']=16.
    elif changed=='source_id':rows[0]['source_id']='cow/unseen'
    else:rows[0][changed]+=1
    with pytest.raises(ValueError,match='order differs|physical input'):
        bank.verify_historical_reference('3class',rows,arrays,binding)


def test_unrelated_historical_native_source_is_rejected(tmp_path,monkeypatch):
    rows,arrays,binding=historical_fixture(tmp_path,monkeypatch);binding['proof_sha256']='b'*64
    with pytest.raises(ValueError,match='historical baseline changed'):
        bank.verify_historical_reference('3class',rows,arrays,binding)
