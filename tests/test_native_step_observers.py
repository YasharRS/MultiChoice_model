from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pytest
from tools.native_step_behavior_inputs import validate_candidate_scope,native_readout_policy,choice_gate
from tools.fit_native_step_observers import fit_variant
from tools.review_native_step_observers import choose_ownTRAIN


def models():
    return dict(reference=dict(status='TRAIN_calibration_locked',v29_objective=dict(total=1.)),
        **{'native-step-g025':dict(status='choice_guard_failed',adapter_penalized_J=None),
           'native-step-g050':dict(status='choice_guard_failed',adapter_penalized_J=None)})


def test_scope_requires_every_owned_task_fold_amplitude_once():
    bank=dict(candidates=[dict(task=t,head_training_context='source_'+str(i),step_gamma=g)
        for t in ('3class','4class') for i in range(5) for g in (.25,.5)])
    validate_candidate_scope(bank)
    missing=deepcopy(bank);missing['candidates'].pop()
    with pytest.raises(ValueError):validate_candidate_scope(missing)
    duplicate=deepcopy(bank);duplicate['candidates'][-1]=duplicate['candidates'][0]
    with pytest.raises(ValueError):validate_candidate_scope(duplicate)
    foreign=deepcopy(bank);foreign['candidates'][-1]['head_training_context']='source_5'
    with pytest.raises(ValueError):validate_candidate_scope(foreign)


def test_original_task_readout_and_choice_guard_remain_separate():
    bank=dict(jobs=[dict(task='3class',decision_readout=dict(gate_fraction=.25)),
                    dict(task='4class',decision_readout=dict(gate_fraction=0.))])
    assert native_readout_policy(bank,'3class')['gate_fraction']==.25
    assert native_readout_policy(bank,'4class')['gate_fraction']==0.
    old=dict(choice_jsd=.1,accuracy_mae=.1,max_response_bias=.1,tie_fraction=0.,timeout_fraction=0.)
    assert not choice_gate(dict(old,choice_jsd=.05,max_response_bias=.11),old,True)[0]


@pytest.mark.parametrize('eligible,choice_ok',[(False,False),(True,False)])
def test_rejected_choices_never_call_time_confidence_fitter(tmp_path,eligible,choice_ok):
    info=dict(native_eligible=eligible,choice_gate_passed=choice_ok,native_endpoint=dict(path='native'),candidate=dict(id='candidate'))
    def forbidden(*args,**kwargs):raise AssertionError('A failed choice gate must not start a fit')
    r=fit_variant(info,{},tmp_path,{},lambda fields:None,forbidden)
    assert r['v29_objective'] is None and r['adapter_penalized_J'] is None and not r['calibration_performed']


@pytest.mark.parametrize('status,valid',[('TRAIN_calibration_locked',True),('invalid_calibration_preserved',False)])
def test_reporting_convergence_controls_score_and_four_class_alignment(tmp_path,status,valid):
    folder=tmp_path/'fit';folder.mkdir()
    info=dict(native_eligible=True,choice_gate_passed=True,native_endpoint=dict(path='native'),candidate=dict(id='candidate'),
        train=[],native=[],task_choices=4,head_complexity_penalty=.02)
    seen=[]
    def fake(train,native,k,fold,path,**kwargs):
        seen.append(k);value=dict(status=status,v29_objective=dict(total=.8))
        (path/'TRAIN_result.json').write_text(json.dumps(value));return value
    r=fit_variant(info,{},folder,dict(per_fit_watchdog_seconds={},confidence_max_nfev=2000),lambda fields:None,fake)
    assert seen==[4] and r['calibration_performed']
    if valid:assert r['adapter_penalized_J']==pytest.approx(.82)
    else:assert r['adapter_penalized_J'] is None and r['v29_objective'] is None


def test_reference_wins_ties_and_invalid_reporter_cannot_win():
    m=models();m['native-step-g025']=dict(status='invalid_calibration_preserved',adapter_penalized_J=.001)
    m['native-step-g050']=dict(status='TRAIN_calibration_locked',adapter_penalized_J=1.)
    assert choose_ownTRAIN(m)['selected_arm']=='reference'
    m['native-step-g050']['adapter_penalized_J']=.9
    assert choose_ownTRAIN(m)['selected_arm']=='native-step-g050'
    m['native-step-g025']=dict(status='TRAIN_calibration_locked',adapter_penalized_J=.9)
    assert choose_ownTRAIN(m)['selected_arm']=='native-step-g025'
    m['reference']['status']='invalid_missing_behavioral_support'
    with pytest.raises(ValueError):choose_ownTRAIN(m)


def test_foreign_gamma_cannot_enter_own_context_before_fitting(monkeypatch):
    import tools.native_step_behavior_inputs as module
    proof=dict(original_ownTRAIN_signature='own',pilot_TRAIN_signature='pilot',source_ids=['a'])
    monkeypatch.setattr(module,'own_pilot_rows',lambda *args:([{}],proof))
    name='source_0__native_step_g025'
    bank=dict(candidates=[dict(task='3class',head_training_context='source_0',step_gamma=.25,context=name,
        candidate=dict(evidence_case=name,mapping_sha256='head'))])
    capsule=dict(contexts={name:dict(gamma=.5,gamma_id='g050')})
    with pytest.raises(ValueError,match='ownTRAIN'):
        module.context_inputs('3class',dict(fold=0),[],[0],[dict(source_id='a')],{},
            dict(contexts=[dict(name='source_0',TRAIN_proof=proof)]),bank,{},capsule,.25)
    with pytest.raises(ValueError,match='registered'):
        module.context_inputs('3class',dict(fold=0),[],[],[],{},{},{},{},{},1.)


def test_nonfinite_converged_report_cannot_become_a_valid_score(tmp_path):
    info=dict(native_eligible=True,choice_gate_passed=True,native_endpoint={},candidate={},
        train=[],native=[],task_choices=3,head_complexity_penalty=.01)
    def invalid(*args,**kwargs):return dict(status='TRAIN_calibration_locked',v29_objective=dict(total=float('nan')))
    with pytest.raises(ValueError,match='finite'):
        fit_variant(info,{},tmp_path,dict(per_fit_watchdog_seconds={},confidence_max_nfev=2000),lambda fields:None,invalid)


def test_saved_completion_cannot_bypass_live_native_parent_barrier():
    from tools.run_native_step_post_native import ready
    complete=dict(status='native_bank_verified')
    assert not ready(complete,complete,dict(ProcessId=3248))
    assert ready(complete,complete,None)
    with pytest.raises(ValueError):ready(dict(status='needs_review'),complete,None)
