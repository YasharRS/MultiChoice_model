import numpy as np
import pytest
from tools.native_residual_behavior_inputs import choice_gate,choice_scores,choice_fields,penalty_for_head
from tools.review_native_residual_observers import direct_scores,direct_probabilities


def test_choice_gate_cannot_trade_accuracy_or_bias_for_better_jsd_or_reporting():
    baseline=dict(choice_jsd=.1,accuracy_mae=.2,max_response_bias=.08,tie_fraction=0.,timeout_fraction=.1)
    proposed=dict(baseline,choice_jsd=.05,max_response_bias=.09)
    passed,dif=choice_gate(proposed,baseline,True)
    assert not passed and dif['max_response_bias']>0
    assert choice_gate(baseline,baseline,True)[0]
    assert not choice_gate(baseline,baseline,False)[0]
    with pytest.raises(ValueError):choice_gate(dict(baseline,choice_jsd=float('nan')),baseline,True)


def test_r3_accuracy_uses_actual_fraction_not_modal_response_and_independent_recount_agrees():
    counts=np.eye(3)/3.;p=np.zeros((3,5))
    for c in range(3):p[c,c]=2/3.;p[c,(c+1)%3]=1/3.
    samples=[dict(source_id=str(c),label=c,noise_level=.8) for c in range(3)]
    produced=choice_scores(counts,p,samples,[0,1,2]);checked,fields=direct_scores(counts,p,samples,[0,1,2])
    assert produced['native_expected_balanced_accuracy']==pytest.approx(2/3.)
    assert produced['human_balanced_accuracy']==1.
    assert 'balanced_accuracy' not in produced
    for k,v in checked.items():np.testing.assert_allclose(produced[k],v,rtol=0,atol=1e-12)
    for k,v in fields.items():assert choice_fields(produced,3)[k]==pytest.approx(v)


def test_penalty_is_model_global_zero_at_reference_and_undefined_for_empty_prior():
    w=np.eye(3);assert penalty_for_head(w,w)==0.
    assert penalty_for_head(w,w+.1)>0.
    with pytest.raises(ValueError):penalty_for_head(np.zeros_like(w),w)


def test_independent_r3_recount_rejects_duplicate_streams_or_missing_trials():
    samples=[dict(source_id='cow/a',label=0,noise_level=.68)]
    rows=[]
    for repeat,choice in enumerate((0,1,0)):
        rows.append(dict(index=0,repeat=repeat,split='test_noisy',source_id='cow/a',label=0,noise_level=.68,
            choice=choice,tie=False,timeout=False,native_seed=2026110201,slot=repeat,batch=repeat,
            physical_native_path=dict(ref='owner/private-v1',version=1,batch=repeat,slot=repeat,seed=2026110201)))
    p,_=direct_probabilities(rows,[0],samples,3);np.testing.assert_array_equal(p[0],[2/3.,1/3.,0.,0.,0.])
    with pytest.raises(ValueError):direct_probabilities(rows[:2],[0],samples,3)
    with pytest.raises(ValueError):direct_probabilities(rows+[rows[0]],[0],samples,3)


def test_context_head_must_match_its_own_training_identity_before_any_fit(monkeypatch):
    import tools.native_residual_behavior_inputs as inputs
    proof=dict(original_ownTRAIN_signature='own',pilot_TRAIN_signature='pilot',source_ids=['cow/a'])
    monkeypatch.setattr(inputs,'own_pilot_rows',lambda *args:([{}],proof))
    bank=dict(candidates=[dict(task='3class',head_training_context='source_0',context='source_0__native_residual_rank1',
        candidate=dict(evidence_case='source_0__native_residual_rank1',mapping_sha256='foreign-head'))])
    capsule=dict(contexts={'source_0__native_residual_rank1':dict(mapping_sha256='own-head')})
    with pytest.raises(ValueError,match='ownTRAIN'):
        inputs.context_inputs('3class',dict(fold=0),[],[0],[dict(source_id='cow/a')],{},
            dict(contexts=[dict(name='source_0',TRAIN_proof=proof)]),bank,{},capsule)


def test_live_parent_prevents_fitter_even_with_stale_complete_records():
    from tools.run_native_residual_post_native import ready
    done=dict(status='native_bank_verified')
    assert not ready(done,done,dict(ProcessId=1))
    assert ready(done,done,None)
    with pytest.raises(ValueError):ready(dict(status='needs_review'),done,None)
    with pytest.raises(ValueError):ready(done,dict(status='running'),None)


def test_readout_comes_from_original_task_policy_not_a_shared_gate_assumption():
    from tools.native_residual_behavior_inputs import native_readout_policy
    three=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25)
    four=dict(three,gate_fraction=0.)
    bank=dict(jobs=[dict(task='3class',decision_readout=three),dict(task='4class',decision_readout=four),
                    dict(task='4class',decision_readout=dict(four))])
    assert native_readout_policy(bank,'3class')==three
    assert native_readout_policy(bank,'4class')==four
    bank['jobs'][-1]['decision_readout']['gate_fraction']=.25
    with pytest.raises(ValueError,match='across shards'):native_readout_policy(bank,'4class')
