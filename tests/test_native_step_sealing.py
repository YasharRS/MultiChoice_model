from copy import deepcopy
import numpy as np
import pytest
from tools.seal_native_step_behavior import trajectory


def reviews():
    current=dict(status='verified_available_invalid_preserved',held_evaluation_performed=False,new_fits=False,choice_recounts=[])
    previous=deepcopy(current)
    for task in ('3class','4class'):
        k=int(task[0]);matrix=np.tile(np.r_[np.full(k,1/k),0.,0.],(5*k,1)).tolist()
        raw=dict(choice_jsd=.02,accuracy_mae=.03,human_balanced_accuracy=1/k,
            native_expected_balanced_accuracy=1/k,human_matrix=matrix,model_matrix=matrix,
            groups=[[noise,label] for noise in (.68,.74,.80,.86,.92) for label in range(k)],
            unique_fraction=1.,tie_fraction=0.,timeout_fraction=0.)
        for i in range(5):
            item=dict(task=task,context='source_'+str(i),native_eligible=True,choice_gate_passed=False,
                raw=dict(candidate=deepcopy(raw),reference=deepcopy(raw)))
            previous['choice_recounts'].append(deepcopy(item))
            for g in (.25,.5):current['choice_recounts'].append(dict(deepcopy(item),gamma=g))
    return current,previous


def test_scope_preserves_actual_gamma_controls_without_treating_contexts_as_trials():
    current,previous=reviews();records=trajectory(current,previous)
    assert len(records)==40 and {r['gamma'] for r in records}=={0.,.25,.5,1.}
    assert all(r['choice_gate_passed']==(r['gamma']==0.) for r in records)
    assert {r['scope'] for r in records}=={'overlapping_source_ownTRAIN_pilot_R3_not_held'}


@pytest.mark.parametrize('change',('missing','duplicate','foreign','held','producer'))
def test_incomplete_or_unreviewed_scope_cannot_be_sealed(change):
    current,previous=reviews()
    if change=='missing':current['choice_recounts'].pop()
    elif change=='duplicate':current['choice_recounts'][-1]=deepcopy(current['choice_recounts'][0])
    elif change=='foreign':current['choice_recounts'][0]['context']='subject_0'
    elif change=='held':current['held_evaluation_performed']=True
    else:current['status']='TRAIN_attempts_terminal'
    with pytest.raises(ValueError):trajectory(current,previous)


def test_changed_reference_or_human_target_cannot_be_compared_as_a_paired_amplitude():
    current,previous=reviews();current['choice_recounts'][0]['raw']['reference']['choice_jsd']+=.01
    with pytest.raises(AssertionError):trajectory(current,previous)
    current,previous=reviews();current['choice_recounts'][0]['raw']['candidate']['human_matrix'][0][0]+=.01
    with pytest.raises(AssertionError):trajectory(current,previous)
