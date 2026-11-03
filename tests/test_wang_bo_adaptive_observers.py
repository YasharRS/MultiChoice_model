from copy import deepcopy
import pytest
from tools.wang_bo_adaptive_observer_inputs import owned_view,context_arms,CONTEXTS

def bank_fixture():
    views=[];physical=[]
    for task in ('3class','4class'):
        setting=dict(id='shared-'+task,gain=8.);owners=[]
        for context in sorted(CONTEXTS):
            owner=dict(context=context,logical_candidate_id='logical-'+task+'-'+context,original_ownTRAIN_signature='original-'+context,pilot_TRAIN_signature='pilot-'+context)
            owners.append(owner);views.append(dict(task=task,**owner,physical_group_id=setting['id'],candidate=setting,endpoint_path=task+'.jsonl',endpoint_sha256='raw-'+task,readout_eligible=True,native_repeats_per_image=3))
        physical.append(dict(task=task,candidate=setting,owners=owners,endpoint_path=task+'.jsonl',endpoint_sha256='raw-'+task,readout_eligible=True,native_repeats_per_image=3))
    return dict(logical_context_views=views,physical_candidates=physical)

def proof(context):return dict(original_ownTRAIN_signature='original-'+context,pilot_TRAIN_signature='pilot-'+context)

def test_identical_physics_shares_paths_but_never_other_context_adaptive_history():
    b=bank_fixture();a=owned_view(b,'3class','source_0',proof('source_0'));other=owned_view(b,'3class','subject_3',proof('subject_3'))
    assert a['endpoint_sha256']==other['endpoint_sha256'] and a['native_repeats_per_image']==3
    assert a['logical_candidate_id']!=other['logical_candidate_id']
    arms,name,view=context_arms(b,{'shared-3class':{'rows':[{'repeat':0}], 'eligible':True}},'3class','source_0',proof('source_0'),{'reference':{}})
    assert set(arms)=={'reference',a['logical_candidate_id']} and other['logical_candidate_id'] not in arms
    assert name==a['logical_candidate_id'] and view==a

def test_duplicate_owner_foreign_endpoint_and_foreign_TRAIN_scope_are_rejected():
    b=bank_fixture();bad=deepcopy(b);bad['logical_context_views'][0]=deepcopy(bad['logical_context_views'][1])
    with pytest.raises(ValueError):owned_view(bad,'3class','source_0',proof('source_0'))
    bad=deepcopy(b);bad['logical_context_views'][0]['endpoint_sha256']='another-model'
    with pytest.raises(ValueError):owned_view(bad,'3class','source_0',proof('source_0'))
    with pytest.raises(ValueError):owned_view(b,'3class','source_0',proof('subject_0'))
