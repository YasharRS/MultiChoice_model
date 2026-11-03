from copy import deepcopy
import pytest
from tools.measure_simple_race_proposals import groups,CONTEXTS

def fixture():
    return dict(proposals=[dict(task='3class',context=c,new_proposals=[dict(setting=dict(gain=8.,contrast=.5,bound=16),proposal_origin=c,logical_candidate_id='race-v29-3class-'+c+'-f1',original_ownTRAIN_signature='a'*64,pilot_TRAIN_signature='b'*64)]) for c in sorted(CONTEXTS)])

def test_shared_physics_keeps_all_original_owners_and_never_counts_extra_repeats():
    p=fixture();g=groups(p,'3class');assert len(g)==1 and len(g[0]['owners'])==10
    p['proposals'][0]['new_proposals'][0]['setting']['bound']=17
    changed=groups(p,'3class');assert len(changed)==2 and sum(len(g['owners']) for g in changed)==10

def test_wrong_context_outside_domain_and_missing_partitions_cannot_generate_paths():
    for edit in [dict(proposal_origin='held_subject'),dict(original_ownTRAIN_signature='not-a-training-proof'),dict(setting=dict(gain=200.,contrast=.5,bound=16))]:
        p=fixture();p['proposals'][0]['new_proposals'][0].update(edit)
        with pytest.raises(ValueError):groups(p,'3class')
    p=fixture();p['proposals'].pop()
    with pytest.raises(ValueError):groups(p,'3class')
