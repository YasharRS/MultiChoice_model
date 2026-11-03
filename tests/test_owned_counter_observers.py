from copy import deepcopy
import pytest
from tools.owned_counter_observer_inputs import owned

def fixture():
    owners=[dict(context=c,logical_candidate_id='race-v29-3class-'+c+'-f1',original_ownTRAIN_signature='original-'+c,pilot_TRAIN_signature='pilot-'+c) for c in ('source_0','source_1')]
    return {'shared':dict(group=dict(id='shared',setting=dict(gain=8.,contrast=.5,bound=16),owners=owners),rows=[dict(repeat=0)])}

def proof(c):return dict(original_ownTRAIN_signature='original-'+c,pilot_TRAIN_signature='pilot-'+c)

def test_identical_counter_physics_does_not_grant_foreign_training_or_extra_paths():
    p=fixture();name,item=owned(p,'3class','source_0',proof('source_0'))
    assert name=='race-v29-3class-source_0-f1' and len(item['rows'])==1
    with pytest.raises(ValueError):owned(p,'3class','source_0',proof('source_1'))
    with pytest.raises(ValueError):owned(p,'3class','subject_0',proof('source_0'))
    bad=deepcopy(p);bad['duplicate']=deepcopy(bad['shared'])
    with pytest.raises(ValueError):owned(bad,'3class','source_0',proof('source_0'))
