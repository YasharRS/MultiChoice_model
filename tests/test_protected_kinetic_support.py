from copy import deepcopy
import pytest
from tools.prepare_protected_kinetic_image_scope import support


def rows():
    return [dict(task='3class',split='test_noisy',index=i,repeat=r,source_id='cow/source',label=0,
                 noise_level=n,slot=(i+r)%20,expected_slot=(i+r)%20,native_seed=2026110201,
                 physical_native_path=dict(ref='owner/original',version=1,batch=2,slot=(i+r)%20,seed=2026110201),
                 choice=999,L_s=999) for i,n in enumerate((.68,.74,.8,.86,.92)) for r in range(3)]


def test_freezes_only_metadata_not_outcomes_and_preserves_stream_slots():
    r=support(rows(),set(range(5)),{'cow/source'},'3class')
    assert len(r)==15 and all('choice' not in x and 'L_s' not in x for x in r)
    changed=rows()
    for row in changed:row['choice']=-123;row['L_s']=-888
    assert support(changed,set(range(5)),{'cow/source'},'3class')==r


def test_held_source_or_missing_repeat_cannot_enter_cached_support():
    with pytest.raises(ValueError,match='held'):support(rows(),set(range(5)),{'different-source'},'3class')
    with pytest.raises(ValueError,match='Complete'):support(rows()[:-1],set(range(5)),{'cow/source'},'3class')


def test_repeated_physical_slot_or_duplicate_path_is_rejected():
    changed=rows();changed[1]['slot']=changed[0]['slot'];changed[1]['expected_slot']=changed[0]['slot']
    changed[1]['physical_native_path']['slot']=changed[0]['slot']
    with pytest.raises(ValueError,match='distinctslots'):support(changed,set(range(5)),{'cow/source'},'3class')
    changed=rows();changed.append(deepcopy(changed[0]))
    with pytest.raises(ValueError,match='Duplicate'):support(changed,set(range(5)),{'cow/source'},'3class')


def test_cross_repeat_label_or_actual_slot_misalignment_is_rejected():
    changed=rows();changed[1]['label']=1
    with pytest.raises(ValueError,match='Complete'):support(changed,set(range(5)),{'cow/source'},'3class')
    changed=rows();changed[1]['physical_native_path']['slot']=19
    with pytest.raises(ValueError,match='slot/seed'):support(changed,set(range(5)),{'cow/source'},'3class')
