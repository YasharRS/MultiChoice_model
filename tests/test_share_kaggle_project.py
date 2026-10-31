from copy import deepcopy
import pytest
from tools.share_kaggle_project import viewer_patch,preserved,require_recipient,VIEWER


def test_viewer_grant_keeps_other_people_groups_owner_and_existing_higher_roles():
    before=dict(owner={'user':{'id':1}},bindings=[dict(role=VIEWER,members=[{'group':{'id':40},'isFixed':True},{'user':{'id':2}}]),
        dict(role='CANONICAL_ROLE_EDITOR',members=[{'user':{'id':3}}])])
    patch,missing=viewer_patch(before,[1,2,3,4]);assert missing==[4]
    assert len(patch['bindings'])==1 and patch['bindings'][0]['role']==VIEWER
    after=deepcopy(before);after['bindings'][0]=patch['bindings'][0]
    preserved(before,after,[1,2,3,4]);assert after['bindings'][0]['members'][0]==before['bindings'][0]['members'][0]
    after['bindings'][1]['members']=[]
    with pytest.raises(ValueError,match='preserved'):preserved(before,after,[1,2,3,4])


def test_a_claim_of_shared_access_requires_every_requested_identity():
    before=dict(owner={'user':{'id':1}},bindings=[])
    with pytest.raises(ValueError,match='lack access'):preserved(before,before,[1,2])


def test_account_names_cannot_disguise_another_recipient_id_in_a_plan():
    owner={'user':{'id':1,'avatar':{'userName':'Expected'}}}
    require_recipient('expected',owner,1)
    with pytest.raises(ValueError,match='Recipient ID'):require_recipient('expected',owner,2)
    with pytest.raises(ValueError,match='authenticated'):require_recipient('another',owner,1)
