import copy
import pytest
from tools.compare_mean_confidence_transfer import require_TRAIN_review


def proof():
    return dict(status='verified',all40context_arm_views_verified=True,held_evaluation_performed=False,plan={'sha256':'plan'},ledger={'sha256':'ledger'},
        selection=[dict(task=t,context=f'{g}_{i}',arm=a,selected='M0') for t in ('3class','4class') for g in ('source','subject') for i in range(5) for a in ('reference','pipeline')])


def test_complete_verified_TRAIN_routes_are_required():
    p=proof();require_TRAIN_review(p,p['plan'],p['ledger'])
    p['selection'][-1]=p['selection'][0]
    with pytest.raises(ValueError):require_TRAIN_review(p,p['plan'],p['ledger'])


@pytest.mark.parametrize('field,value',[('status','pending'),('held_evaluation_performed',True),('all40context_arm_views_verified',False)])
def test_pending_or_incomplete_review_cannot_open_held_scoring(field,value):
    p=proof();p[field]=value
    with pytest.raises(ValueError):require_TRAIN_review(p,p['plan'],p['ledger'])


def test_review_of_another_fit_plan_cannot_authorize_held_scoring():
    p=proof()
    with pytest.raises(ValueError):require_TRAIN_review(p,{'sha256':'other'},p['ledger'])
