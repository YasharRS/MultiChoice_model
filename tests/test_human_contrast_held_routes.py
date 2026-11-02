import pytest
from tools.compare_human_contrast_observers import route,require_review,CONTEXTS


def test_no_held_scoring_without_separately_sealed_TRAIN_policy():
    with pytest.raises(ValueError):require_review({'status':'running'}, {}, {})
    bad=dict(status='verified',held_evaluation_performed=False,plan={},observer_ledger={},selection=[])
    with pytest.raises(ValueError):require_review(bad,{}, {})
    good=dict(bad,selection=[dict(context=c) for c in CONTEXTS]);assert len(require_review(good,{}, {}))==10


def test_c1_fallback_preserves_the_exact_existing_observer():
    spec={'path':'old','sha256':'old-hash'};entry={'models':{'reference':{'TRAIN_result':spec},'pipeline':{'TRAIN_result':spec}}}
    locked=dict(context='source_1',contrast_fraction=1.,TRAIN_result=spec)
    assert route('source_1','selected',entry,locked,{}, {})==('c1',spec)
    with pytest.raises(ValueError):route('source_1','selected',entry,dict(locked,TRAIN_result={}),{}, {})


def test_contrast_observer_cannot_move_to_a_different_head_or_endpoint():
    spec={'path':'new','sha256':'new-hash'};locked=dict(context='source_0',contrast_fraction=.25,TRAIN_result=spec)
    cases={'cell':dict(context='source_0',contrast_fraction=.25)}
    assert route('source_0','selected',{},locked,cases,{'cell':spec})==('cell',spec)
    with pytest.raises(ValueError):route('source_2','selected',{},locked,cases,{'cell':spec})
    with pytest.raises(ValueError):route('source_0','selected',{},locked,cases,{'cell':{'path':'other'}})
