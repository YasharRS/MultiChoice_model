import json
import pytest
import tools.fit_nmda_full_TRAIN_observers as fitter
from tools.review_nmda_full_TRAIN_observers import verify_one
from tools.nmda_train_confirmation_api import bind


def setup_policy(monkeypatch, qualified, guards):
    meta=lambda p:dict(path=str(p),sha256=str(p))
    policy=dict(primary_confidence='M1',max_fit_processes=2)
    choices=dict(registration=meta('policy'),native_bank=meta('bank'),cases=[dict(
        cell='K3_H75',reference_cell='K3_H100',
        eligible_for_matched_TRAIN_observer_calibration=qualified,
        native_controls_eligible=True,choice_guards=guards)])
    proof=dict(status='verified',producer_report=meta('choices'),registration=meta('policy'),
        checked=[dict(cell='K3_H75',eligible_for_matched_TRAIN_observer_calibration=qualified)])
    records=dict(policy=policy,choices=choices,review=proof)
    monkeypatch.setattr(fitter,'read',lambda p:records[p])
    monkeypatch.setattr(fitter,'bind',meta)
    monkeypatch.setattr(fitter,'inputs',lambda *args:({}, {}, {}, {}, {}))
    return policy,proof


def test_failed_choice_cannot_be_rescued_by_new_confidence_maps(monkeypatch):
    setup_policy(monkeypatch,False,dict(choice_jsd=False))
    assert fitter.prepared('policy','choices','review')[-2:]==([],[])
    setup_policy(monkeypatch,True,dict(choice_jsd=False))
    with pytest.raises(ValueError,match='No reporter rescue'):
        fitter.prepared('policy','choices','review')


def test_valid_comparison_requires_both_fresh_full_support_cells(monkeypatch):
    policy,_=setup_policy(monkeypatch,True,dict(choice_jsd=True))
    assert fitter.prepared('policy','choices','review')[-2:]==(['K3_H75'],['K3_H100','K3_H75'])
    policy['primary_confidence']='histogram'
    with pytest.raises(ValueError,match='observer freedom'):
        fitter.prepared('policy','choices','review')


def test_old_135_image_calibration_is_rejected_for_full_420_support(tmp_path):
    path=tmp_path/'TRAIN_result.json'
    path.write_text(json.dumps(dict(status='TRAIN_calibration_locked',native_paths=405,human_TRAIN_rows=2700)))
    with pytest.raises(ValueError,match='Support or observer freedom'):
        verify_one(tmp_path,bind(path),[None]*8400,[None]*1260,{},3)
