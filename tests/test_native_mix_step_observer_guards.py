from pathlib import Path
import pytest
from tools.seal_nmda_charge_image_review import write_new,meta


def fixture(tmp_path,qualified):
    choice_policy=tmp_path/'choice_policy.json';write_new(choice_policy,{})
    names=['K4-native-mix-step-p'+str(i) for i in range(3)]
    cases=[]
    for name in names:
        guards={k:True for k in ('choice_jsd','accuracy_mae','max_response_bias','tie_fraction','timeout_fraction')}
        if name not in qualified:guards['choice_jsd']=False
        cases.append(dict(id=name,choice_guards=guards,native_controls_eligible=True,
            eligible_for_matched_TRAIN_observer_calibration=name in qualified))
    scope=dict(pilot_TRAIN_signature='pilot-signature',native_controls_eligible={n:True for n in names})
    bank=dict(path='unparsed-native-bank',sha256='fake-mocked-bank')
    choices=tmp_path/'choices.json';write_new(choices,dict(registration=meta(choice_policy),native_bank=bank,cases=cases,scope=scope))
    review=tmp_path/'review.json';write_new(review,dict(status='verified',producer=meta(choices),
        registration=meta(choice_policy),native_bank=bank,cases=cases,scope=scope))
    policy=tmp_path/'policy.json';write_new(policy,dict(choice_policy=meta(choice_policy),primary_confidence='M1',max_fit_processes=2,source_sha256={}))
    return policy,choices,review,scope


def test_no_qualified_points_cannot_reconstruct_or_fit_human_targets(tmp_path,monkeypatch):
    import tools.fit_class_mix_step_observers as module
    policy,choices,review,scope=fixture(tmp_path,set())
    monkeypatch.setattr(module,'inputs',lambda *a:pytest.fail('No target parsing after failed native choices'))
    with pytest.raises(ValueError,match='no observer rescue'):module.prepared(policy,choices,review)


def test_only_qualified_cells_and_same_support_reference_enter_fit_queue(tmp_path,monkeypatch):
    import tools.fit_class_mix_step_observers as module
    policy,choices,review,scope=fixture(tmp_path,{'K4-native-mix-step-p1'})
    native={n:[] for n in ('reference','K4-native-mix-step-p0','K4-native-mix-step-p1','K4-native-mix-step-p2')}
    monkeypatch.setattr(module,'inputs',lambda *a:({}, {}, {}, [], native, {}, scope))
    result=module.prepared(policy,choices,review)
    assert result[-2]==['K4_STEP1']
    assert result[-1]==['K4_W100','K4_STEP1']
    assert all('K3' not in name for name in result[-1])


def test_mismatched_native_control_scope_cannot_promote_a_point(tmp_path,monkeypatch):
    import json
    import tools.fit_class_mix_step_observers as module
    policy,choices,review,scope=fixture(tmp_path,{'K4-native-mix-step-p1'})
    c=json.loads(choices.read_text());c['scope']['native_controls_eligible']['K4-native-mix-step-p1']=False
    choices.write_text(json.dumps(c))
    r=json.loads(review.read_text());r['producer']=meta(choices);r['scope']=c['scope'];review.write_text(json.dumps(r))
    monkeypatch.setattr(module,'inputs',lambda *a:pytest.fail('Inconsistent controls must stop before target parsing'))
    with pytest.raises(ValueError,match='control eligibility'):module.prepared(policy,choices,review)
