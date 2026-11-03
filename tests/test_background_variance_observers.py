"""Preserve choice-first fitting, reference ties and original ownTRAIN scope."""
from pathlib import Path
from copy import deepcopy
import json
import pytest
from tools.fit_native_step_observers import fit_variant
from tools.review_background_variance_observers import choose
from tools import background_variance_behavior_inputs as inputs
from tools import fit_background_variance_observers as fitting


@pytest.mark.parametrize('native,choice',[(False,False),(True,False)])
def test_rejected_physical_or_choice_case_never_calls_observer(native,choice):
    def forbidden(*a,**k):raise AssertionError('Rejected choices received a behavioral fit')
    info=dict(native_eligible=native,choice_gate_passed=choice,native_endpoint={'path':'actual'},candidate={'id':'bgvar-2'})
    result=fit_variant(info,{},Path('unused'),{},lambda d:None,calibrator=forbidden)
    assert not result['calibration_performed'] and result['v29_objective'] is None


def model(value,status='TRAIN_calibration_locked'):
    return dict(status=status,v29_objective=dict(total=value),adapter_penalized_J=value)


def test_reference_wins_exact_ties_and_unconverged_model_cannot_win():
    models=dict(reference=model(1.),**{'bgvar-1p5':model(1.),'bgvar-2':model(.1,'invalid_calibration_preserved')})
    assert choose(models)['selected_arm']=='reference'
    models['bgvar-1p5']=model(.9);models['bgvar-2']=model(.9)
    assert choose(models)['selected_arm']=='bgvar-1p5'


def test_partial_canary_bank_cannot_be_used_as_complete_behavior_bank(tmp_path,monkeypatch):
    path=tmp_path/'bank.json';path.write_text(json.dumps(dict(schema='native_background_variance_R3_bank_v29',status='incomplete_or_invalid')))
    monkeypatch.setattr(inputs,'reference_inputs',lambda *a:(None,[],[],None,None))
    with pytest.raises(ValueError):inputs.checked_inputs(dict(prospective_native_bank=str(path)), '3class',path)


def test_original_reference_bank_contract_has_all_contexts_without_new_fitting():
    root=Path(__file__).resolve().parents[1]
    policy=json.loads((root/'research/WANG_BACKGROUND_VARIANCE_BEHAVIORAL_POLICY_20261103_v29.json').read_text())
    for task in ('3class','4class'):
        protocol,ids,samples,reference,old=inputs.reference_inputs(policy,task)
        assert len(ids)==60*int(task[0]) and len(old['contexts'])==10
        assert {c['name'] for c in old['contexts']}==inputs.CONTEXTS
        assert all(c['models']['reference']['status']=='TRAIN_calibration_locked' for c in old['contexts'])
        assert all(r['repeat'] in (0,1,2) for r in reference['rows'])


def test_registration_uses_explicit_fresh_destination_without_overwriting_previous(tmp_path):
    policy=tmp_path/'policy.json';destination=tmp_path/'fresh.json'
    original=Path(__file__).resolve().parents[1]/'research/WANG_BACKGROUND_VARIANCE_BEHAVIORAL_POLICY_20261103_v29.json'
    policy.write_bytes(original.read_bytes())
    value=fitting.register(policy,destination)
    before=destination.read_bytes()
    assert value['policy']==inputs.bind(policy)
    with pytest.raises(FileExistsError):fitting.register(policy,destination)
    assert destination.read_bytes()==before


def test_unregistered_collector_cannot_supply_a_bank(tmp_path,monkeypatch):
    path=tmp_path/'bank.json';path.write_text('{}')
    monkeypatch.setattr(inputs,'reference_inputs',lambda *a:(None,[],[],None,None))
    with pytest.raises(ValueError,match='Explicit reviewed native collector'):
        inputs.checked_inputs(dict(prospective_native_bank=str(path),native_collector='unreviewed.py'),'3class',path)
