"""Offline handoff tests. No account, remote job or numerical fit is used."""
from pathlib import Path
from unittest.mock import Mock

import pytest

from tools import execute_prepared_temporal_run as wrapper
from tools.kaggle_parallel_vision import write_json
from tools.protected_kinetic_api import bind, read


@pytest.fixture
def handoff(tmp_path, monkeypatch):
    root=tmp_path/'repo';root.mkdir()
    work=tmp_path/'work';work.mkdir()
    native=work/'native';native.mkdir()
    monkeypatch.setattr(wrapper,'ROOT',root)
    def save(path,value):
        write_json(path,value)
        return bind(path)
    registration=save(root/'registration.json',dict(schema='offline-fixture'))
    jobs=save(root/'jobs.json',dict(schema='offline-fixture'))
    state=save(native/'deployment.json',dict(jobs={}))
    preparation=save(native/'preparation.json',dict(registration=registration,jobs_manifest=jobs,state=state))
    review=save(native/'secondary_offline_input_review_01.json',dict(status='verified_not_submitted'))
    receipt=work/'execution/products/native_preparation.json'
    value=dict(schema='goal37_temporal_preparation_product_v1',status='prepared_and_reviewed',
               registration=registration,jobs_manifest=jobs,preparation=preparation,independent_review=review)
    save(receipt,value)
    calls=[]
    def run(path):
        calls.append(path)
        # This mock stands in for the native controller's separate physical,
        # registration, source, quota and submission reconciliation gates.
        proofs={}
        for name in ('native_bank','choice_review','observer_review'):
            proofs[name]=save(native/(name+'.json'),dict(status='verified',human_fit_accepted=False))
        save(native/'goal37_temporal_controller.json',dict(status='TRAIN_review_ready',**proofs))
        return 0
    mock=Mock(side_effect=run)
    monkeypatch.setattr(wrapper,'run',mock)
    return dict(root=root,work=work,native=native,receipt=receipt,value=value,save=save,
                output=work/'execution/products/native_result.json',calls=calls,run=mock)


def test_success_binds_registered_receipt_and_verified_native_outputs(handoff):
    assert wrapper.execute(handoff['receipt'],handoff['output'])==0
    result=read(handoff['output'])
    assert result['status']=='TRAIN_review_ready' and result['goal_complete'] is False
    assert result['preparation_receipt']==bind(handoff['receipt'])
    assert result['controller']==bind(handoff['native']/'goal37_temporal_controller.json')
    for key in ('native_bank','choice_review','observer_review'):
        assert result[key]==bind(handoff['native']/(key+'.json'))
    assert handoff['calls']==[handoff['native']/'preparation.json']
    with pytest.raises(FileExistsError,match='Preserve'):
        wrapper.execute(handoff['receipt'],handoff['output'])
    assert len(handoff['calls'])==1


@pytest.mark.parametrize('change',['schema','status','manifest','registration','review_bytes','preparation_bytes','outside'])
def test_invalid_handoff_cannot_reach_native_controller(handoff,change):
    value=handoff['value'];output=handoff['output']
    if change in ('schema','status'):value[change]='invalid'
    elif change=='manifest':value['jobs_manifest']=dict(path='other',sha256='other')
    elif change=='registration':value['registration']=dict(path='other',sha256='other')
    elif change=='review_bytes':Path(value['independent_review']['path']).write_text('changed')
    elif change=='preparation_bytes':Path(value['preparation']['path']).write_text('changed')
    else:output=handoff['root']/'outside.json'
    handoff['save'](handoff['receipt'],value)
    with pytest.raises(ValueError):wrapper.execute(handoff['receipt'],output)
    handoff['run'].assert_not_called()
    assert not output.exists()


def test_terminal_failure_preserves_status_and_nonzero_exit_without_goal_success(handoff):
    def failed(path):
        write_json(handoff['native']/'goal37_temporal_controller.json',dict(status='needs_cause_review'))
        return 2
    handoff['run'].side_effect=failed
    assert wrapper.execute(handoff['receipt'],handoff['output'])==2
    result=read(handoff['output'])
    assert result['status']=='needs_cause_review' and result['exit_code']==2
    assert result['goal_complete'] is False and 'native_bank' not in result


def test_returned_artifact_sha_is_checked_before_result_is_written(handoff):
    def inconsistent(path):
        artifact=handoff['native']/'native_bank.json'
        handoff['save'](artifact,dict(status='verified'))
        proof=bind(artifact)
        artifact.write_text('changed after the controller returned its proof')
        write_json(handoff['native']/'goal37_temporal_controller.json',dict(status='TRAIN_review_ready',native_bank=proof))
        return 0
    handoff['run'].side_effect=inconsistent
    with pytest.raises(ValueError,match='changed'):
        wrapper.execute(handoff['receipt'],handoff['output'])
    assert not handoff['output'].exists()
