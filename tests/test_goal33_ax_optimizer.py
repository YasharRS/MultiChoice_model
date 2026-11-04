"""Dispatch snapshots and crash recovery; synthetic state metadata only."""
from copy import deepcopy
import json
from pathlib import Path
import pytest

from tools import goal33_ax_optimizer as wrapper
from behavioral.research import goal33_ax_search as engine


def fake_state(task):
    identity=dict(task=task,context='source_0',head_sha256='a'*64,
        objective_sha256='b'*64,support_sha256='c'*64)
    binding=dict(path='synthetic-never-used',sha256='d'*64)
    return dict(identity=identity,identity_sha256=engine.identity_hash(identity),
        objective_signature_sha256='e'*64,config=deepcopy(engine.DEFAULT_CONFIG),engine=dict(test=True),
        provenance={n:binding for n in ('history_binding','initial_jobs_binding','native_objective_binding','objective_registration')},
        records=[dict(trial_index=i,unit_point=[.3+.1*i]*6,status='pending',method='synthetic-test-only',
            parameter_key=str(i)*64,evaluation_key=str(i)*64,objective=None) for i in range(3)],
        ax_snapshot=dict(synthetic=True))


def test_export_binds_new_identity_immutable_history_not_mutable_live_state(tmp_path,monkeypatch):
    monkeypatch.setattr(wrapper,'check_registration',lambda state:None)
    live=tmp_path/'live.json';wrapper.write(live,fake_state('3class'))
    output=tmp_path/'receipt.json';receipt=wrapper.export_pending([live],output)
    task=receipt['tasks']['3class'];history=wrapper.bound(task['history_binding'])
    assert history['identity_sha256']==task['identity_sha256']
    assert task['ax_state_binding']['path']!=str(live.resolve())
    assert receipt['optimizer']=='Ax' and 'analysis_registration' in receipt
    old_snapshot=wrapper.bound(task['ax_state_binding'])
    changed=wrapper.read(live);changed['records'][0]['status']='valid';wrapper.write(live,changed)
    assert wrapper.bound(task['ax_state_binding'])==old_snapshot
    assert wrapper.bound(task['history_binding'])['records'][0]['status']=='pending'


def test_full_generated_transaction_precedes_any_mutable_state_update(tmp_path,monkeypatch):
    monkeypatch.setattr(wrapper,'check_registration',lambda state:None)
    paths=[]
    for task in ('3class','4class'):
        path=tmp_path/(task+'.json');state=fake_state(task);state['records']=[];wrapper.write(path,state);paths.append(path)
    def ask(state,count):
        out=deepcopy(state);out['records']=fake_state(state['identity']['task'])['records']
        return out,dict(identity=out['identity'],candidates=out['records'])
    monkeypatch.setattr(engine,'ask',ask)
    monkeypatch.setattr(wrapper,'save',lambda *args:(_ for _ in ()).throw(OSError('synthetic disk failure')))
    with pytest.raises(OSError,match='synthetic disk'):wrapper.ask_files(paths,tmp_path/'receipt.json')
    transactions=list((tmp_path/'transactions').glob('*.json'))
    assert len(transactions)==1
    transaction=wrapper.read(transactions[0])
    assert len(transaction['states'])==2 and all(len(v['state']['records'])==3 for v in transaction['states'])
    assert all(wrapper.read(path)['records']==[] for path in paths)
    assert not (tmp_path/'receipt.json').exists()


def test_short_temporary_filename_handles_long_final_snapshot_name(tmp_path):
    parent=tmp_path.resolve()
    if len(str(parent))>184:pytest.skip('Test workspace path is already too long for this boundary fixture')
    if len(str(parent))<184:parent=parent/('x'*(183-len(str(parent))))
    target=parent/('a'*64+'.json')
    wrapper.write(target,dict(synthetic='complete immutable bytes'))
    assert wrapper.read(target)==dict(synthetic='complete immutable bytes')
    assert not list(parent.glob('*.tmp'))
