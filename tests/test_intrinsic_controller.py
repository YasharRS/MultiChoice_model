"""No duplicate pushes or new proposals before exact native preservation/proof."""
from types import SimpleNamespace
import pytest
from behavioral.pilot.common import write
from tools import run_wang_intrinsic_search as controller


def runner(tmp_path,monkeypatch):
    monkeypatch.setattr(controller,'ROOT',tmp_path/'repo')
    return controller.Search(SimpleNamespace(round_id='round',max_seconds=100))


def test_prepared_stage_never_submits_again(tmp_path,monkeypatch):
    r=runner(tmp_path,monkeypatch);jobs,state=r.paths('b1');jobs.parent.mkdir(parents=True)
    monkeypatch.setattr(r,'command',lambda *a,**k:pytest.fail('No command allowed'))
    with pytest.raises(FileExistsError,match='no automatic resubmission'):r.submit_new('b1',['s1','s2'],0)


def test_native_completion_needs_exact_version_full_backup_and_local_proof(tmp_path,monkeypatch):
    r=runner(tmp_path,monkeypatch);jobs,state=r.paths('s2');job=dict(job='native',kernel_slug='owner/slug')
    write(jobs,dict(run_id='round-s2',jobs=[job]));actual=dict(status='RUNNING',ref='owner/slug',version_number=1)
    write(state,dict(run_id='round-s2',jobs={'native':actual}));assert not r.completed('s2')
    actual['status']='COMPLETE';actual['version_number']=2
    write(state,dict(run_id='round-s2',jobs={'native':actual}))
    with pytest.raises(ValueError,match='exact submitted'):r.completed('s2')
    actual['version_number']=1;write(state,dict(run_id='round-s2',jobs={'native':actual}))
    write(state.parent/'artifact_inventory/native.json',dict(backup_complete=False));assert not r.completed('s2')
    write(state.parent/'artifact_inventory/native.json',dict(backup_complete=True,ref='owner/slug',version_number=1))
    write(state.parent/'postprocess.json',dict(status='complete'))
    write(state.parent/'verified/comparison.json',dict(status='invalid'))
    with pytest.raises(ValueError,match='Unverified native'):r.completed('s2')


def test_joint_driver_never_resubmits_an_existing_deployment(tmp_path):
    from tools.run_joint_wang_stage import main
    state=tmp_path/'deployment.json';write(state,dict(unknown_push_outcome=True))
    with pytest.raises(FileExistsError,match='never resubmit'):
        main(SimpleNamespace(round_id='no-mutations-unit-test',state=state))
