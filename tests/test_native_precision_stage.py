from contextlib import nullcontext
from pathlib import Path
import json
import pytest
from tools import run_native_precision_stage as stage


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value),encoding='utf-8')


def setup(tmp_path,monkeypatch,ready=True):
    monkeypatch.setattr(stage,'ROOT',tmp_path)
    monkeypatch.setattr(stage,'sha',lambda p:'fixed')
    monkeypatch.setattr(stage,'process',lambda pid:None)
    monkeypatch.setattr(stage,'state_lock',lambda p:nullcontext())
    jobs,state=tmp_path/'jobs.json',tmp_path/'work/deployment.json'
    put(jobs,dict(run_id='registered',jobs=[dict(current_native_precision_R3=True) for _ in range(6)]))
    pointer=tmp_path/'pointer.json';put(pointer,dict(jobs=str(jobs),state=str(state)))
    put(state.parent/'independent_input_preflight_01.json',dict(status='verified_not_submitted',jobs_manifest=dict(sha256='fixed')))
    put(state.parent/'private_source_upload_manifest.json',dict(jobs=[dict(job='artifact',bundle_input=dict(ref='owner/input'),bundle_sha256='fixed')]))
    put(state.parent/'private_sources/artifact.json',dict(status='ready_private_v1' if ready else 'needs_review',ref='owner/input',bundle_sha256='fixed'))
    return pointer,state


def test_unfinished_private_upload_never_dispatches_even_one_notebook(tmp_path,monkeypatch):
    pointer,state=setup(tmp_path,monkeypatch,ready=False)
    monkeypatch.setattr(stage.subprocess,'Popen',lambda *a,**k:pytest.fail('No command before complete private-source proof'))
    result=stage.run(pointer,'api','science',123)
    assert result['status']=='needs_review' and not state.exists() and not result['steps']


def test_ambiguous_submission_failure_is_preserved_and_never_retried(tmp_path,monkeypatch):
    pointer,state=setup(tmp_path,monkeypatch);calls=[]
    class Child:
        pid=42
        def __init__(self,args,**kw):calls.append(args)
        def wait(self,timeout):return 1 if '--action' in calls[-1] and calls[-1][-1]=='submit' else 0
    monkeypatch.setattr(stage.subprocess,'Popen',Child)
    result=stage.run(pointer,'api','science',123)
    assert result['status']=='needs_review' and len(calls)==2
    assert sum(args[-1]=='submit' for args in calls)==1
    with pytest.raises(FileExistsError):stage.run(pointer,'api','science',123)


def test_only_verified_complete_native_bank_reaches_registered_TRAIN_review(tmp_path,monkeypatch):
    pointer,state=setup(tmp_path,monkeypatch);calls=[]
    class Child:
        pid=42
        def __init__(self,args,**kw):calls.append(args)
        def wait(self,timeout):
            if '--action' in calls[-1]:put(state,dict(jobs={}))
            if any('monitor_native_precision.py' in str(a) for a in calls[-1]):
                put(state.parent/'native_controller.json',dict(status='native_bank_verified'))
            return 0
    monkeypatch.setattr(stage.subprocess,'Popen',Child)
    result=stage.run(pointer,'api','science',123)
    assert result['status']=='R3_review_ready_requires_independent_metric_audit'
    assert len(calls)==5 and sum(args[-1]=='submit' for args in calls)==1
    assert 'review_native_precision_choices.py' in str(calls[-1])
    assert result['recurring_scheduler'] is False and not result['human_fit_accepted']
