"""The controller cannot bypass scientific gates or resubmit prepared stages."""
import sys
from types import SimpleNamespace
import pytest
from tools.run_human_pilot_workflow import Workflow,alive
from behavioral.pilot.common import read,write

def fixture(tmp_path):
    root=tmp_path/'run';root.mkdir()
    args=SimpleNamespace(run_root=root,api_python=sys.executable,cpu_python=sys.executable,wang_python=sys.executable,existing_monitor_pid=None)
    runner=Workflow(args);runner.prepared=tmp_path/'prepared'
    return runner

def test_explicit_workflow_error_status_is_durable(tmp_path):
    w=fixture(tmp_path);w.progress('stopped_without_retry',status='needs_review',error='native bank invalid')
    result=read(w.progress_path)
    assert result['status']=='needs_review' and result['phase']=='stopped_without_retry'
    assert alive(__import__('os').getpid())

def test_prepared_later_stage_can_never_trigger_automatic_resubmission(tmp_path,monkeypatch):
    w=fixture(tmp_path);manifest=w.prepared/'confirm/jobs_manifest.json';write(manifest,{})
    monkeypatch.setattr(w,'command',lambda *a,**k:pytest.fail('No subprocess should be launched'))
    with pytest.raises(FileExistsError,match='no automatic resubmission'):w.submit_new_stage('confirm')

def test_invalid_native_proof_prevents_any_new_stage(tmp_path,monkeypatch):
    w=fixture(tmp_path);proof=w.root/'screen-fixed/verified/comparison.json';write(proof,dict(status='incomplete_or_invalid'))
    state=w.root/'screen-fixed/deployment.json';write(state,{})
    monkeypatch.setattr(w,'command',lambda *a,**k:pytest.fail('An invalid proof must not launch fitting or submit another job'))
    with pytest.raises(ValueError,match='incomplete or stale'):w.collect('screen-fixed')
