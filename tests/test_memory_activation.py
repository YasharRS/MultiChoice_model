import pytest
from behavioral.pilot.common import write
from tools.activate_memory_native_stage import active_account_jobs


def test_active_gpu_work_prevents_implicit_double_reservation_and_unknown_identity_is_not_ignored(tmp_path):
    root=tmp_path/'repo';manifest=root/'dist/kaggle_parallel_vision/phase-a/jobs_manifest.json';state=tmp_path/'work/kaggle_parallel_vision/phase-a/deployment.json'
    write(manifest,dict(run_id='phase-a',jobs=[dict(job='native',account='owner',kernel_slug='owner/native')]))
    write(state,dict(jobs={'native':dict(ref='owner/native',version_number=1,status='RUNNING')}))
    assert active_account_jobs('phase','owner',root)==[dict(ref='owner/native',version=1,status='RUNNING')]
    write(state,dict(jobs={'native':dict(ref='owner/native',version_number=1,status='COMPLETE')}))
    assert active_account_jobs('phase','owner',root)==[]
    write(state,dict(jobs={'native':dict(ref='wrong/native',version_number=1,status='RUNNING')}))
    with pytest.raises(ValueError):active_account_jobs('phase','owner',root)
