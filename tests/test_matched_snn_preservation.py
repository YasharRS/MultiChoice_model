from behavioral.pilot.common import write
from tools.follow_matched_snn import ready


def test_controller_cannot_finish_from_running_stale_or_incomplete_publications(tmp_path):
    job=dict(job='snn-3c-stdp', kernel_slug='yasharrs/example')
    manifest=dict(jobs=[job])
    state=dict(jobs={job['job']:dict(ref=job['kernel_slug'],version_number=1,status='RUNNING')})
    path=tmp_path/'artifact_inventory'/('snn-3c-stdp.json')
    write(path,dict(ref=job['kernel_slug'],version_number=1,backup_complete=True))
    assert not ready(state,manifest,tmp_path)
    state['jobs'][job['job']]['status']='COMPLETE'
    assert ready(state,manifest,tmp_path)
    write(path,dict(ref=job['kernel_slug'],version_number=2,backup_complete=True))
    assert not ready(state,manifest,tmp_path)
    write(path,dict(ref=job['kernel_slug'],version_number=1,backup_complete=False))
    assert not ready(state,manifest,tmp_path)
    write(path,dict(ref='other/notebook',version_number=1,backup_complete=True))
    assert not ready(state,manifest,tmp_path)
