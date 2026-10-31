import json
from tools.watch_research import linked_readout_progress


def test_new_local_fit_progress_is_visible_without_claiming_live_cpu(tmp_path):
    root=tmp_path/'repo';root.mkdir();base=tmp_path/'work/iterative_human_fit';phase=base/'phase';phase.mkdir(parents=True)
    paths={}
    for task in ('3class','4class'):
        folder=base/task;folder.mkdir();paths[task]=str(folder)
        (folder/'progress.json').write_text(json.dumps(dict(task=task,status='running',phase='outer_training_calibration',fold=2,remaining_seconds=500)))
    (phase/'continuation.json').write_text(json.dumps(dict(
        fixed_R10_observer_recalibration={'fits':{'3class':paths['3class']}},
        memory_timing_human_fit={'fits':{'4class':paths['4class']}})))
    values=linked_readout_progress('phase',root)
    assert {v['task'] for v in values}=={'3class','4class'}
    assert all(v['status']=='progress_recorded' and not v['process_liveness_verified'] for v in values)
