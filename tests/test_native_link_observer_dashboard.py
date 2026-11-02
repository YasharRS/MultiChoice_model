import json
from tools.watch_research import native_link_observer_progress


def test_pipeline_wait_or_completed_calibration_never_claims_human_acceptance(tmp_path):
    base=tmp_path/'pooled_human_fit_20261101';base.mkdir();controller=base/'controller.json';controller.write_text(json.dumps(dict(status='running',phase='waiting_independent_native_bank')))
    fits=base/'fits';config=dict(native_link_observers=dict(controller=str(controller),fits=str(fits)))
    rows=native_link_observer_progress(config,tmp_path)
    assert len(rows)==2 and {r['calibrations_total'] for r in rows}=={20}
    assert not any(r['human_fit_accepted'] or r['fit_complete'] or r['process_liveness_verified'] for r in rows)
    p=fits/'source';p.mkdir(parents=True);(p/'TRAIN_task.json').write_text(json.dumps(dict(status='TRAIN_observers_locked',contexts=[])))
    rows=native_link_observer_progress(config,tmp_path)
    assert rows[0]['fit_complete'] and not rows[0]['independent_review_verified'] and not rows[0]['human_fit_accepted']


def test_pipeline_outside_managed_workspace_is_ignored(tmp_path):
    assert native_link_observer_progress(dict(native_link_observers=dict(controller=str(tmp_path/'outside.json'),fits=str(tmp_path/'fits'))),tmp_path)==[]
