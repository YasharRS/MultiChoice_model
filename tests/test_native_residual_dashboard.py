import json
from tools.wang_bo_dashboard import _residual_stage_progress


def test_proxy_gate_is_not_shown_as_native_or_human_fit(tmp_path):
    fits=tmp_path/'fits';fits.mkdir();review=tmp_path/'review.json'
    for task in ('3class','4class'):
        p=fits/task;p.mkdir();(p/'TRAIN_task.json').write_text(json.dumps(dict(status='TRAIN_attempts_terminal',contexts=[{}]*5)))
    review.write_text(json.dumps(dict(status='verified',ledger=dict(path=str((fits/'outer_ledger.json').resolve())),
        tasks={t:dict(qualified_source_contexts=5) for t in ('3class','4class')})))
    rows=_residual_stage_progress(dict(folder=str(fits),TRAIN_review=dict(path=str(review))))
    assert len(rows)==2
    for r in rows:
        assert r['proxy_heads_qualified']==5 and r['outer_folds_total']==5
        assert r['calibrations_complete']==0 and r['new_native_paths']==0
        assert not r['full_human_fit_acceptance_met'] and not r['process_liveness_verified']
        assert 'not native Wang' in r['stage'] and 'native_pending' in r['status']
