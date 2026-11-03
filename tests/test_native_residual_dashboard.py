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
    native=tmp_path/'native.json';native.write_text(json.dumps(dict(status='scientific_negative_independently_verified')))
    rows=_residual_stage_progress(dict(folder=str(fits),TRAIN_review=dict(path=str(review)),native_review=dict(path=str(native))))
    assert all(r['status']=='CPU_proxy_verified_native_transfer_rejected' and not r['full_human_fit_acceptance_met'] for r in rows)


def test_all_rejected_choice_cases_are_reviewed_and_keep_five_source_scope(tmp_path):
    from tools.wang_bo_dashboard import _observer_stage_progress
    folder=tmp_path/'reporters';folder.mkdir();task=folder/'3class';task.mkdir()
    (task/'TRAIN_task.json').write_text(json.dumps(dict(status='TRAIN_attempts_terminal',contexts=[dict(models={})]*5)))
    review=tmp_path/'seal.json';review.write_text(json.dumps(dict(status='verified_available_invalid_preserved',
        observer_ledger=dict(path=str((folder/'outer_ledger.json').resolve())),checked=[],invalid=[dict(task='3class')]*5)))
    rows=_observer_stage_progress(dict(folder=str(folder),TRAIN_review=dict(path=str(review)),outer_folds_total=5,arms_per_context=2))
    r=rows[0]
    assert r['independent_review_verified'] and r['outer_folds_total']==r['outer_folds_complete']==5
    assert r['status']=='TRAIN_verified_available_invalid_preserved' and not r['full_human_fit_acceptance_met']


def test_reviewed_negative_native_block_is_not_displayed_as_pending_or_accepted(tmp_path,monkeypatch):
    import tools.wang_bo_dashboard as dashboard
    monkeypatch.setattr(dashboard,'current',lambda root:dict(status='rank1_native_scientific_negative_preserved_stage3_active'))
    row=dict(account='account',status='COMPLETE',version=1,job_spec=dict(current_rank1_native_residual_v29=True))
    value=dashboard.attach(dict(rows=[row]),tmp_path,lambda files:[])
    text=value['context']['research_stage']['name']
    assert 'no head promoted' in text and 'validation pending' not in text
    assert not value['context']['research_stage']['human_goal_complete']
