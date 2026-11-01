import hashlib,json
from tools.watch_research import paired_learning_progress


def test_paired_fit_progress_is_not_worker_liveness_or_a_completed_review(tmp_path):
    base=tmp_path/'work';folder=base/'analysis';case=folder/'sg';case.mkdir(parents=True)
    (folder/'sg_stage.json').write_text(json.dumps(dict(phase='nested_visual_TRAIN_fit')))
    (case/'progress.json').write_text(json.dumps(dict(outer=2,remaining_seconds=100)))
    config={'fits':{'3class':str(folder)}}
    row=paired_learning_progress(config,base)[0]
    assert row['status']=='progress_recorded' and row['outer_folds_complete']==2
    assert not row['process_liveness_verified'] and not row['human_fit_accepted']
    report=case/'comparison.json';report.write_text(json.dumps(dict(status='complete',outer_folds=[{}, {}, {}, {}, {}])))
    assert paired_learning_progress(config,base)[0]['status']=='progress_recorded'
    review=folder/'sg_review';review.mkdir()
    p=dict(schema='independently_verified_paired_learning_kernel_TRAIN_v1',status='verified',case='sg',
        comparison_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),contexts_replayed=41,normal_equation_fits_checked=369)
    (review/'comparison.json').write_text(json.dumps(p))
    row=paired_learning_progress(config,base)[0]
    assert row['status']=='complete' and row['independent_review_verified']
    report.write_text('{}')
    assert not paired_learning_progress(config,base)[0]['independent_review_verified']


def test_unmanaged_paired_progress_is_not_shown(tmp_path):
    assert not paired_learning_progress({'fits':{'3class':str(tmp_path/'elsewhere')}},tmp_path/'work')
