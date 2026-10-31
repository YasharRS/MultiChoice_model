import json,hashlib
from pathlib import Path
from tools.watch_research import linked_readout_progress


def test_verified_visual_screen_stays_separate_from_human_fit(tmp_path):
    root=tmp_path/'repo';root.mkdir()
    base=tmp_path/'work/iterative_human_fit/phase';study=base/'kernel';study.mkdir(parents=True)
    report=study/'comparison.json';report.write_text(json.dumps(dict(status='complete',outer_folds=[{}]*5)))
    (study/'progress.json').write_text(json.dumps(dict(task='3class',status='complete')))
    review=base/'review.json';review.write_text(json.dumps(dict(status='verified',contexts_replayed=41,
        comparison_sha256=hashlib.sha256(report.read_bytes()).hexdigest())))
    (base/'continuation.json').write_text(json.dumps(dict(kernel_control=dict(fits={'3class':str(study)},reviews={'3class':str(review)}))))
    values=linked_readout_progress('phase',root)
    assert len(values)==1 and values[0]['status']=='complete'
    assert values[0]['independent_review_verified']
    assert not values[0]['human_fit_accepted'] and not values[0]['wang_simulated']
    assert 'visual TRAIN' in values[0]['stage']


def test_kernel_human_fit_is_visible_but_progress_file_does_not_prove_completion(tmp_path):
    root=tmp_path/'repo';root.mkdir()
    base=tmp_path/'work/iterative_human_fit/phase';study=base/'human_fit';study.mkdir(parents=True)
    (study/'progress.json').write_text(json.dumps(dict(task='4class',status='running',
        phase='inner_refined_confirmation',grouping='source',fold=2,remaining_seconds=100)))
    (base/'continuation.json').write_text(json.dumps(dict(kernel_human_comparison=dict(fits={'4class':str(study)}))))
    row=linked_readout_progress('phase',root)[0]
    assert 'human choice/time/confidence' in row['stage']
    assert row['status']=='progress_recorded' and not row['process_liveness_verified']
    (study/'result.json').write_text(json.dumps(dict(status='complete',folds=[dict(grouping='source',fold=0,status='converged')]*10)))
    assert linked_readout_progress('phase',root)[0]['status']=='progress_recorded'
