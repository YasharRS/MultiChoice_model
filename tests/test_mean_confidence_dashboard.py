import json
import hashlib
from tools.watch_research import mean_confidence_progress


def test_terminal_fit_supersedes_stale_running_progress(tmp_path):
    base=tmp_path/'pooled_human_fit_20261101'/'fit';folder=base/'3class';folder.mkdir(parents=True)
    (folder/'progress.json').write_text(json.dumps(dict(phase='optimizing',context='source_0',family='M1')))
    (folder/'TRAIN_task.json').write_text(json.dumps(dict(status='TRAIN_confidence_bank_locked',records=[{}]*20)))
    execution=tmp_path/'execution.json';execution.write_text(json.dumps(dict(output_directory=str(base))))
    rows=mean_confidence_progress(tmp_path,execution);row=next(r for r in rows if r['task']=='3class')
    assert row['fit_complete'] and row['outer_folds_complete']==20 and row['context'] is None
    assert not row['independent_review_verified'] and not row['human_fit_accepted'] and not row['process_liveness_verified']


def test_fit_directory_cannot_escape_workspace(tmp_path):
    execution=tmp_path/'execution.json';execution.write_text(json.dumps(dict(output_directory=str(tmp_path.parent))))
    assert mean_confidence_progress(tmp_path,execution)==[]


def test_reviewed_held_result_stays_distinct_from_human_fit_acceptance(tmp_path):
    base=tmp_path/'pooled_human_fit_20261101';folder=base/'fit'/'3class';folder.mkdir(parents=True)
    (folder/'TRAIN_task.json').write_text(json.dumps(dict(status='TRAIN_confidence_bank_locked',records=[{}]*20)))
    def save(name,value):
        p=base/name;p.write_text(json.dumps(value));return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    proof=save('review.json',dict(status='verified',all40context_arm_views_verified=True))
    report=save('comparison.json',dict(status='complete',all_original_human_observations=25200))
    execution=tmp_path/'execution.json';execution.write_text(json.dumps(dict(output_directory=str(folder.parent),independent_TRAIN_review=proof,held_comparison=report)))
    row=next(r for r in mean_confidence_progress(tmp_path,execution) if r['task']=='3class')
    assert row['held_outcomes_evaluated'] and row['independent_review_verified']
    assert not row['human_fit_accepted'] and not row['goal_complete'] and not row['process_liveness_verified']
