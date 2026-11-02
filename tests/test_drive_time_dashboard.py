import json,hashlib
from tools.watch_research import drive_time_connector_progress


def test_train_heads_are_not_shown_as_a_native_or_accepted_human_fit(tmp_path):
    folder=tmp_path/'pooled_human_fit_20261101/fit';(folder/'3class').mkdir(parents=True)
    (folder/'3class/task_result.json').write_text(json.dumps(dict(status='connector_attempts_terminal',records=[{}]*20)))
    cfg=tmp_path/'execution.json';cfg.write_text(json.dumps(dict(output_directory=str(folder))))
    row=drive_time_connector_progress(tmp_path,cfg)[0]
    assert row['fit_complete'] and not row['independent_review_verified'] and not row['human_fit_accepted'] and row['new_neural_paths']==0


def test_only_exact_reviewed_plan_can_show_the_independent_TRAIN_gate(tmp_path):
    folder=tmp_path/'pooled_human_fit_20261101/fit';folder.mkdir(parents=True);plan=folder/'plan.json';plan.write_text('{}')
    proof=folder/'review.json';proof.write_text(json.dumps(dict(status='verified',fit_plan=dict(sha256='incorrect'),summary={})))
    spec=dict(path=str(proof),sha256=hashlib.sha256(proof.read_bytes()).hexdigest());cfg=tmp_path/'execution.json';cfg.write_text(json.dumps(dict(output_directory=str(folder),independent_TRAIN_review=spec)))
    assert not drive_time_connector_progress(tmp_path,cfg)[0]['independent_review_verified']
