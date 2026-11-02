import json
from tools.watch_research import onpolicy_native_transfer_progress


def test_proposal_fit_progress_is_never_labeled_a_human_fit_or_live_GPU(tmp_path):
    folder=tmp_path/'pooled_human_fit_20261101/fit';(folder/'3class').mkdir(parents=True)
    (folder/'3class/progress.json').write_text(json.dumps(dict(context='source_0',contexts_complete=2,fold=1)))
    cfg=tmp_path/'execution.json';cfg.write_text(json.dumps(dict(output_directory=str(folder),status='input_review')))
    rows=onpolicy_native_transfer_progress(tmp_path,cfg)
    assert len(rows)==2 and rows[0]['outer_folds_complete']==2
    assert all(r['new_neural_paths']==0 and not r['human_fit_accepted'] and not r['held_outcomes_evaluated'] and not r['process_liveness_verified'] for r in rows)


def test_unverified_terminal_result_is_not_independently_accepted(tmp_path):
    folder=tmp_path/'pooled_human_fit_20261101/fit';(folder/'3class').mkdir(parents=True)
    (folder/'3class/task_result.json').write_text(json.dumps(dict(status='native_calibrations_terminal',records=[{}]*10)))
    cfg=tmp_path/'execution.json';cfg.write_text(json.dumps(dict(output_directory=str(folder))))
    row=onpolicy_native_transfer_progress(tmp_path,cfg)[0]
    assert row['fit_complete'] and not row['independent_review_verified'] and not row['human_fit_accepted']
