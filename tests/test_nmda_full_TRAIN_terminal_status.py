import hashlib
import json
from pathlib import Path

from tools.nmda_full_TRAIN_dashboard_status import verified_review, stage_label, progress_rows


def fixture(root):
    (root / 'research').mkdir(parents=True)
    run = 'registered-full-TRAIN'
    folder = root.parent / 'work/kaggle_parallel_vision' / run
    (folder / 'full_TRAIN_verified_01').mkdir(parents=True)
    refs = {}
    for key in ('native_bank', 'choice_TRAIN_review', 'observer_TRAIN_review', 'all_published_rehash'):
        path = folder / ('full_TRAIN_verified_01/comparison.json' if key == 'native_bank' else key + '.json')
        path.write_text(json.dumps(dict(status='verified')), encoding='utf-8')
        refs[key] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    proof = dict(refs, run_id=run, status='verified_choice_improvement_bias_guard_failed',
        all_current_native_jobs_terminal=True, best_replaced=False,
        held_human_outcomes_used=False, new_DT_RT_confidence_scores=False,
        new_joint_score_computed=False,
        reference=dict(choice_jsd=.0264411, max_response_bias=.041746),
        candidate=dict(choice_jsd=.0234489, max_response_bias=.0433333))
    path = root / 'research/NMDA_FULL_TRAIN_RESULT_20261103_v29.json'
    path.write_text(json.dumps(proof), encoding='utf-8')
    return run, proof, path


def test_full_TRAIN_result_is_exact_and_cannot_imply_new_reporter_fit(tmp_path):
    root = tmp_path / 'repo'
    run, proof, path = fixture(root)
    accepted = verified_review(root, run)
    assert accepted and 'horse bias 4.17->4.33pp fails guard' in stage_label(accepted)
    row, = progress_rows(accepted)
    assert row['new_reporter_fits'] == 0 and not row['full_human_fit_acceptance_met']
    assert verified_review(root, 'other-run') is None
    proof['new_joint_score_computed'] = True
    path.write_text(json.dumps(proof), encoding='utf-8')
    assert verified_review(root, run) is None


def test_full_TRAIN_result_rejects_changed_independent_proof(tmp_path):
    root = tmp_path / 'repo'
    run, proof, _ = fixture(root)
    Path(proof['choice_TRAIN_review']['path']).write_text('{}', encoding='utf-8')
    assert verified_review(root, run) is None
