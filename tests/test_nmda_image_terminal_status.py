import hashlib
import json
from pathlib import Path

from tools.nmda_image_dashboard_status import verified_review, stage_label, progress_rows


def test_closure_requires_exact_run_and_all_independent_hashes(tmp_path):
    root = tmp_path / 'repo'
    (root / 'research').mkdir(parents=True)
    run = 'registered-run'
    folder = tmp_path / 'work/kaggle_parallel_vision' / run
    (folder / 'verified_01').mkdir(parents=True)
    refs = {}
    for name in ('native_bank', 'choice_TRAIN_review', 'observer_TRAIN_review', 'all_published_rehash'):
        path = folder / ('verified_01/comparison.json' if name == 'native_bank' else name + '.json')
        path.write_text(json.dumps(dict(status='verified')), encoding='utf-8')
        refs[name] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    proof = dict(refs, run_id=run,
        status='verified_limited_K3_TRAIN_gain_confidence_worse',
        all_current_native_jobs_terminal=True, best_replaced=False, held_human_outcomes_used=False,
        K3_paired_TRAIN=dict(relative_joint_improvement=.0563636986))
    path = root / 'research/NMDA_CHARGE_IMAGE_RESULT_20261103_v29.json'
    path.write_text(json.dumps(proof), encoding='utf-8')
    accepted = verified_review(root, run)
    assert accepted and '5.64%' in stage_label(accepted)
    assert progress_rows(accepted)[0]['full_human_fit_acceptance_met'] is False
    assert verified_review(root, 'some-other-run') is None
    Path(refs['observer_TRAIN_review']['path']).write_text('{}', encoding='utf-8')
    assert verified_review(root, run) is None


def test_held_or_promoted_record_is_not_this_pilot_closure(tmp_path):
    root = tmp_path / 'repo'
    (root / 'research').mkdir(parents=True)
    path = root / 'research/NMDA_CHARGE_IMAGE_RESULT_20261103_v29.json'
    path.write_text(json.dumps(dict(status='goal_complete', run_id='registered-run')), encoding='utf-8')
    assert verified_review(root, 'registered-run') is None
