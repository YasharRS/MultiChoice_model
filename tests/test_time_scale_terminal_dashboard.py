import hashlib
import json

from tools.watch_research import time_scale_closed_review


def test_closed_review_cannot_hide_a_new_unreviewed_submission(tmp_path):
    root = tmp_path / 'repo'
    (root / 'research').mkdir(parents=True)
    bank = tmp_path / 'old/verified_01/comparison.json'
    bank.parent.mkdir(parents=True)
    bank.write_text('{}', encoding='utf-8')
    review = dict(native_bank=dict(path=str(bank), sha256=hashlib.sha256(bank.read_bytes()).hexdigest()),
                  status='verified_scientific_negative_protected_best_unchanged',
                  all_current_native_jobs_terminal=True)
    (root / 'research/WANG_TIME_SCALE_RESULT_20261103_v29.json').write_text(json.dumps(review))
    entry = dict(job=dict(current_Wang_time_scale_v29=True),
                 state_path=bank.parent.parent / 'deployment.json', stamp='01')
    assert time_scale_closed_review(root, [entry]) == review
    newer = dict(entry, state_path=tmp_path / 'new/deployment.json', stamp='02')
    assert time_scale_closed_review(root, [entry, newer]) is None
    bank.write_text('{"changed":true}', encoding='utf-8')
    assert time_scale_closed_review(root, [entry]) is None
