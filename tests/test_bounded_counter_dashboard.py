import hashlib
import json

from tools.wang_bo_dashboard import _bounded_counter_progress


def save(path,value):
    path.write_text(json.dumps(value),encoding='utf-8')
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_verified_counter_is_not_rendered_as_native_or_human_fit(tmp_path):
    bank=dict(path='raw-bank',sha256='bound')
    proof=save(tmp_path/'review.json',dict(status='verified',actual_counter_paths_replayed=14580,bank=bank))
    seal=save(tmp_path/'seal.json',dict(actual_counter_paths_replayed=14580,independent_scalar_replay=proof,raw_counter_bank=bank))
    row=_bounded_counter_progress(dict(review=seal))[0]
    assert row['actual_counter_paths']==14580 and row['new_native_paths']==0
    assert row['independent_review_verified'] and not row['fit_complete']
    assert not row['full_human_fit_acceptance_met'] and row['calibrations_complete']==0
    assert not row['process_liveness_verified']
    (tmp_path/'review.json').write_text('{}',encoding='utf-8')
    assert _bounded_counter_progress(dict(review=seal))==[]


def test_unsealed_counter_never_gets_a_verified_row():
    assert _bounded_counter_progress({})==[]
