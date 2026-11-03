import hashlib,json
from tools.wang_bo_dashboard import _bounded_native_observer_progress


def save(path,value):
    path.write_text(json.dumps(value),encoding='utf-8')
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_pilot_gain_does_not_render_as_full_context_or_accepted_fit(tmp_path):
    ledger=dict(path='ledger',sha256='frozen')
    result=dict(status='verified',ledger=ledger,candidate_minus_reference=dict(
        components=dict(total=-.04),raw=dict(DT_mean_mae_s=-.002,RT_mean_mae_s=-.002,C_mean_mae=.23)),
        checked=[dict(arm='reference',families=dict(M1=dict(components=dict(total=1.5))))])
    proof=save(tmp_path/'review.json',result)
    seal=save(tmp_path/'seal.json',dict(observer_TRAIN_review=proof,observer_ledger=ledger))
    row=_bounded_native_observer_progress(seal)[0]
    assert row['fit_complete'] and row['independent_review_verified']
    assert not row['full_context_coverage'] and not row['full_human_fit_acceptance_met']
    assert '+0.23points' in row['phase'] and 'no best-model promotion' in row['phase']
    (tmp_path/'review.json').write_text('{}',encoding='utf-8')
    assert _bounded_native_observer_progress(seal)==[]
