import hashlib,json
from tools.wang_bo_dashboard import _positive_counter_progress


def save(path,value):
    path.write_text(json.dumps(value),encoding='utf-8')
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_reused_raw_counter_choices_are_not_an_accepted_fit_or_new_simulations(tmp_path):
    report=save(tmp_path/'report.json',dict(status='independent_scalar_and_vector_replayed',
        cases=[dict(id=i) for i in range(12)],raw_counter_models_passing_guards=0))
    proof=save(tmp_path/'proof.json',dict(status='all12raw_controls_fail_at_least_one_original_guard',report=report))
    row=_positive_counter_progress(proof)[0]
    assert not row['fit_complete'] and not row['full_human_fit_acceptance_met']
    assert row['new_native_paths']==row['new_counter_simulations']==0
    assert 'no Wang-necessity claim' in row['phase']
    (tmp_path/'report.json').write_text('{}',encoding='utf-8')
    assert _positive_counter_progress(proof)==[]
