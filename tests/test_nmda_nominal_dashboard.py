from datetime import datetime, timezone
from tools.watch_research import enrich, current_wang_bo
from tools.wang_bo_dashboard import attach


def test_nominal_probe_never_appears_as_human_fitting_or_measured_utilization(tmp_path, monkeypatch):
    monkeypatch.setattr('tools.watch_research.retained_lines', lambda entry: [])
    monkeypatch.setattr('tools.wang_bo_dashboard.current', lambda root: dict(run_id='nominal'))
    job = dict(job='probe', account='yasharrs', tasks=['3class'], n_choices=3,
               kernel_slug='yasharrs/probe', run_id='nominal', current_NMDA_charge_v29=True)
    row = dict(job='probe', account='yasharrs', version=1, status='RUNNING',
               url='https://www.kaggle.com/code/yasharrs/probe', lines=[])
    entry = dict(job=job, saved=dict(version_number=1, ref=job['kernel_slug'], status='RUNNING'),
                 state_path=tmp_path/'deployment.json')
    assert current_wang_bo(job)
    value = enrich(row, entry, datetime.now(timezone.utc))
    assert 'nominal controls' in value['role']
    assert 'no images or human fit' in value['role']
    assert not value['gpu_fresh']
    view = attach(dict(rows=[value], controller=None), tmp_path, lambda files: {})
    assert 'nominal controls' in view['context']['research_stage']['name']
    assert 'no images or new human-fit score' in view['context']['research_stage']['name']
    assert view['context']['research_stage']['human_goal_complete'] is False
