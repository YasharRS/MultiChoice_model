from pathlib import Path
from datetime import datetime,timezone
from behavioral.pilot.common import read
from tools.watch_research import enrich,current_wang_bo
from tools.wang_bo_dashboard import attach,_coupling_stage_progress

ROOT=Path(__file__).resolve().parents[1]


def test_bounded_link_native_rows_are_not_intrinsic_fitting_or_a_human_fit(monkeypatch):
    result=read(ROOT.parent/'work/pooled_human_fit_20261103_v29/native_aware_build_result_01.json')
    job=read(result['jobs'])['jobs'][0]
    monkeypatch.setattr('tools.watch_research.retained_lines',lambda entry:[])
    entry=dict(job=job,state_path=Path(result['state']),saved={})
    row=enrich(dict(job=job['job'],account=job['account'],version=1,status='RUNNING',lines=[]),entry,datetime.now(timezone.utc))
    assert current_wang_bo(job) and 'SNN/Wang fixed' in row['role']
    assert row['gpu'] is None
    view=attach(dict(rows=[row]),ROOT,lambda files:{})
    assert 'bounded K3 input-link controls' in view['context']['research_stage']['name']
    assert view['context']['Wang_added_value_established'] is False


def test_submitted_native_controls_do_not_keep_the_unsubmitted_preparation_row():
    state=read(ROOT/'research/GOAL_EXECUTION_20261103_v29.json')['native_aware_coupling_stage']
    rows=_coupling_stage_progress(dict(state,native_jobs_submitted=True))
    assert all(r['task']!='3class' for r in rows)
