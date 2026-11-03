from pathlib import Path
from datetime import datetime,timezone
from behavioral.pilot.common import read
from tools.watch_research import current_wang_bo,enrich
from tools.research_dashboard import attach_context


def test_background_noise_stage_retains_previous_fit_and_does_not_claim_GPU(tmp_path):
    root=Path(__file__).resolve().parents[1]
    manifest=read(root/'dist/kaggle_parallel_vision/20261031t201300z-wang-bgvar-20261103t070842z/jobs_manifest.json')
    job=manifest['jobs'][0]
    assert current_wang_bo(job)
    entry=dict(round_id=manifest['round_id'],job=job,saved={},state_path=tmp_path/'deployment.json')
    row=enrich(dict(job=job['job'],account=job['account'],version=1,status='RUNNING',lines=[]),entry,datetime.now(timezone.utc))
    assert row['gpu'] is None and 'mean fixed' in row['role'] and 'W0 fixed' in row['role']
    context=attach_context(dict(rows=[row]),root)['context']
    assert 'background variance' in context['research_stage']['name']
    assert context['fit_report_kind']=='previous_reviewed_incumbents'
    assert not context['research_stage']['human_goal_complete']
