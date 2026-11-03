from datetime import datetime, timezone
from pathlib import Path
import json
from tools.watch_research import enrich, current_wang_bo
from tools.wang_bo_dashboard import attach

ROOT=Path(__file__).resolve().parents[1]
RUN='20261031t201300z-wang-critic-20261103t101453z'


def test_new_pilot_progress_and_old_negative_stage_stay_separate(monkeypatch):
    manifest=json.loads((ROOT/'dist/kaggle_parallel_vision'/RUN/'jobs_manifest.json').read_text())
    job=manifest['jobs'][0]
    monkeypatch.setattr('tools.watch_research.retained_lines',lambda entry: [])
    assert current_wang_bo(job)
    entry=dict(job=job,state_path=ROOT.parent/'work/kaggle_parallel_vision'/RUN/'deployment.json',saved={})
    row=enrich(dict(job=job['job'],account=job['account'],version=1,status='RUNNING',lines=[]),entry,datetime.now(timezone.utc))
    assert 'emulator screens proposals only' in row['role'] and 'score pending' in row['role']
    assert row['gpu'] is None
    old=dict(job_spec={'current_background_variance_v29':True},status='COMPLETE',account='aahm18766')
    value=attach(dict(rows=[row,old]),ROOT,lambda files: {})
    assert 'source_0 Wang GP proposals' in value['context']['research_stage']['name']
    assert value['context']['Wang_added_value_established'] is False


def test_protected_incumbent_is_a_separate_supervised_native_branch(monkeypatch):
    run='20261031t201300z-incumbent-wang-20261103t103824z'
    job=json.loads((ROOT/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json').read_text())['jobs'][0]
    monkeypatch.setattr('tools.watch_research.retained_lines',lambda entry: [])
    entry=dict(job=job,state_path=ROOT.parent/'work/kaggle_parallel_vision'/run/'deployment.json',saved={})
    row=enrich(dict(job=job['job'],account=job['account'],version=1,status='RUNNING',lines=[]),entry,datetime.now(timezone.utc))
    assert current_wang_bo(job) and 'human-TRAIN source_0' in row['role'] and 'improvement unverified' in row['role']
    assert row['gpu'] is None
    value=attach(dict(rows=[row]),ROOT,lambda files: {})
    assert 'protected K3 incumbent paired Wang control' in value['context']['research_stage']['name']


def test_completed_incumbent_review_resolves_historical_import_error_display(monkeypatch):
    run='20261031t201300z-incumbent-wang-20261103t103824z'
    manifest=ROOT/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json'
    job=json.loads(manifest.read_text())['jobs'][0]
    monkeypatch.setattr('tools.watch_research.retained_lines',lambda entry: [])
    entry=dict(job=job,state_path=ROOT.parent/'work/kaggle_parallel_vision'/run/'deployment.json',saved={})
    row=enrich(dict(job=job['job'],account=job['account'],version=1,status='COMPLETE',lines=[]),entry,datetime.now(timezone.utc))
    value=attach(dict(rows=[row],controller=dict(status='needs_review',jobs_manifest=str(manifest))),ROOT,lambda files: {})
    assert 'K3 perturbations rejected' in value['context']['research_stage']['name']
    assert value['controller']['display_override_only'] is True
    assert value['controller']['original_controller_status']=='needs_review'
    assert value['controller']['human_fit_accepted'] is False
