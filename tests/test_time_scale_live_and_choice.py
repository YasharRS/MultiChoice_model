from pathlib import Path
from copy import deepcopy
from datetime import datetime,timezone
import pytest
from behavioral.pilot.common import read,fingerprint
from tools.verify_bounded_time_scale_submission_api01 import stage_jobs as api_jobs
from tools.verify_bounded_time_scale_submission import stage_jobs as numerical_jobs
from tools.time_scale_api_source import derive_audit,derive_controller
from tools.time_scale_choice_source import producer,reviewer,check_math
from tools.screen_time_scale_choices import context_inputs
from tools.watch_research import current_wang_bo,enrich
from tools.wang_bo_dashboard import attach

ROOT=Path(__file__).resolve().parents[1]


def prepared():
    b=read(ROOT.parent/'work/pooled_human_fit_20261103_v29/time_scale_build_result_01.json')
    return read(b['jobs']),Path(b['state'])


def test_API_adapter_preserves_official_audit_and_exact_registered_point_scope():
    manifest,_=prepared()
    assert api_jobs(manifest)==numerical_jobs(manifest)
    assert derive_audit(ROOT)==(ROOT/'tools/verify_bounded_time_scale_submission_api01.py').read_bytes()
    assert derive_controller(ROOT)==(ROOT/'tools/run_bounded_time_scale_stage_api01.py').read_bytes()
    forged=deepcopy(manifest)
    p=forged['jobs'][0]['native_plan'];p['candidates'][0]['circuit']['excitatory_tau_ms']=14.
    p.pop('plan_sha256');p['plan_sha256']=fingerprint(p)
    with pytest.raises(ValueError):api_jobs(forged)


def test_four_time_points_use_original_training_support_and_unchanged_response_math():
    check_math(ROOT)
    assert producer(ROOT)==(ROOT/'tools/screen_time_scale_choices.py').read_bytes()
    assert reviewer(ROOT)==(ROOT/'tools/review_time_scale_choices.py').read_bytes()
    reg,jobs,fold,train,reference,rows,streams=context_inputs(ROOT/'research/WANG_TIME_SCALE_CHOICE_REVIEW_20261103_v29.json')
    assert len(train)==2700 and len({r['subject_id'] for r in train})==20
    assert len(rows)==405 and len(streams)==405 and len(jobs['jobs'])==3
    assert reference['candidate']['id']=='native-aware-K3-source0-positive'
    assert len(reg['candidate_ids'])==4
    assert not reg['held_evaluation_performed']


def test_live_time_scale_stage_does_not_claim_utilization_or_human_acceptance(monkeypatch):
    monkeypatch.setattr('tools.watch_research.retained_lines',lambda entry:[])
    manifest,state=prepared();job=manifest['jobs'][0]
    assert current_wang_bo(job)
    raw=dict(job=job['job'],account=job['account'],version=1,status='RUNNING',
        url='https://www.kaggle.com/code/'+job['kernel_slug'],lines=[])
    entry=dict(job=job,saved=dict(version_number=1,ref=job['kernel_slug'],status='RUNNING'),state_path=state)
    row=enrich(raw,entry,datetime.now(timezone.utc))
    assert 'membrane/NMDA E15/E30' in row['role']
    assert not row['gpu_fresh']
    view=attach(dict(rows=[row],controller=None),ROOT,lambda files:{})
    assert 'membrane/NMDA' in view['context']['research_stage']['name']
    assert 'review pending' in view['context']['research_stage']['name']
