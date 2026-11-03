from pathlib import Path
from copy import deepcopy
from datetime import datetime,timezone,timedelta
from behavioral.pilot.common import read
from tools.watch_research import enrich,current_wang_bo,measured_batch_eta
from tools.research_dashboard import attach_context


def test_new_amplitude_job_does_not_claim_live_gpu_or_old_scientific_rejection(tmp_path):
    root=Path(__file__).resolve().parents[1]
    manifest=read(root/'dist/kaggle_parallel_vision/20261031t201300z-rank1-native-20261103t041511z/jobs_manifest.json')
    job=deepcopy(manifest['jobs'][0])
    job.update(current_rank1_native_residual_v29=False,current_rank1_native_step_v29=True)
    assert current_wang_bo(job)
    entry=dict(round_id=manifest['round_id'],job=job,saved={},state_path=tmp_path/'deployment.json')
    row=enrich(dict(job=job['job'],account=job['account'],version=1,status='RUNNING',lines=[]),entry,datetime.now(timezone.utc))
    assert 'step-amplitude control gamma.25/.5' in row['role'] and row['gpu'] is None
    value=attach_context(dict(rows=[row]),root)
    assert 'connector-step control' in value['context']['research_stage']['name']
    assert value['context']['fit_report_kind']=='previous_reviewed_incumbents'
    assert not value['context']['research_stage']['human_goal_complete']


def test_step_batch_eta_requires_fresh_observed_progress():
    now=datetime.now(timezone.utc)
    history=[dict(phase='rank1_native_step_TRAIN_R3',batches_done=5+5*i,batches_total=100,
        measured_at=(now-timedelta(seconds=90-30*i)).isoformat()) for i in range(4)]
    eta=measured_batch_eta(history,now)
    assert eta['observed_batches']==15 and eta['observed_seconds']==90
    assert measured_batch_eta(history,now+timedelta(seconds=91)) is None
