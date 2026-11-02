from datetime import datetime,timezone,timedelta
import json
from tools.watch_research import enrich,measured_batch_eta


def entry(tmp_path):
    job=dict(job='native-link-source',kernel_slug='account/private-v1',tasks=['4class'],n_choices=4,
        current_native_link_R1=True,native_plan=dict(coverage=dict(contexts=[f'source_{i}' for i in range(5)],noisy_images=720)))
    return dict(job=job,state_path=tmp_path/'deployment.json',saved=dict(ref=job['kernel_slug'],version_number=1),round_id='round')


def test_native_link_shard_progress_has_measured_eta_without_invented_GPU(tmp_path):
    now=datetime.now(timezone.utc);rows=[dict(phase='native_link_noisy_R1',batches_done=4+2*i,batches_total=183,
        measured_at=(now-timedelta(seconds=90-30*i)).isoformat(),remaining_work_seconds=30000) for i in range(4)]
    row=enrich(dict(status='RUNNING',lines=['WANG_PROGRESS '+json.dumps(p) for p in rows]),entry(tmp_path),now)
    assert 'source 5/5' in row['role'] and '720' in row['role']
    assert row['batch_eta']['observed_batches']==6 and not row['gpu_fresh']
    assert 'worker time limit' in row['stage_line'] and 'batch ETA' in row['stage_line']
    assert measured_batch_eta(rows,now+timedelta(seconds=91)) is None


def test_native_terminal_is_not_human_acceptance_or_current_GPU_sample(tmp_path):
    now=datetime.now(timezone.utc);sample=dict(ref='account/private-v1',version_number=1,measured_at=(now-timedelta(seconds=100)).isoformat(),gpu=[])
    row=enrich(dict(status='COMPLETE',lines=['WANG_GPU '+json.dumps(sample)]),entry(tmp_path),now)
    assert not row['gpu_fresh'] and 'not accepted human fit' in row['stage_line']
    assert 'batch_eta' not in row
