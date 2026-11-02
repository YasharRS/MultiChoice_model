from datetime import datetime,timezone,timedelta
import json
from tools.watch_research import enrich


def test_contrast_shard_displays_real_scope_measured_eta_and_no_fake_GPU(tmp_path):
    job=dict(job='hhc',kernel_slug='account/private-v1',tasks=['3class'],n_choices=3,current_human_head_contrast_R1=True,
        native_plan=dict(coverage=dict(noisy_images=540),candidates=[dict(evidence_case='source_0',input_compression=dict(contrast_fraction=.5))]))
    entry=dict(job=job,state_path=tmp_path/'deployment.json',saved=dict(ref=job['kernel_slug'],version_number=1),round_id='round')
    now=datetime.now(timezone.utc)
    rows=[dict(phase='human_head_contrast_noisy_R1',batches_done=4+2*i,batches_total=84,
        measured_at=(now-timedelta(seconds=90-30*i)).isoformat(),remaining_work_seconds=30000) for i in range(4)]
    row=enrich(dict(status='RUNNING',lines=['WANG_PROGRESS '+json.dumps(p) for p in rows]),entry,now)
    assert 'source_0:c0.5' in row['role'] and 'total drive fixed' in row['role']
    assert row['batch_eta']['observed_batches']==6 and not row['gpu_fresh']
    assert 'worker time limit' in row['stage_line']
    terminal=enrich(dict(status='COMPLETE',lines=[]),entry,now)
    assert 'all three shards' in terminal['stage_line'] and 'not accepted human fit' in terminal['stage_line']
