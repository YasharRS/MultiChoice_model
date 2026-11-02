import json
from datetime import datetime,timezone
from tools.watch_research import enrich


def test_native_background_role_and_terminal_state_do_not_claim_a_successful_fit(tmp_path):
    now=datetime(2026,11,2,5,tzinfo=timezone.utc)
    job=dict(job='b',kernel_slug='user/b',n_choices=4,tasks=['4class'],current_background_R1=True,
        native_plan=dict(coverage=dict(noisy_images=720),candidates=[dict(background_drive=dict(scale=.975)),dict(background_drive=dict(scale=1.025))]))
    entry=dict(job=job,saved=dict(ref='user/b',version_number=1),state_path=tmp_path/'deployment.json')
    progress=dict(phase='background_drive_noisy_R1',batches_done=4,batches_total=81,
        measured_at=now.isoformat(),remaining_work_seconds=40000)
    row=dict(status='RUNNING',version=1,url='https://www.kaggle.com/code/user/b',lines=['WANG_STAGE '+json.dumps(progress)])
    enrich(row,entry,now)
    assert 'native Wang background scale' in row['role'] and 'SNN/input/readout fixed' in row['role']
    assert 'platform budget' in row['stage_line'] and row['gpu'] is None
    row['status']='COMPLETE';enrich(row,entry,now)
    assert 'not R10 or accepted human fit' in row['stage_line']
