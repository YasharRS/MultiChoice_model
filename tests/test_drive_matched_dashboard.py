from datetime import datetime,timedelta,timezone
import json
from tools.watch_research import enrich,measured_batch_eta


def test_new_gain_control_is_not_mislabeled_as_the_old_kernel_comparison(tmp_path):
    job=dict(job='control',account='owner',kernel_slug='owner/control',tasks=['3class'],n_choices=3,
             family='frozen',kernel_comparison=True,current_drive_matched_input_control=True,
             native_plan=dict(candidates=[dict(gain=1.2),dict(gain=1.9)],
                              coverage=dict(contexts=['source_0__drive_time','source_1__drive_time'],native_data_paths=90)))
    entry=dict(job=job,saved=dict(ref='owner/control',version_number=1),round_id='phase',state_path=tmp_path/'deployment.json')
    row=enrich(dict(version=1,status='RUNNING',lines=[]),entry,datetime.now(timezone.utc))
    assert 'TRAIN mean-drive gain 1.2-1.9' in row['role']
    assert 'SNN/head/q95 fixed' in row['role'] and 'not final human fit' in row['role']
    assert 'Linear gain8' not in row['role'] and row['gpu'] is None
    start=datetime(2026,11,2,tzinfo=timezone.utc)
    logs=['WANG_PROGRESS '+json.dumps(dict(phase='drive_matched_TRAIN_pilot_R1',batches_done=n,
          batches_total=30,measured_at=(start+timedelta(seconds=30*i)).isoformat(),
          remaining_work_seconds=42000)) for i,n in enumerate([3,7,11,15])]
    row=enrich(dict(version=1,status='RUNNING',lines=logs),entry,start+timedelta(seconds=90))
    assert row['batch_eta']['seconds']==112.5 and 'worker time limit' in row['stage_line']
    assert row['gpu_fresh'] is False


def test_gain_control_eta_uses_observed_batches_not_the_long_watchdog():
    start=datetime(2026,11,2,tzinfo=timezone.utc)
    records=[dict(phase='drive_matched_TRAIN_pilot_R1',batches_done=n,batches_total=30,
                  measured_at=(start+timedelta(seconds=30*i)).isoformat(),remaining_work_seconds=42000)
             for i,n in enumerate([3,7,11,15])]
    eta=measured_batch_eta(records,start+timedelta(seconds=90))
    assert eta['seconds']==112.5 and eta['observed_batches']==12
    assert measured_batch_eta(records,start+timedelta(seconds=181)) is None
