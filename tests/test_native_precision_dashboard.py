from datetime import datetime,timedelta,timezone
import json
from tools.watch_research import enrich,measured_batch_eta


def test_precision_extension_displays_actual_scope_not_kernel_search_or_final_R3(tmp_path):
    job=dict(job='extension',account='owner',kernel_slug='owner/extension',tasks=['3class'],n_choices=3,
        family='frozen',kernel_comparison=True,current_native_precision_R3=True,
        native_plan=dict(gain_rule='original',reference_repeat=2,coverage=dict(contexts=list(range(5)),native_data_paths=225)))
    entry=dict(job=job,saved=dict(ref=job['kernel_slug'],version_number=1),round_id='phase',state_path=tmp_path/'deployment.json')
    start=datetime(2026,11,2,tzinfo=timezone.utc)
    logs=['WANG_PROGRESS '+json.dumps(dict(phase='native_precision_TRAIN_R3_extension',batches_done=n,
        batches_total=26,measured_at=(start+timedelta(seconds=30*i)).isoformat(),remaining_work_seconds=42000))
        for i,n in enumerate([3,7,11,15])]
    row=enrich(dict(version=1,status='RUNNING',lines=logs),entry,start+timedelta(seconds=90))
    assert 'new repeat2' in row['role'] and 'cachedR1 plus both extensions' in row['role']
    assert 'Linear gain8' not in row['role'] and 'not final fit/R10' in row['role']
    assert row['batch_eta']['seconds']==82.5 and 'worker time limit' in row['stage_line']
    assert row['gpu'] is None and row['gpu_fresh'] is False
    done=enrich(dict(version=1,status='COMPLETE',lines=[]),entry,start)
    assert 'all six' in done['stage_line'] and 'not full coverage/finalR10' in done['stage_line']


def test_precision_eta_refuses_stale_progress():
    start=datetime(2026,11,2,tzinfo=timezone.utc)
    history=[dict(phase='native_precision_TRAIN_R3_extension',batches_done=n,batches_total=26,
        measured_at=(start+timedelta(seconds=30*i)).isoformat()) for i,n in enumerate([3,7,11,15])]
    assert measured_batch_eta(history,start+timedelta(seconds=90))['seconds']==82.5
    assert measured_batch_eta(history,start+timedelta(seconds=181)) is None
