import json
from pathlib import Path
from datetime import datetime, timezone
from tools.watch_research import enrich, input_compression_progress


def test_compression_role_platform_budget_and_complete_are_explicit(tmp_path):
    now = datetime(2026, 11, 2, 2, tzinfo=timezone.utc)
    job = dict(job='control', kernel_slug='user/control', n_choices=3, tasks=['3class'], family='input_control',
               current_compression_R1=True, native_plan=dict(coverage=dict(noisy_images=540),
                   candidates=[dict(input_compression=dict(gain_fraction=.5, contrast_fraction=.0625))]))
    entry = dict(job=job, saved=dict(version_number=1, ref='user/control'), state_path=tmp_path/'deployment.json')
    p = dict(phase='input_compression_noisy_R1', batches_done=3, batches_total=30,
             measured_at=now.isoformat(), remaining_work_seconds=40000)
    row = dict(status='RUNNING', version=1, url='https://www.kaggle.com/code/user/control', lines=['WANG_PROGRESS '+json.dumps(p)])
    enrich(row, entry, now)
    assert 'input compression' in row['role'] and 'no SNN training' in row['role']
    assert 'platform budget' in row['stage_line'] and 'ETA' not in row['stage_line']
    assert row['gpu'] is None
    row['status'] = 'COMPLETE'; enrich(row, entry, now)
    assert 'not R10 or accepted human fit' in row['stage_line']


def test_local_fit_files_do_not_claim_process_liveness_or_human_acceptance(tmp_path):
    workspace = tmp_path/'work'; base = workspace/'pooled_human_fit_20261101'; fit = base/'compression_fit'; task = fit/'3class'; task.mkdir(parents=True)
    (task/'result.json').write_text(json.dumps(dict(status='own_TRAIN_selection_locked', contexts=[dict(cases={}) for _ in range(10)])))
    section = dict(input_compression=dict(fit_folder=str(fit), review_folder=str(base/'review')))
    row = input_compression_progress(section, workspace)[0]
    assert row['fit_complete'] and not row['held_outcomes_evaluated']
    assert not row['process_liveness_verified'] and not row['human_fit_accepted']
    (base/'review').mkdir(); (base/'review/comparison.json').write_text(json.dumps(dict(status='complete')))
    assert input_compression_progress(section, workspace)[0]['held_outcomes_evaluated']
    assert not input_compression_progress(section, workspace)[0]['human_fit_accepted']
