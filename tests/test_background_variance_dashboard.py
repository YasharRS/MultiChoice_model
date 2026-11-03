from pathlib import Path
from datetime import datetime,timezone
from behavioral.pilot.common import read
from tools.watch_research import current_wang_bo,enrich
from tools.research_dashboard import attach_context
import hashlib,json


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


def test_variance_view_counts_only_new_maps_and_checks_exact_reviewed_ledger(tmp_path):
    from tools.wang_bo_dashboard import _observer_stage_progress
    folder=tmp_path/'fits';task=folder/'3class';task.mkdir(parents=True)
    ledger=folder/'outer_ledger.json';ledger.write_text('{"status":"terminal"}')
    terminal=dict(status='TRAIN_attempts_terminal',contexts=[dict(reference_reused_exactly=True,
        models=dict(reference=dict(status='TRAIN_calibration_locked'),
                    **{'bgvar-1p5':dict(status='choice_guard_failed'),
                       'bgvar-2':dict(status='ineligible_native_controls')}))])
    (task/'TRAIN_task.json').write_text(json.dumps(terminal))
    review=tmp_path/'review.json';review.write_text(json.dumps(dict(status='verified',
        observer_ledger=dict(path=str(ledger.resolve()),sha256=hashlib.sha256(ledger.read_bytes()).hexdigest()),
        choice_recounts=[dict(task='3class')],checked=[],invalid=[])))
    config=dict(folder=str(folder),TRAIN_review=dict(path=str(review)),exclude_model_ids=['reference'],
                strict_ledger_binding=True,outer_folds_total=1,arms_per_context=2)
    row=_observer_stage_progress(config)[0]
    assert row['independent_review_verified'] and row['calibrations_complete']==0
    assert row['reused_reference_maps']==1 and row['choice_guard_failed']==row['native_controls_ineligible']==1
    assert not row['full_human_fit_acceptance_met'] and not row['process_liveness_verified']
    ledger.write_text('changed after review')
    assert not _observer_stage_progress(config)[0]['independent_review_verified']


def test_terminal_negative_controls_are_not_shown_as_fitting_or_waiting(tmp_path):
    from tools.wang_bo_dashboard import _observer_stage_progress
    review=tmp_path/'native.json';review.write_text(json.dumps(dict(
        status='scientific_controls_ineligible_preserved',actual_CUDA_CPU_anchor_concurrency_verified=True,
        entries=[dict(task='3class',status='verified')],native_control_eligible={'3class':{'bgvar-1p5':False,'bgvar-2':False}})))
    config=dict(folder=str(tmp_path/'no_fits'),terminal_no_fit_review=dict(path=str(review),
        sha256=hashlib.sha256(review.read_bytes()).hexdigest()))
    row=_observer_stage_progress(config)[0]
    assert row['status']=='native_controls_rejected_no_new_fit' and row['calibrations_complete']==0
    assert row['native_review_verified'] and not row['independent_review_verified']
    assert not row['fit_complete'] and not row['full_human_fit_acceptance_met']
