import json
import hashlib
from pathlib import Path
from tools import update_experiment_register as register


def test_failed_methods_are_preserved_and_human_rows_are_not_published(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();root=tmp_path/'work/iterative_human_fit'/register.PHASE
    monkeypatch.setattr(register,'ROOT',repo);monkeypatch.setattr(register,'WORKSPACE',tmp_path)
    def save(relative,value):
        p=root/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value));return p
    save('learning_review_02/comparison.json',dict(cases=[dict(ref='owner/failure',version=1,task='3class',
        variant='synaptic_normalization',worker_status='failed',status='failed_preserved_excluded')]))
    metrics=dict(n=60,presented_counts=[20]*3,response_counts=[15,20,25],response_frequencies=[.25,1/3,5/12])
    save('human_class_bias_audit_20261101/summary.json',dict(interpretation='descriptive; not pure criterion',
        tasks={'3class':dict(classes=['cow','dog','horse'],subjects=20,all_noisy=metrics,by_noise={'0.92':metrics},
                            per_subject={'DO_NOT_PUBLISH_SUBJECT':{'raw_trial':'DO_NOT_PUBLISH_TRIAL'}})}))
    class Git:
        stdout='abc123|2026-11-01T00:00:00+00:00|Meaningful source change\n'
    monkeypatch.setattr(register.subprocess,'run',lambda *a,**k:Git())
    value=register.publish(repo/'research');raw=(repo/'research/experiment_register.json').read_text()
    assert not value['goal_complete'] and not value['human_fit_accepted']
    assert value['entries'][0]['status']=='failed_preserved_excluded'
    assert 'DO_NOT_PUBLISH' not in raw
    assert (repo/'research/CODE_CHANGELOG.txt').exists()
    for entry in value['entries']:
        for proof in entry['evidence']:
            assert len(proof['sha256'])==64 and (tmp_path/proof['workspace_path']).exists()


def test_verified_human_comparison_and_approved_pending_controls_remain_distinct(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();root=tmp_path/'work/iterative_human_fit'/register.PHASE
    monkeypatch.setattr(register,'ROOT',repo);monkeypatch.setattr(register,'WORKSPACE',tmp_path)
    def save(path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value));return path
    def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    approval=save(root/'account_budget_approval_v2.json',dict(schema='research_phase_budget_authorization_v1',phase=register.PHASE,
        user_approved=True,previous_account_cap_seconds=14400,account_cap_seconds=18000,accounts=['yasharrs'],
        per_notebook_cap_seconds=3600,reserved_save_seconds=300,related_budget_rounds=[register.PHASE],
        earlier_attempts_remain_charged=True,existing_submitted_jobs_unchanged=True,scope='Retained phase; no timestamp reset'))
    bank=save(root/'matched_case_human/bank_3class/manifest.json',{})
    fit=save(root/'matched_case_human/fit_3class/result.json',dict(status='complete',task='3class',binding={'bank':str(bank)}))
    reference=dict(total=.3,choice_jsd=.3,time_quantile=.4,confidence_quantile=.2)
    selected=dict(total=.25,choice_jsd=.2,time_quantile=.42,confidence_quantile=.21)
    null=dict(total=.2,choice_jsd=.1,time_quantile=.3,confidence_quantile=.1)
    save(root/'matched_case_human/review_3class_01/comparison.json',dict(
        schema='verified_nested_matched_frozen_SNN_Wang_human_review_v1',status='verified',task='3class',
        aggregate={'reference':reference,'selected':selected},noise_only_null=null,
        within_human_bounds={'choice_jsd':False,'time_quantile':True,'confidence_quantile':True},
        registered_human_bounds={},selected_minus_reference={k:selected[k]-reference[k] for k in selected},
        coverage={'native_repeats_per_image':1},heldout_patterns={},confusion_counts={},curves={},native_repeats_per_image=1,
        full_human_fit_acceptance_met=False,interpretation='Conditional R1 screen',
        selections=[{'snn_case':'original'}],
        proof={'fit_result_sha256':digest(fit),'bank_sha256':digest(bank)},raw_trials='DO_NOT_PUBLISH_TRIALS'))
    run=register.PHASE+'-controls-feasible-3c-v2'
    job=dict(job='controls',case_intrinsic_controls=True,account='yasharrs',tasks=['3class'],kernel_slug='yasharrs/controls',
        bundle_sha256='bundle',wall_seconds=3600,round_account_budget_seconds=18000,prior_gpu_wall_seconds=10000,
        phase_budget_authorization={'path':str(approval),'sha256':digest(approval)},
        native_plan=dict(human_fitting_allowed=False,coverage={'image_trials':0,'native_control_paths':640},
            plan_sha256='plan',batches=[{}]*32,candidates=[{}]*16,parameter_order=['w_plus','inhibition_scale'],
            search_bounds=[[1.5,1.8],[.9,1.2]],point_accounting={'new_unique_intrinsic_parameter_points':14}))
    save(repo/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json',dict(run_id=run,jobs=[job]))
    state=tmp_path/'work/kaggle_parallel_vision'/run/'deployment.json'
    save(state,dict(jobs={'controls':dict(status='RUNNING',version_number=1,checked_at='now')}))
    class Git:stdout='abc123|2026-11-01T00:00:00+00:00|Relevant change\n'
    monkeypatch.setattr(register.subprocess,'run',lambda *a,**k:Git())
    value=register.publish(repo/'research');entries={e['id']:e for e in value['entries']}
    human=entries['matched-case-human-CV/3class'];controls=entries[run]
    assert human['status']=='independently_verified_internal_R1'
    assert human['results']['selected_minus_null']['total']>0
    assert human['results']['selected_minus_reference']['choice_jsd']<0
    assert human['results']['selected_minus_reference']['time_quantile']>0
    assert not human['results']['full_human_fit_acceptance_met']
    assert entries['account-budget-approval-v2']['results']['account_cap_seconds']==18000
    assert controls['status']=='RUNNING' and controls['results']['scientific_results_pending']
    assert not controls['results']['human_fitting_allowed'] and 'aggregate' not in controls['results']
    text=(repo/'research/EXPERIMENT_LOG.txt').read_text()
    assert 'No-image null' in text and 'PENDING independent control verification' in text and '5h' in text
    assert 'DO_NOT_PUBLISH' not in (repo/'research/experiment_register.json').read_text()
    save(state,dict(jobs={'controls':dict(status='COMPLETE',version_number=1)}))
    assert next(e for e in register.collect()['entries'] if e['id']==run)['status']=='complete_pending_independent_control_verification'
