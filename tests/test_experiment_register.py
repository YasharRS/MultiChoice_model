import json
import hashlib
import pytest
from datetime import datetime,timezone,timedelta
from pathlib import Path
from tools import update_experiment_register as register


def test_corrected_prefit_path_has_a_separate_visible_human_fit_attempt(tmp_path):
    root=tmp_path/'phase';base=root/'paired_learning_human_comparison'
    def save(path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value));return path
    save(base/'fit_3class/progress.json',dict(status='failed_or_incomplete',error='pre-optimization path error'))
    folder=base/'fit_3class_02'
    save(folder/'protocol.json',{'actual':'corrected input binding'})
    save(folder/'progress.json',dict(status='running',phase='inner_moment_screen',grouping='source',fold=0,
        private_row='DO_NOT_PUBLISH'))
    rows=register.current_local_fit_entries(root)
    assert len(rows)==1 and rows[0]['id']=='paired-learning-human-CV-pending/3class'
    assert rows[0]['status']=='running' and not rows[0]['results']['fit_complete']
    assert any(e['workspace_path'].endswith('fit_3class_02/protocol.json') for e in rows[0]['evidence'])
    assert 'DO_NOT_PUBLISH' not in json.dumps(rows)


def test_paired_Wang_running_complete_and_verified_scopes_are_distinct(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(register,'ROOT',repo);monkeypatch.setattr(register,'WORKSPACE',tmp_path)
    def save(path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value));return path
    def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    run=register.PHASE+'-pair-sg-r1-v1';slug='owner/paired-r1'
    job=dict(job='paired',account='yshahir',tasks=['3class'],stage='research_paired_learning_wang',snn_case='sg',
        native_execution='two_gpu_paired_learning_R1_v1',required_GPU_workers=2,readout_kind='all_registered_thresholds',
        native_seed=1729,native_plan=dict(candidates=[{}]*3,batches=[{}]*36),kernel_slug=slug,
        bundle_sha256='source',snn_case_identity={'learning_arm':'sg'})
    jobs=save(repo/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json',dict(run_id=run,jobs=[job]))
    directory=tmp_path/'work/kaggle_parallel_vision'/run
    state=save(directory/'deployment.json',dict(jobs={'paired':dict(status='RUNNING',version_number=1,ref=slug)}))
    root=tmp_path/'work/iterative_human_fit'/register.PHASE
    row=register.paired_learning_wang_entries(root)[0]
    assert row['status']=='RUNNING' and row['results']['scientific_results_pending']
    assert not row['results']['human_fit_accepted'] and row['results']['expected_native_paths']==570
    save(state,dict(jobs={'paired':dict(status='COMPLETE',version_number=1,ref=slug)}))
    assert register.paired_learning_wang_entries(root)[0]['status']=='complete_pending_independent_native_verification'
    collector=save(repo/'tools/collect_paired_learning_wang.py',{'test':'collector'})
    verifier=save(repo/'tools/verify_paired_parallel_native.py',{'test':'verifier'})
    inventory=save(directory/'artifact_inventory/paired.json',{'test':'backed_up'})
    endpoint=save(directory/'paired_verified_01/3class_endpoints.jsonl',{'test':'native'})
    proof=save(directory/'paired_verified_01/comparison.json',dict(
        schema='paired_learning_SNN_wang_verified_bank_v1',status='verified',jobs_manifest_sha256=digest(jobs),
        deployment_sha256=digest(state),collector_sha256=digest(collector),parallel_verifier_sha256=digest(verifier),
        jobs=[dict(ref=slug,status='verified',native_trials=570,verified_batches=36,source_bundle_sha256='source',
            inventory_sha256=digest(inventory),endpoint_path=str(endpoint),endpoint_sha256=digest(endpoint),
            parallel_native_verification=dict(status='verified',coverage=dict(canonical_trials=570,
                extra_replay_paths_used_as_observations=0),measured_replay_overlap_seconds=1.))]))
    row=register.paired_learning_wang_entries(root)[0]
    assert row['status']=='independently_verified_full_Wang_R1' and not row['results']['scientific_results_pending']
    assert not row['results']['human_fit_accepted'] and row['results']['extra_replays_used_as_observations']==0
    endpoint.write_text('changed')
    with pytest.raises(ValueError):register.paired_learning_wang_entries(root)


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
    endpoint=save(state.parent/'verified_01/controls.json',{'control_counts_only':True})
    save(state.parent/'verified_01/comparison.json',dict(schema='case_intrinsic_controls_verified_bank_v1',status='verified',
        jobs_manifest_sha256=digest(repo/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json'),jobs=[dict(ref='yasharrs/controls',
            status='verified',version=1,source_bundle_sha256='bundle',image_trials=0,endpoint_path=str(endpoint),endpoint_sha256=digest(endpoint),
            verified_batches=32,native_trials=640,background_crossings={},preferred_controls={},threshold_eligibility={},
            control_coverage={},interpretation='Technical controls only')]))
    verified=next(e for e in register.collect()['entries'] if e['id']==run)
    assert verified['status']=='independently_verified_controls_only'
    assert not verified['results']['scientific_results_pending'] and verified['results']['verified_controls']['native_trials']==640


def test_timing_and_floor_publish_correct_cohort_aggregates_without_capture_identities(tmp_path,monkeypatch):
    monkeypatch.setattr(register,'WORKSPACE',tmp_path)
    root=tmp_path/'work/iterative_human_fit'/register.PHASE;root.mkdir(parents=True)
    def save(relative,value):
        path=root/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value));return path
    selected=dict(subjects=20,block_files=60,trials=14400,frame_and_refresh_records=60,
        frame_configs=[[1,1,6]],refresh_hz_min_median_max=[75]*3,timed_subjects=18,timed_block_files=54,
        recorded={'trials':12960,'sequence_percentiles_ms':[88,90,106.75,108,228]},trials_without_display_timestamps=1440,
        subjects_without_display_timestamps=['DO_NOT_PUBLISH_SUBJECT'])
    save('experimental_timing_audit_20261101.json',dict(schema='experimental_display_and_modeled_embedding_timing_audit_v1',
        status='verified_read_only_no_fit_changes',source_commit='pinned',cohort={'sha256':'cohort','trials_sha256':'trials'},
        pinned_code=dict(canonical_sha256='code',target_refresh_hz=75,configured_frames_at75hz={'image':1,'isi':1,'mask':6},
            nominal_total_sequence_ms=8/75*1000,fixation_dwell_seconds=.5),actual_four_class_selected_cohort=selected,
        actual_three_class_selected_cohort=dict(subjects=20,block_files=60,trials=10800,timed_block_files=0,frame_and_refresh_records=0),
        selected_four_class_sources=[{'path':'DO_NOT_PUBLISH_RAW_MAT'}]))
    save('temporal_semantics_audit_20261101.json',dict(observation_model={'independent_additive_nondecision_t0_present':False},
        selected_evidence_windows_ms=[1000],full_window_is_not_added_to_neural_latency=True,raw_rows='DO_NOT_PUBLISH_ROWS'))
    loss={'total':.21,'choice_jsd':.32,'DT_quantile':.20,'RT_quantile':.17,'confidence_quantile':.11}
    worse=dict(loss,total=.22,choice_jsd=.26,DT_quantile=.25,RT_quantile=.21,confidence_quantile=.15)
    save('matched_case_human/diagnosis_3class_01/summary.json',dict(schema='read_only_K3_neural_observation_diagnosis_v1',
        verified_review=True,no_fitting=True,no_model_selection=True,new_neural_trials=0,scope={'native_repeats_per_image':1},
        source_heldout_predictions={'selected':dict(valid=148,exactly_at_gate_plus_dwell={'count':139,'fraction':139/148},
            ungated_same_physical_path_diagnostic=dict(valid=149,latency_s={'unique':148},L_vs_human_DT={'n':149,'rho':.045}))},
        grouped_losses={'source':{'reference':loss,'selected':worse}},human_image_means='DO_NOT_PUBLISH_IMAGE_ROWS'))
    entries=register.timing_and_floor_entries(root);text=json.dumps(entries)
    timing,diagnosis=entries
    assert timing['results']['selected_four_class']['timed_subjects']==18
    assert timing['results']['selected_four_class']['recorded']['trials']==12960
    assert timing['results']['selected_four_class_configured_only_subjects']==2
    assert timing['results']['evidence_windows_are_not_added_to_neural_latency']
    assert not timing['results']['independent_additive_nondecision_t0_present']
    assert diagnosis['results']['selected_paths_at_gate_plus_dwell']['count']==139
    assert diagnosis['results']['source_selected_minus_reference']['total']>0
    assert 'DO_NOT_PUBLISH' not in text


def test_registered_area_bank_and_fit_progress_are_not_scientific_acceptance(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();root=tmp_path/'work/iterative_human_fit'/register.PHASE
    monkeypatch.setattr(register,'ROOT',repo);monkeypatch.setattr(register,'WORKSPACE',tmp_path)
    def save(path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value));return path
    def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    code=repo/'behavioral/research/gap_integral_readout.py';code.parent.mkdir(parents=True);code.write_text('unchanged')
    base=root/'gap_integral_readout';registered=save(base/'protocol_01.json',dict(
        schema='registered_gap_integral_readout_hypothesis_v1',created_at='before_fit',configs=[{}]*24,
        code_sha256=digest(code),human_outcomes_used_for_config_values=False,independent_final_test=False,
        hypothesis_motivated_by_prior_human_results=True,minimum_dwell_ms=50,area_units='Hz*s',integration='causal',tie_rule='terminal',
        scope={'new_neural_trials':0,'total_views':880},fixed={'independent_nondecision_t0':False},
        budgets={'local_fit_seconds_per_task':2700},acceptance={'full_human_fit_acceptance_met':False}))
    bank=save(base/'bank_3class/manifest.json',dict(hypothesis_sha256=digest(registered),base_view_count=496,added_view_count=384,
        views=[{}]*880,raw_rows='DO_NOT_PUBLISH_ROWS'))
    coverage={'subjects':20,'covered_human_trials':3000,'native_repeats_per_image':1}
    save(bank.with_name('integration_validation.json'),dict(status='passed',task='3class',bank_sha256=digest(bank),
        old_496_exactly_preserved=True,new_neural_trials=0,native_repeats_per_image=1,coverage=coverage,
        eligible_views=225,eligible_new_area_views=98,human_trials=3000,physical_models=16))
    folder=base/'fit_3class'
    save(folder/'protocol.json',dict(pipeline_tool='tools/fit_gap_integral_humans.py',bank_sha256=digest(bank),
        independent_final_test=False,new_neural_trials=0,eligible_views=list(range(225)),folds={'subject':{'DO_NOT_PUBLISH_SUBJECT':0}}))
    save(folder/'progress.json',dict(status='running',phase='inner_refined_confirmation',fold=1,elapsed_seconds=100,remaining_seconds=2150,
        raw_rows='DO_NOT_PUBLISH_PROGRESS'))
    save(folder/'partial.json',dict(folds=[{'status':'converged'},{'status':'failed'}]))
    save(root/'matched_case_human/fit_3class/result.json',dict(status='complete',task='3class',wall_seconds=407.672))
    entries=register.gap_integral_entries(root);registered_entry,bank_entry,fit=entries
    assert registered_entry['status']=='registered_adaptive_internal_hypothesis'
    assert bank_entry['results']['eligible_new_area_views']==98
    assert fit['status']=='progress_running' and not fit['results']['fit_complete']
    assert fit['results']['completed_outer_folds']==1 and fit['results']['independent_review_pending']
    assert fit['results']['recorded_attempt_allowance_seconds']==2250
    assert fit['results']['retained_previous_fit_wall_seconds']==407.672
    assert not fit['results']['process_liveness_verified'] and not fit['results']['full_human_fit_acceptance_met']
    assert 'DO_NOT_PUBLISH' not in json.dumps(entries)
    save(folder/'result.json',dict(status='complete',folds=[{}]*10))
    terminal=register.gap_integral_entries(root)[-1]
    assert terminal['status']=='fit_complete' and terminal['results']['fit_complete']
    assert terminal['results']['completed_outer_folds']==10 and terminal['results']['independent_review_pending']


def test_current_intrinsic_jobs_and_prospective_code_are_separate_from_fitted_results(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();root=tmp_path/'work/iterative_human_fit'/register.PHASE
    monkeypatch.setattr(register,'ROOT',repo);monkeypatch.setattr(register,'WORKSPACE',tmp_path)
    def save(path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value));return path
    for relative in ('vision/surrogate_conv3.py','vision/paired_sg_stdp_training.py','tools/prepare_paired_sg_stdp_pilot.py',
                     'behavioral/research/offset_observation.py'):
        path=repo/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('prospective_source_only')
    prospective=register.prospective_entries()
    assert len(prospective)==2 and all(e['status'].startswith('prospective_code_only') for e in prospective)
    assert prospective[0]['results']['new_training_jobs']==0 and prospective[1]['results']['new_fits']==0
    folder=root/'matched_case_human/fit_4class'
    save(folder/'protocol.json',{})
    save(folder/'progress.json',dict(status='running',phase='stale_stage',subject='DO_NOT_PUBLISH_SUBJECT'))
    save(folder/'result.json',dict(status='complete',folds=[dict(private_subject='DO_NOT_PUBLISH_SUBJECT')]*10,wall_seconds=807.))
    fit=register.current_local_fit_entries(root)[0]
    assert fit['status']=='fit_complete_review_pending' and fit['results']['completed_outer_folds']==10
    assert fit['results']['actual_current_fit_wall_seconds']==807. and fit['results']['independent_review_pending']
    run=register.PHASE+'-intrimg-4t-v1';manifest_path=repo/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json'
    state_path=tmp_path/'work/kaggle_parallel_vision'/run/'deployment.json'
    job=dict(job='intrinsic',case_control_feasible_image_search=True,snn_training=False,human_data_uploaded=False,
        full_human_fit_acceptance_met=False,snn_case='trained',account='account',kernel_slug='account/intrinsic',
        snn_case_identity={'checkpoint_sha256':'checkpoint'},bundle_sha256='bundle',wall_seconds=3600,round_account_budget_seconds=18000,
        varied_intrinsic_dimensions=['w_plus','inhibition_scale'],varied_sensory_dimensions=['gain'],
        native_plan=dict(candidates=[{}]*4,human_outcomes_included=False,coverage={'settings':4,'image_trials':800},
            coordinate_selection={'source':'controls_only'},plan_sha256='plan'),raw_human_rows='DO_NOT_PUBLISH_ROWS')
    save(manifest_path,dict(run_id=run,jobs=[job]));save(state_path,dict(jobs={'intrinsic':dict(status='RUNNING',version_number=1)}))
    save(root/'intrinsic_images_preparation_01.json',dict(jobs=[dict(jobs=str(manifest_path),state=str(state_path),task='4class')]))
    entries=register.intrinsic_image_entries(root)
    assert entries[0]['status']=='RUNNING' and entries[0]['results']['scientific_results_pending']
    assert entries[0]['results']['coverage']['image_trials']==800
    save(state_path,dict(jobs={'intrinsic':dict(status='COMPLETE',version_number=1)}))
    assert register.intrinsic_image_entries(root)[0]['status']=='complete_pending_independent_native_verification'
    assert 'DO_NOT_PUBLISH' not in json.dumps([*prospective,fit,*entries])


def test_actual_paired_submission_replaces_prospective_status_and_uses_exact_fresh_measurement(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(register,'ROOT',repo);monkeypatch.setattr(register,'WORKSPACE',tmp_path)
    def save(path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value));return path
    for relative in ('vision/surrogate_conv3.py','vision/paired_sg_stdp_training.py','tools/prepare_paired_sg_stdp_pilot.py'):
        p=repo/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('prospective')
    run=register.PHASE+'-sg-stdp-3c-v1';ref='owner/paired'
    job=dict(job='paired',family='paired_sg_stdp',stage='research_paired_sg_stdp_pilot',tasks=['3class'],max_epochs=2,
        preprocessing='gray_background',human_data_uploaded=False,test_selection=False,wang_simulated=False,human_fit_accepted=False,
        kernel_slug=ref,account='owner',bundle_sha256='bundle',requested_machine_shape='NvidiaTeslaT4',initial_identity={'checkpoint_sha256':'checkpoint'},
        frozen_layers=[1,2],fixed_channel_thresholds={'sha256':'thresholds'},seed=0,noise_levels=[0,.68,.74,.8,.86,.92],learning_rate=.0004,
        SG={'teacher':'diagnostic_only'},STDP={'kwta':8},matched_input_protocol='same presentations',diagnostic_scope='TRAINonly',
        wall_seconds=3600,save_reserve_seconds=300,round_account_budget_seconds=18000)
    save(repo/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json',dict(run_id=run,jobs=[job]))
    base=tmp_path/'work/kaggle_parallel_vision'/run;state=base/'deployment.json'
    save(state,dict(jobs={'paired':dict(status='RUNNING',version_number=1,ref=ref,machine_shape='NvidiaTeslaT4')}))
    now=datetime.now(timezone.utc)
    sample=dict(ref=ref,version_number=1,source='notebook_nvidia_smi',measured_at=now.isoformat(),gpus=[dict(index=0,utilization_percent=85)])
    progress=dict(task='3class',family='paired_sg_stdp',phase='paired_conv3_training',done=20,total=200,epoch=1,
        matched_completed_pairs=20,measured_at=now.isoformat(),DO_NOT_PUBLISH='rawhuman')
    log=save(base/'artifact_backups/live-log.json',dict(schema='vision_live_log_backup_v1',source='kaggle_exact_version_log_stream',
        ref=ref,version_number=1,captured_at=now.isoformat(),events=[dict(data='VISION_TRAIN '+json.dumps(progress)+'\nVISION_GPU '+json.dumps(sample))]))
    save(base/'artifact_inventory/paired.json',dict(ref=ref,version_number=1,live_log_backup={'manifest_path':str(log)}))
    entry=register.paired_sg_entries()[0]
    assert entry['status']=='RUNNING' and entry['results']['submitted']
    signals=entry['results']['captured_worker_signals']
    assert signals['gpu_is_fresh'] and signals['gpu']['gpus'][0]['utilization_percent']==85
    assert signals['progress']['matched_completed_pairs']==20 and not signals['process_liveness_verified']
    assert register.prospective_entries()==[] and 'DO_NOT_PUBLISH' not in json.dumps(entry)
    sample['measured_at']=(now-timedelta(seconds=200)).isoformat()
    save(log,dict(schema='vision_live_log_backup_v1',source='kaggle_exact_version_log_stream',ref=ref,version_number=1,
        events=[dict(data='VISION_GPU '+json.dumps(sample))]))
    assert not register.paired_sg_entries()[0]['results']['captured_worker_signals']['gpu_is_fresh']
    sample['ref']='another/notebook'
    save(log,dict(schema='vision_live_log_backup_v1',source='kaggle_exact_version_log_stream',ref=ref,version_number=1,
        events=[dict(data='VISION_GPU '+json.dumps(sample))]))
    assert register.paired_sg_entries()[0]['results']['captured_worker_signals']['gpu'] is None
    sample.update(ref=ref,measured_at=now.isoformat(),gpus=[])
    save(log,dict(schema='vision_live_log_backup_v1',source='kaggle_exact_version_log_stream',ref=ref,version_number=1,
        events=[dict(data='VISION_GPU '+json.dumps(sample))]))
    rejected=register.paired_sg_entries()[0]['results']['captured_worker_signals']
    assert rejected['gpu'] is None and not rejected['gpu_is_fresh']
    reviewer=repo/'tools/review_paired_sg_stdp.py';reviewer.parent.mkdir(parents=True,exist_ok=True);reviewer.write_text('artifact audit source')
    saved=save(state,dict(jobs={'paired':dict(status='COMPLETE',version_number=1,ref=ref,machine_shape='NvidiaTeslaT4')}))
    inventory=base/'artifact_inventory/paired.json'
    manifest=repo/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json'
    review=dict(schema='verified_paired_conv3_training_artifacts_v1',status='verified_artifacts_and_physical_inference',
        ref=ref,version=1,jobs_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        deployment_sha256=hashlib.sha256(state.read_bytes()).hexdigest(),inventory_sha256=hashlib.sha256(inventory.read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(reviewer.read_bytes()).hexdigest(),completed_pairs=1794,full_epochs=2,human_fit_accepted=False,
        training_diagnostic_scores_independently_recomputed=False,baseline_diagnostic={'records':[]},arms={},
        recorded_Torch_version='2.11',audit_Torch_version='2.6')
    review_path=save(base/'learning_review_01/comparison.json',review)
    audited=register.paired_sg_entries()[0]
    assert audited['status']=='verified_artifacts_and_physical_inference' and audited['results']['training_artifacts_verified']
    assert not audited['results']['training_outcomes_verified'] and not audited['results']['training_diagnostic_scores_independently_recomputed']
    assert not audited['results']['actual_GPU_resume_parity_tested'] and not audited['results']['human_fit_accepted']
    review['code_sha256']='changed';save(review_path,review)
    import pytest
    with pytest.raises(ValueError):register.paired_sg_entries()
def test_four_case_feature_execution_is_not_training_or_a_verified_human_result(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir()
    monkeypatch.setattr(register,'ROOT',repo);monkeypatch.setattr(register,'WORKSPACE',tmp_path)
    run=register.PHASE+'-paired-learning-cache-v1'
    folder=repo/'dist/kaggle_parallel_vision'/run;folder.mkdir(parents=True)
    job=dict(job='cache',family='paired_learning_cache',stage='research_paired_learning_cache',
        cases=['original','physical_initial','sg','class_stdp'],required_GPU_workers=2,expected_rows=7380,
        snn_training=False,human_data_uploaded=False,teacher_head_used_for_inference=False,
        account='ibrainbytes',kernel_slug='ibrainbytes/cache',bundle_sha256='bundle',
        trained_cases={'sg':{'parameter_sha256':'sg'},'class_stdp':{'parameter_sha256':'stdp'}})
    (folder/'jobs_manifest.json').write_text(json.dumps(dict(run_id=run,jobs=[job])))
    state=tmp_path/'work/kaggle_parallel_vision'/run/'deployment.json';state.parent.mkdir(parents=True)
    saved=dict(ref=job['kernel_slug'],version_number=1,status='RUNNING')
    def write_state():state.write_text(json.dumps({'jobs':{'cache':saved}}))
    write_state();entry=register.paired_learning_cache_entries()[0]
    assert entry['status']=='RUNNING'
    assert entry['results']['submitted'] and not entry['results']['scientific_features_verified']
    assert not entry['results']['human_fit_accepted'] and not entry['results']['snn_training']
    saved['status']='COMPLETE';write_state()
    assert register.paired_learning_cache_entries()[0]['status']=='complete_pending_independent_feature_verification'
    saved['version_number']=True;write_state()
    with pytest.raises(ValueError,match='exact-version'):
        register.paired_learning_cache_entries()


def test_paired_connector_register_retains_partial_cases_without_a_human_claim(tmp_path,monkeypatch):
    monkeypatch.setattr(register,'WORKSPACE',tmp_path)
    root=tmp_path/'work/iterative_human_fit'/register.PHASE
    folder=root/'paired_learning_analysis_01';folder.mkdir(parents=True)
    (folder/'protocol.json').write_text(json.dumps(dict(schema='paired_learning_conditional_TRAIN_comparison_v1',
        cases=['original','physical_initial','sg','class_stdp'],human_data_used=False,no_TEST_selection=True,budget_seconds=2100)))
    (folder/'sg_stage.json').write_text(json.dumps(dict(phase='nested_visual_TRAIN_fit')))
    row=register.paired_learning_local_entries(root)[0]
    assert row['status']=='progress_recorded' and row['results']['completed_cases']==0
    assert not row['results']['human_fit_accepted'] and not row['results']['process_liveness_verified']
    case=folder/'sg';case.mkdir();report=case/'comparison.json';report.write_text('{"status":"complete"}')
    review=folder/'sg_review';review.mkdir()
    (review/'comparison.json').write_text(json.dumps(dict(schema='independently_verified_paired_learning_kernel_TRAIN_v1',
        status='verified',case='sg',comparison_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
        contexts_replayed=41,normal_equation_fits_checked=369,nested_metrics={},model_sha256='model',
        case_identity={},max_relative_residual=1e-13)))
    row=register.paired_learning_local_entries(root)[0]
    assert row['results']['completed_cases']==1 and row['status']=='progress_recorded'
    report.write_text('{}')
    with pytest.raises(ValueError,match='binding'):
        register.paired_learning_local_entries(root)
