"""Read-only research routing and exact-version telemetry; no account calls."""
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from tools import watch_research as watch
from tools import watch_kaggle_vision as integrated


def test_full_image_reference_human_fits_are_visible_without_a_gpu_job(tmp_path):
    root=tmp_path/'repo';root.mkdir()
    p=root.parent/'work/iterative_human_fit/round/full_reference_fit/3class/progress.json'
    p.parent.mkdir(parents=True);p.write_text(json.dumps(dict(phase='fixed_model_observation_cv',status='running',grouping='source',fold=2)))
    state=watch.snapshot('round',root)
    assert any(r['stage']=='full-image R10 reference human fit' and r['fold']==2 for r in state['local'])


def test_linked_sustained_study_is_visible_without_claiming_live_process(tmp_path):
    root=tmp_path/'repo';root.mkdir();base=root.parent/'work/iterative_human_fit'
    fit=base/'readout/fit2_3class';fit.mkdir(parents=True)
    (fit/'progress.json').write_text(json.dumps(dict(task='3class',status='running',phase='complete')))
    parent=base/'round';parent.mkdir();(parent/'continuation.json').write_text(json.dumps(dict(readout_revision=dict(fits={'3class':str(fit)}))))
    first=watch.linked_readout_progress('round',root)
    assert first[0]['status']=='progress_recorded' and not first[0]['process_liveness_verified']
    (fit/'result.json').write_text(json.dumps(dict(status='complete',folds=[dict(grouping=g,fold=f,status='converged') for g in ('source','subject') for f in range(5)])))
    assert watch.linked_readout_progress('round',root)[0]['status']=='complete'
    assert any(r['stage']=='nested sustained-readout human comparison' for r in watch.snapshot('round',root)['local'])


def test_linked_readout_paths_cannot_read_unrelated_folders(tmp_path):
    root=tmp_path/'repo';root.mkdir();parent=root.parent/'work/iterative_human_fit/round';parent.mkdir(parents=True)
    outside=tmp_path/'unrelated';outside.mkdir();(outside/'progress.json').write_text(json.dumps(dict(task='3class',status='running')))
    (parent/'continuation.json').write_text(json.dumps(dict(readout_revision=dict(fits={'3class':str(outside)}))))
    assert watch.linked_readout_progress('round',root)==[]


def test_linked_coupling_fit_keeps_its_own_stage_and_does_not_replace_readout_history(tmp_path):
    root=tmp_path/'repo';root.mkdir();base=root.parent/'work/iterative_human_fit'
    fit=base/'coupling/fit_3class';fit.mkdir(parents=True)
    (fit/'progress.json').write_text(json.dumps(dict(task='3class',status='running',phase='inner_refined_confirmation',fold=2)))
    parent=base/'round';parent.mkdir();(parent/'continuation.json').write_text(json.dumps(dict(controlled_coupling=dict(fits={'3class':str(fit)}))))
    item=watch.linked_readout_progress('round',root)[0]
    assert item['stage']=='nested connector / input human comparison' and item['fold']==2
    assert item['status']=='progress_recorded' and item['process_liveness_verified'] is False


def fixture(root, run, account, *, status='RUNNING', version=1, stamp='2026-10-30T00:00:00Z'):
    job=dict(job=run,account=account,kernel_slug=account+'/'+run,family='stdp',gpu_required=True)
    path=root/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(stage='research_train',round_id='round',run_id=run,jobs=[job])))
    state=root.parent/'work/kaggle_parallel_vision'/run/'deployment.json'
    state.parent.mkdir(parents=True,exist_ok=True)
    state.write_text(json.dumps(dict(run_id=run,jobs={run:dict(ref=job['kernel_slug'],version_number=version,status=status,submitted_at=stamp)})))
    return job,state


def test_combined_view_chooses_active_exact_versions_and_ignores_rejected_submission(tmp_path):
    root=tmp_path/'repo'
    fixture(root,'old-smoke','yshahir',status='COMPLETE')
    fixture(root,'active','yshahir',stamp='2026-10-30T00:01:00Z')
    fixture(root,'rejected-title','yshahir',version=None,stamp='2026-10-30T00:03:00Z')
    fixture(root,'invalid-bool','yasharrs',version=True)
    for account in ('yasharrs','yasharrshahir','thisisyrs'):fixture(root,account+'-active',account)
    selected=watch.pick(watch.submitted(root,'round'))
    assert len(selected)==4
    assert next(e for e in selected if e['job']['account']=='yshahir')['job']['job']=='active'
    assert all(e['job']['job'] not in ('invalid-bool','rejected-title') for e in selected)


def test_two_active_notebooks_on_one_account_are_both_polled_and_retained(tmp_path,monkeypatch):
    root=tmp_path/'repo'
    fixture(root,'first-active','yshahir',stamp='2026-10-30T00:00:00Z')
    fixture(root,'second-active','yshahir',stamp='2026-10-30T00:01:00Z')
    fixture(root,'last-completed','yshahir',status='COMPLETE',stamp='2026-10-30T00:02:00Z')
    seen=[]
    def poll(job,saved,lines):
        seen.append(job['job'])
        return dict(account=job['account'],job=job['job'],version=1,status=saved['status'],all_lines=[])
    monkeypatch.setattr(watch,'poll_one',poll)
    value=watch.snapshot('round',root)
    assert set(seen)=={'first-active','second-active','last-completed'}
    assert len([r for r in value['rows'] if r['status']=='RUNNING'])==2


def test_fifth_and_sixth_accounts_keep_their_running_jobs_in_the_snapshot(tmp_path,monkeypatch):
    root=tmp_path/'repo'
    accounts=('yasharrs','yshahir','yasharrshahir','aahm18766','ibrainbytes')
    for account in accounts:fixture(root,account+'-active',account)
    monkeypatch.setattr(watch,'poll_one',lambda job,saved,lines:dict(account=job['account'],job=job['job'],version=1,status='RUNNING',all_lines=[]))
    value=watch.snapshot('round',root)
    assert {r['account'] for r in value['rows'] if r['status']=='RUNNING'}==set(accounts)
    assert any(r['account']=='thisisyrs' and r['status']=='IDLE' for r in value['rows'])


def test_matched_training_role_never_implies_human_fit_is_complete(tmp_path):
    root=tmp_path/'repo';job,state=fixture(root,'active','aahm18766')
    job.update(comparison_design='matched_activation_lower_layers_and_noise_v1',operation='train',tasks=['4class'],family='rstdp')
    row=watch.enrich(dict(status='RUNNING',all_lines=[]),dict(job=job,state_path=state),datetime.now(timezone.utc))
    assert 'human fit pending' in row['role'] and 'R-STDP' in row['role']
    job.update(operation='layer_audit')
    assert 'no human fit' in watch.enrich(dict(status='RUNNING',all_lines=[]),dict(job=job,state_path=state),datetime.now(timezone.utc))['role']


def test_variability_pilot_is_not_mislabeled_as_training_or_R10(tmp_path):
    root=tmp_path/'repo';job,state=fixture(root,'variability','yasharrs')
    job.update(current_variability_R1=True,n_choices=3,native_plan=dict(stage='shared_sensory_variability',
        coverage=dict(noisy_images=540),candidates=[dict(sensory_variability=dict(condition='mean_matched'))]))
    row=watch.enrich(dict(status='RUNNING',all_lines=[]),dict(job=job,state_path=state),datetime.now(timezone.utc))
    assert 'shared-input variability' in row['role'] and 'pairedR1' in row['role'] and 'full2000-neuron' in row['role']
    row=watch.enrich(dict(status='COMPLETE',all_lines=[]),dict(job=job,state_path=state),datetime.now(timezone.utc))
    assert 'not R10 or accepted human fit' in row['stage_line']


def test_failed_notebook_bootstrap_is_not_waiting_for_progress(tmp_path):
    root=tmp_path/'repo';job,state=fixture(root,'failed','yasharrs',status='ERROR')
    job['staged_intrinsic']=True
    row=watch.enrich(dict(status='ERROR',all_lines=["NameError: name 'zipfile' is not defined"]),
                     dict(job=job,state_path=state),datetime.now(timezone.utc))
    assert row['stage_line']=='Source package assembly failed before native simulation'
    assert row['failure_message']=="NameError: name 'zipfile' is not defined"
    assert not row['gpu_fresh']


def test_nested_subset_progress_never_claims_liveness_or_final_fit(tmp_path):
    base=tmp_path/'pooled_human_fit_20261101/new_fit';(base/'3class').mkdir(parents=True)
    (base/'plan.json').write_text(json.dumps({'schema':'staged_pooled_fit_execution_plan_v1'}))
    (base/'3class/progress.json').write_text(json.dumps({'stage':'observation_calibration','candidate':'staged-tau80','fold':1}))
    config={'staged_intrinsic':{'local_fitting_output':str(base)}}
    row=watch.staged_pooled_progress(config,tmp_path)[0]
    assert row['candidate']=='staged-tau80' and not row['process_liveness_verified'] and not row['human_fit_accepted']
    (base/'3class/result.json').write_text(json.dumps(dict(status='complete',outer_folds=[
        dict(grouping=g,fold=f,status='complete',calibrations=[{'status':'converged'}])
        for g in ('source','subject') for f in range(5)])))
    row=watch.staged_pooled_progress(config,tmp_path)[0]
    assert not row['fit_complete']
    (base/'3class/result.json').write_text(json.dumps(dict(status='complete',outer_folds=[
        dict(grouping=g,fold=f,status='complete',calibrations=[dict(status='converged',confidence=k,roles=['selected','reference'])
            for k in ('histogram','parametric')]) for g in ('source','subject') for f in range(5)])))
    row=watch.staged_pooled_progress(config,tmp_path)[0]
    assert row['status']=='complete' and row['fit_complete'] and not row['independent_review_verified']
    assert not row['human_fit_accepted'] and 'candidate' not in row


def test_numerical_completion_requires_hash_bound_replay_and_keeps_original_failures(tmp_path):
    import hashlib
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    base=tmp_path/'pooled_human_fit_20261101/new_fit';(base/'4class').mkdir(parents=True)
    (base/'plan.json').write_text(json.dumps({'schema':'staged_pooled_fit_execution_plan_v1'}))
    folds=[dict(grouping=g,fold=f,status='complete',calibrations=[dict(status='converged',confidence=k,roles=['selected','reference'])
        for k in ('histogram','parametric')]) for g in ('source','subject') for f in range(5)]
    folds[0]['status']='failed_calibrations';folds[0]['calibrations'][1]['status']='confidence_fit_failed'
    result=base/'4class/result.json';result.write_text(json.dumps(dict(status='failed_calibrations',outer_folds=folds)))
    ledger=base/'outer_ledger.json';ledger.write_text(json.dumps(dict(attempts=[dict(task='4class',result_sha256=digest(result))])))
    recovery=base/'recovery.json';recovery.write_text(json.dumps(dict(status='complete',prior_ledger_sha256=digest(ledger),
        cases=[dict(task='4class',case={'status':'converged'})])))
    summary=base/'comparison.json';summary.write_text(json.dumps(dict(schema='staged_pooled_human_comparison_v1',status='complete',
        binding=dict(ledger_path=str(ledger),ledger_sha256=digest(ledger),
            numerical_continuation_path=str(recovery),numerical_continuation_sha256=digest(recovery)),
        independent_arithmetic_review=dict(status='verified',all_required_views_verified=True,role_views_verified=80),
        tasks={'4class':{g:{r:{k:{'all_required_folds_valid':True} for k in ('histogram','parametric')}
            for r in ('selected','reference')} for g in ('source','subject')}})))
    section={'staged_intrinsic':dict(local_fitting_output=str(base),local_fit_comparison=dict(path=str(summary),sha256=digest(summary)))}
    row=next(r for r in watch.staged_pooled_progress(section,tmp_path) if r['task']=='4class')
    assert row['fit_complete'] and row['independent_review_verified'] and not row['human_fit_accepted']
    assert row['original_converged_calibrations']==19 and row['numerically_recovered_calibrations']==1
    assert row['calibrations_complete']==20
    recovery.write_text('{}')
    row=next(r for r in watch.staged_pooled_progress(section,tmp_path) if r['task']=='4class')
    assert not row['fit_complete'] and not row['independent_review_verified']


def test_gpu_requires_fresh_measurement_of_exact_notebook_and_version(tmp_path):
    root=tmp_path/'repo';job,state=fixture(root,'active','yshahir')
    entry=dict(job=job,state_path=state)
    now=datetime(2026,10,30,tzinfo=timezone.utc)
    sample=dict(ref=job['kernel_slug'],version_number=1,measured_at=now.isoformat(),
                gpus=[dict(index=0,utilization_percent=84,memory_used_bytes=1024**2)])
    def row(sample,status='RUNNING'):
        return watch.enrich(dict(status=status,all_lines=['VISION_GPU '+json.dumps(sample)]),entry,now)
    assert row(sample)['gpu_fresh']
    assert '(live)' in watch.gpu_label(row(sample))
    assert not row(dict(sample,ref='other/run'))['gpu_fresh']
    assert not row(dict(sample,version_number=2))['gpu_fresh']
    assert not row(sample,'COMPLETE')['gpu_fresh']
    stale=row(dict(sample,measured_at=(now-timedelta(seconds=91)).isoformat()))
    assert 'not live' in watch.gpu_label(stale)
    assert not row(dict(sample,measured_at='2026-10-30T00:00:00'))['gpu_fresh']
    cpu=watch.enrich(dict(status='RUNNING'),dict(entry,job=dict(job,gpu_required=False,operation='audit')),now)
    assert watch.gpu_label(cpu)=='CPU task; no GPU requested'


def test_current_R10_shard_is_full_noisy_planned_sampling_not_completed_human_fit(tmp_path):
    root=tmp_path/'repo';job,state=fixture(root,'r10','yshahir',status='QUEUED')
    job.update(current_trained_R10=True,n_choices=3,tasks=['3class'],native_execution='two_gpu_case_policy_v1',
        native_plan=dict(stage='robust_subset_repeated',coverage=dict(noisy_images=540,native_repeats_per_image=10,
            shard_index=1,shard_count=2),candidates=[{'circuit':{}}]))
    row=watch.enrich(dict(status='QUEUED',all_lines=[]),dict(job=job,state_path=state),datetime.now(timezone.utc))
    assert 'full540 noisy' in row['role'] and 'plannedR10' in row['role'] and 'two GPUs' in row['role']
    assert 'no SNN training' in row['role'] and not row['gpu_fresh']
    row=watch.enrich(dict(status='COMPLETE',all_lines=[]),dict(job=job,state_path=state),datetime.now(timezone.utc))
    assert 'local human-fit validation still required' in row['stage_line'] and not row['gpu_fresh']


def test_published_file_backup_counts_use_inventory_schema(tmp_path):
    root=tmp_path/'repo';job,state=fixture(root,'active','yshahir')
    path=state.parent/'artifact_inventory/active.json';path.parent.mkdir()
    path.write_text(json.dumps(dict(ref=job['kernel_slug'],version_number=1,status='backed_up',downloaded_files=48,currently_published_files=48)))
    row=watch.enrich(dict(status='COMPLETE'),dict(job=job,state_path=state),datetime.now(timezone.utc))
    assert row['backup']==dict(backup_complete=True,downloaded_files=48,available_files=48)


def test_retained_exact_version_progress_survives_empty_or_replayed_live_stream(tmp_path):
    root=tmp_path/'repo';job,state=fixture(root,'active','yshahir');entry=dict(job=job,state_path=state)
    now=datetime.now(timezone.utc);log=state.parent/'captured.json';inventory=state.parent/'artifact_inventory/active.json';inventory.parent.mkdir()
    sample=dict(ref=job['kernel_slug'],version_number=1,measured_at=now.isoformat(),gpus=[dict(index=0,utilization_percent=87,memory_used_bytes=1024**2)])
    later=dict(phase='intrinsic_search',measured_at=now.isoformat(),batches_done=12,batches_total=60)
    earlier=dict(later,measured_at=(now-timedelta(seconds=10)).isoformat(),batches_done=10)
    log.write_text(json.dumps(dict(schema='vision_live_log_backup_v1',source='kaggle_exact_version_log_stream',ref=job['kernel_slug'],version_number=1,note='بررسی 🧠',
        events=[dict(data='WANG_GPU '+json.dumps(sample)),dict(data='WANG_PROGRESS '+json.dumps(later))]),ensure_ascii=False),encoding='utf-8-sig')
    inventory.write_text(json.dumps(dict(ref=job['kernel_slug'],version_number=1,live_log_backup=dict(manifest_path=str(log)))))
    value=watch.enrich(dict(status='RUNNING',all_lines=['WANG_PROGRESS '+json.dumps(earlier)]),entry,now)
    assert value['gpu_fresh'] and '12/60' in value['stage_line']
    value=json.loads(log.read_text(encoding='utf-8-sig'));value['version_number']=2;log.write_text(json.dumps(value),encoding='utf-8-sig')
    assert not watch.enrich(dict(status='RUNNING',all_lines=[]),entry,now)['gpu_fresh']


def test_familiar_entrypoint_routes_research_before_old_wang_history(tmp_path,monkeypatch):
    monkeypatch.setattr(integrated,'ROOT',tmp_path)
    monkeypatch.setattr(watch,'latest_round',lambda root:'round')
    calls=[]
    monkeypatch.setattr(watch,'loop',lambda round_id,args,root:calls.append(round_id) or 0)
    monkeypatch.setattr(integrated,'_prefer_wang',lambda args:(_ for _ in ()).throw(AssertionError('Old Wang history must not override active research')))
    assert integrated.main(['--once','--plain'])==0 and calls==['round']


def test_default_view_follows_new_round_but_explicit_round_stays_pinned(tmp_path,monkeypatch):
    seen=[]
    monkeypatch.setattr(watch,'latest_round',lambda root:'new')
    monkeypatch.setattr(watch,'snapshot',lambda rid,root,memory:seen.append(rid) or {})
    monkeypatch.setattr(watch,'render',lambda value,plain:None)
    args=SimpleNamespace(plain=True,once=True,interval=30,follow_latest_research=True)
    assert watch.loop('old',args,tmp_path)==0 and seen==['new']
    args.follow_latest_research=False
    assert watch.loop('old',args,tmp_path)==0 and seen==['new','old']


def test_long_training_progress_remains_parseable_and_credentials_are_redacted():
    progress=dict(phase='training',policy_counts={f'images_class_{i}':100 for i in range(35)},token='private-value')
    lines=list(integrated._event_lines('VISION_TRAIN '+json.dumps(progress)))
    assert len(lines)==1 and len(lines[0])>700
    value=json.loads(lines[0].split(' ',1)[1])
    assert len(value['policy_counts'])==35 and 'private-value' not in lines[0]


def test_intrinsic_wang_progress_and_unused_accounts_are_explicit(tmp_path,monkeypatch):
    root=tmp_path/'repo';fixture(root,'intrinsic','yasharrs')
    now=datetime.now(timezone.utc)
    sample=dict(ref='yasharrs/intrinsic',version_number=1,measured_at=now.isoformat(),gpus=[dict(index=0,utilization_percent=71,memory_used_bytes=1024**2)])
    def poll(job,saved,lines):
        return dict(account=job['account'],job=job['job'],version=1,status='RUNNING',all_lines=[
            'WANG_GPU '+json.dumps(sample),'WANG_PROGRESS '+json.dumps(dict(phase='intrinsic_search',condition='sobol-00',batches_done=3,batches_total=60,remaining_work_seconds=1200))])
    monkeypatch.setattr(watch,'poll_one',poll)
    value=watch.snapshot('round',root)
    assert len(value['rows'])==4
    active=value['rows'][0]
    assert '3/60 batches' in active['stage_line'] and 'sobol-00' in active['stage_line'] and active['gpu_fresh']
    assert all(row['status']=='IDLE' and 'Not assigned' in watch.gpu_label(row) for row in value['rows'][1:])


def test_controller_status_stays_distinct_from_gpu_or_fitting_progress():
    label=watch.controller_label(dict(phase='waiting_for_existing_stage',part='s2'))
    assert label=='Waiting for current simulations, backups and human fits | s2'
    assert 'confirmation still required' in watch.controller_label(dict(phase='candidate_requires_full_noisy_repeated_confirmation'))


def test_direct_two_device_probe_stage_is_visible_without_inventing_gpu_usage(tmp_path):
    root=tmp_path/'repo';job,state=fixture(root,'two-device-probe','yasharrshahir')
    progress=dict(phase='dual_gpu_validation',condition='3choice full Wang / two physical GPUs',
        measured_at=datetime.now(timezone.utc).isoformat())
    row=watch.enrich(dict(status='RUNNING',all_lines=['WANG_STAGE '+json.dumps(progress)]),
        dict(job=job,state_path=state),datetime.now(timezone.utc))
    assert 'dual_gpu_validation' in row['stage_line'] and 'two physical GPUs' in row['stage_line']
    assert row['gpu'] is None and not row['gpu_fresh']


def test_new_fixed_input_controller_takes_precedence_over_finished_older_search(tmp_path,monkeypatch):
    root=tmp_path/'repo';fixture(root,'active','yasharrs')
    base=root.parent/'work/iterative_human_fit/round';base.mkdir(parents=True,exist_ok=True)
    (base/'capsule_intrinsic_controller.json').write_text(json.dumps(dict(round_id='round',status='needs_review',part='intrinsic-b1')))
    (base/'activation-intrinsic_controller.json').write_text(json.dumps(dict(round_id='round',status='running',part='activation-intrinsic-s1')))
    monkeypatch.setattr(watch,'poll_one',lambda job,saved,lines:dict(account=job['account'],job=job['job'],status='RUNNING',version=1,all_lines=[]))
    value=watch.snapshot('round',root)
    assert value['controller']['part']=='activation-intrinsic-s1'


def test_vision_firing_threshold_is_distinct_from_wang_hz_in_local_fit_labels():
    label=watch.local_label(dict(phase='clean_train',threshold=.5,alpha=1.,fold=2,remaining_seconds=100))
    assert 'Conv3 threshold 0.5' in label and 'fold 3/5' in label and '100s left' in label
    assert 'decision Hz 25' in watch.local_label(dict(phase='human_cv',threshold_hz=25))


def test_bayesian_parts_are_not_hidden_by_the_previous_sobol_progress(tmp_path,monkeypatch):
    root=tmp_path/'repo';fixture(root,'active','yasharrs')
    path=root.parent/'work/iterative_human_fit/round/cpu/3class/b1/progress.json';path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(status='complete',selected='bayes-00')))
    monkeypatch.setattr(watch,'poll_one',lambda job,saved,lines:dict(account=job['account'],job=job['job'],status='RUNNING',version=1,all_lines=[]))
    value=watch.snapshot('round',root)
    assert value['local'][0]['stage']=='b1' and value['local'][0]['selected']=='bayes-00'


def test_explicit_linked_confirmation_keeps_all_active_accounts_visible(tmp_path,monkeypatch):
    root=tmp_path/'repo'
    fixture(root,'reference','yshahir')
    fixture(root,'candidate','yasharrs')
    candidate=root/'dist/kaggle_parallel_vision/candidate/jobs_manifest.json'
    value=json.loads(candidate.read_text());value['round_id']='confirmation';candidate.write_text(json.dumps(value))
    fixture(root,'unrelated','yasharrshahir')
    unrelated=root/'dist/kaggle_parallel_vision/unrelated/jobs_manifest.json'
    value=json.loads(unrelated.read_text());value['round_id']='other';unrelated.write_text(json.dumps(value))
    continuation=root.parent/'work/iterative_human_fit/confirmation/continuation.json';continuation.parent.mkdir(parents=True)
    continuation.write_text(json.dumps(dict(dashboard_related_rounds=['round','confirmation'])))
    monkeypatch.setattr(watch,'poll_one',lambda job,saved,lines:dict(account=job['account'],job=job['job'],status=saved['status'],version=1,all_lines=[]))
    value=watch.snapshot('confirmation',root)
    active={r['account']:r['job'] for r in value['rows'] if r['status']!='IDLE'}
    assert active=={'yshahir':'reference','yasharrs':'candidate'}
    assert value['related_rounds']==['confirmation','round']


def test_dashboard_links_cannot_escape_the_named_research_phase(tmp_path):
    root=tmp_path/'repo';p=root.parent/'work/iterative_human_fit/round/continuation.json';p.parent.mkdir(parents=True)
    p.write_text(json.dumps(dict(dashboard_related_rounds=['../other'])))
    assert watch.related_rounds('round',root)==['round']


def test_measured_batch_eta_needs_recent_actual_native_progress():
    from datetime import timedelta
    now=datetime.now(timezone.utc)
    history=[dict(phase='full_repeated_evaluation',batches_done=10+i,batches_total=100,
        measured_at=(now-timedelta(seconds=120-20*i)).isoformat()) for i in range(7)]
    estimate=watch.measured_batch_eta(history,now)
    assert estimate['seconds']==1680 and estimate['observed_batches']==6
    assert watch.measured_batch_eta(history,now+timedelta(seconds=91)) is None
    assert watch.measured_batch_eta([dict(p,phase='parallel_gpu_validation_and_compile') for p in history],now) is None
    assert watch.measured_batch_eta([dict(p,batches_done=10) for p in history],now) is None


def test_current_R10_calibrations_are_distinct_and_do_not_claim_human_acceptance(tmp_path):
    workspace=tmp_path/'work';base=workspace/'pooled_human_fit_20261101/current_R10_fit'
    folder=base/'3class';folder.mkdir(parents=True)
    (base/'plan.json').write_text(json.dumps(dict(schema='current_reference_R10_local_fit_plan_v1')))
    result=dict(status='complete',outer_folds=[dict(grouping=g,fold=i,calibrations=[dict(confidence=c,status='converged') for c in ('histogram','parametric')])
        for g in ('source','subject') for i in range(5)])
    (folder/'result.json').write_text(json.dumps(result))
    section=dict(current_reference_R10=dict(fit_output=str(base),comparison_output=str(base.parent/'comparison')))
    first=watch.current_R10_progress(section,workspace)[0]
    assert first['calibrations_complete']==20 and first['fit_complete'] and 'full noisyR10' in first['stage']
    assert not first['independent_review_verified'] and not first['human_fit_accepted']
    result['outer_folds'][0]['calibrations'][0]['status']='failed'
    (folder/'result.json').write_text(json.dumps(result))
    second=watch.current_R10_progress(section,workspace)[0]
    assert not second['fit_complete'] and second['status']=='failed_or_incomplete'


def test_TRAIN_input_optimizer_completion_does_not_claim_held_validation_or_human_fit(tmp_path):
    base=tmp_path/'work/pooled_human_fit_20261101/fit';folder=base/'3class';folder.mkdir(parents=True)
    result=dict(status='initial_TRAIN_screen_complete',contexts=[dict(cases={}) for _ in range(10)])
    (folder/'result.json').write_text(json.dumps(result))
    section=dict(shared_input_variability=dict(fit_folder=str(base)))
    row=watch.shared_variability_progress(section,tmp_path/'work')[0]
    assert row['outer_folds_complete']==10 and row['status']=='complete'
    assert not row['held_outcomes_evaluated'] and not row['human_fit_accepted']
    assert 'native confirmation' in row['phase']


def test_adaptive_TRAIN_selection_lock_remains_distinct_from_held_human_evaluation(tmp_path):
    base=tmp_path/'work/pooled_human_fit_20261101/adaptive';folder=base/'4class';folder.mkdir(parents=True)
    (base/'plan.json').write_text(json.dumps(dict(expected_calibrations={'4class':116})))
    (folder/'result.json').write_text(json.dumps(dict(status='own_TRAIN_selection_locked',contexts=[dict(cases={}) for _ in range(10)])))
    section=dict(shared_input_variability=dict(adaptive_fit_folder=str(base)))
    row=watch.shared_variability_progress(section,tmp_path/'work')[0]
    assert row['status']=='complete' and row['fit_complete'] and row['calibrations_total']==116
    assert not row['held_outcomes_evaluated'] and not row['human_fit_accepted'] and not row['process_liveness_verified']
    assert 'held scoring pending' in row['phase'] and 'own-TRAIN GP' in row['stage']


def test_repeated_reference_and_actual_intrinsic_changes_have_distinct_roles(tmp_path):
    root=tmp_path/'repo';job,state=fixture(root,'repeat','yasharrs')
    circuit=dict(w_plus=1.6,inhibition_scale=1.,tau_nmda_ms=100.,background_scale=1.,selective_recurrence_scale=1.,excitatory_tau_ms=20.)
    job.update(n_choices=3,native_execution='two_gpu_repeated_v1',native_plan=dict(stage='robust_full_repeated',
        candidates=[dict(circuit=circuit)],coverage=dict(native_repeats_per_image=10,shard_index=0,shard_count=4)))
    def row():return watch.enrich(dict(status='RUNNING',all_lines=[]),dict(job=job,state_path=state),datetime.now(timezone.utc))
    assert 'original Wang' in row()['role'] and 'two-device backend' in row()['role']
    circuit['w_plus']=1.51
    assert 'tuned Wang' in row()['role']


def test_intrinsic_parameter_human_cv_is_visible_after_remote_notebook_completion(tmp_path,monkeypatch):
    root=tmp_path/'repo';job,state=fixture(root,'qualified','yasharrs',status='COMPLETE')
    manifest=root/'dist/kaggle_parallel_vision/qualified/jobs_manifest.json'
    value=json.loads(manifest.read_text());value['jobs'][0].update(operation='qualified_intrinsic_screen_r3',tasks=['3class'])
    manifest.write_text(json.dumps(value))
    path=state.parent/'human_fit/refined/progress.json';path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(status='running',phase='human_cv',fold=1,grouping='source')))
    (state.parent/'parameter_controller.json').write_text(json.dumps(dict(round_id='round',status='running',phase='local_all20_subject_and_source_validation')))
    monkeypatch.setattr(watch,'poll_one',lambda job,saved,lines:dict(account=job['account'],job=job['job'],status=saved['status'],version=1,all_lines=[]))
    value=watch.snapshot('round',root)
    assert value['rows'][0]['status']=='COMPLETE' and not value['rows'][0]['gpu_fresh']
    assert value['local'][0]['stage']=='paired intrinsic Wang human fit / refined'
    assert value['local'][0]['fold']==1 and 'all20 humans locally' in watch.controller_label(value['controller'])
