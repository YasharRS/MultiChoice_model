from datetime import datetime,timedelta,timezone
import io
from rich.console import Console
from tools import research_dashboard as ui


def fixture():
    now=datetime(2026,10,31,9,tzinfo=timezone.utc);rows=[]
    for k,account in [(3,'yasharrs'),(4,'yasharrshahir')]:
        spec=dict(kernel_slug=account+'/run',run_id='current',n_choices=k,gpu_required=True,
            native_plan=dict(candidates=[dict(id='a',evidence_case='reference-global-temporal',gain=8.,window_ms=1000.)],
                batches=[dict(items=[{}]*20,setting=dict(id='a')) for _ in range(10)]))
        rows.append(dict(account=account,job=account,version=1,url='https://www.kaggle.com/code/'+account+'/run',
            status='RUNNING',job_spec=spec,progress=dict(phase='intrinsic_search',condition='a/batch3',
                batches_done=3,batches_total=10,remaining_work_seconds=600.,measured_at=now.isoformat()),
            gpu=dict(ref=spec['kernel_slug'],version_number=1,measured_at=now.isoformat(),gpus=[dict(index=0,name='Tesla T4',utilization_percent=85,memory_used_bytes=1024**2)]),
            backup=dict(available_files=0,downloaded_files=0,backup_complete=False)))
    for account,status in [('yshahir','COMPLETE'),('thisisyrs','ERROR')]:
        rows.append(dict(account=account,version=1,status=status,job_spec=dict(run_id='old',gpu_required=True)))
    return dict(round_id='round',updated_at=now,rows=rows,local=[],context=dict(focus_run_id='current')),now


def text(value,now,width=160,height=44,**options):
    stream=io.StringIO();console=Console(file=stream,width=width,height=height,color_system=None)
    console.print(ui.build_dashboard(value,width=width,height=height,now=now,**options))
    return stream.getvalue()


def test_exact_version_measurement_is_required_and_complete_is_not_live():
    v,now=fixture();r=v['rows'][0]
    assert ui.gpu_rows(r,now)[0]['fresh']
    assert not ui.gpu_rows(r,now+timedelta(seconds=91))[0]['fresh']
    r['gpu']['version_number']=2;assert ui.gpu_rows(r,now)==[]
    r['gpu']['version_number']=1;r['status']='COMPLETE'
    assert not ui.gpu_rows(r,now)[0]['fresh']


def test_six_account_overview_shows_real_quota_separately_from_utilization():
    v,now=fixture()
    for account in ('aahm18766','ibrainbytes'):
        v['rows'].append(dict(account=account,status='QUEUED',version=1,job_spec={'gpu_required':True},backup={}))
    v['account_quotas']={a:dict(remaining_hours=29.75,checked_at=now.isoformat(),status='available') for a in ('aahm18766','ibrainbytes')}
    for width in (95,160):
        rendered=text(v,now,width=width,height=44,overview=True)
        assert 'aahm18766' in rendered and 'ibrainbytes' in rendered and '29.75h left' in rendered
        assert 'ALL 6 ACCOUNTS' in rendered and '85% LIVE' in rendered


def test_historical_error_is_not_a_current_notebook_failure_and_all_accounts_stay_visible():
    v,now=fixture();assert len(ui.current_rows(v))==2
    rendered=text(v,now)
    assert all(name in rendered for name in ('yasharrs','yasharrshahir','yshahir','thisisyrs'))
    assert 'Kaggle ERROR' not in rendered
    assert 'awaiting Kaggle publication' in rendered and '0/0' not in rendered
    assert '85%' in rendered and 'LIVE' in rendered
    assert 'Human fit: NOT ACCEPTED' in rendered


def test_kaggle_complete_never_fabricates_full_coverage():
    v,now=fixture();r=v['rows'][0];r['status']='COMPLETE'
    assert ui.progress(r)['done']==3 and ui.progress(r)['percent']==30.
    assert 'validate coverage' in ui.phase(r)
    r['progress']['batches_total']=11;assert ui.progress(r) is None


def test_error_card_shows_the_captured_pre_simulation_failure():
    v,now=fixture();r=v['rows'][0]
    r.update(status='ERROR',stage_line='Source package assembly failed before native simulation',
             failure_message="NameError: name 'zipfile' is not defined")
    assert ui.phase(r)=='Source package assembly failed before native simulation'
    rendered=text(v,now)
    assert 'zipfile' in rendered


def test_platform_deadline_is_not_presented_as_a_user_time_budget():
    v,now=fixture();v['rows'][0]['job_spec']['time_limit_origin']='kaggle_platform'
    rendered=text(v,now)
    assert 'Kaggle session time left:' in rendered


def test_full_progress_requires_matching_verified_native_files_not_complete_status():
    v,now=fixture();r=v['rows'][0];r['status']='COMPLETE'
    r['native_validation']=dict(status='verified',errors=[],ref=r['job_spec']['kernel_slug'],version=1,verified_batches=10,native_trials=200)
    assert ui.progress(r)['source']=='verified_raw' and ui.progress(r)['done']==10
    assert 'Native coverage verified' in ui.phase(r)
    r['human_comparison_stage']='reviewed_not_promoted'
    assert ui.phase(r)=='Native verified; human comparison reviewed'
    r['native_validation']['version']=2
    assert ui.progress(r)['source']=='worker_log' and ui.progress(r)['done']==3


def test_valid_raw_simulation_can_still_fail_the_registered_background_gate():
    v,now=fixture();r=v['rows'][0];r['status']='COMPLETE'
    r['job_spec']['native_plan'].update(stage='robust_subset_repeated')
    r['job_spec']['decision_readout']=dict(threshold_hz=30.)
    r['native_validation']=dict(status='verified',errors=[],ref=r['job_spec']['kernel_slug'],version=1,
        verified_batches=10,native_trials=200,threshold_eligibility={'a':{'30.0':False}},background_crossings={'a':{'30.0':2}})
    assert ui.progress(r)['source']=='verified_raw'
    assert 'human fit ineligible' in ui.phase(r)
    assert '2/20' in ui.background_failure(r)
    r['native_validation']['version']=2
    assert ui.background_failure(r) is None


def test_r10_observer_comparison_is_not_labelled_as_an_r1_pilot_or_promoted():
    reviewed=dict(schema='reviewed_fixed_r10_pipeline_observers_v1',status='verified',task='3class',
        aggregate={'reference':{'total':.2},'candidate':{'total':.19}},
        neural={'reference':[{'n':100,'accuracy':.4}],'candidate':[{'n':100,'accuracy':.5}]},
        source_heldout_predictions={'reference':[{}]*1500})
    task=ui.reviewed_human_task(reviewed)
    assert task['heldout_patterns']['selected']['accuracy']==.5
    assert task['display_scope']=='R10 / 150 noisy images / fixed pipelines'
    assert not task['promoted'] and 'candidate' in reviewed['aggregate'] and 'selected' not in reviewed['aggregate']


def test_confidence_followup_is_labelled_as_fixed_choices_and_times():
    v,now=fixture();v['context']['confidence_only_followup']={'4class':{'reference':{'confidence_quantile':.209},'selected':{'confidence_quantile':.201}}}
    stream=io.StringIO();Console(file=stream,width=180,color_system=None).print(ui.fit_panel(v))
    shown=stream.getvalue()
    assert 'Stage4 confidence-only error' in shown and '0.209 → 0.201' in shown
    assert 'Choices and times fixed' in shown


def test_eta_uses_only_advancing_observed_batch_intervals():
    v,now=fixture();r=v['rows'][0]
    r['progress_history']=[dict(phase='compiling',elapsed_seconds=9999)]
    assert ui.eta(r) is None
    r['progress_history']+=[dict(batches_done=n,batches_total=10,measured_at=(now+timedelta(seconds=20*n)).isoformat()) for n in (1,2,3)]
    assert ui.eta(r)==140.


def test_small_terminal_can_switch_task_without_losing_accounts_or_opening_anything():
    v,now=fixture();first=text(v,now,width=80,height=34,selected_task=0)
    second=text(v,now,width=80,height=34,selected_task=1)
    assert '3 CHOICES' in first and '4 CHOICES' in second
    assert 'thisisyrs' in first and 'thisisyrs' in second
    assert 'Q quit' in first and 'does not stop Kaggle' in first


def test_log_view_keeps_gpu_stream_out_and_does_not_render_remote_markup():
    v,now=fixture();v['rows'][0]['all_lines']=['WANG_GPU {}','[red]plain message[/red]',
        'WANG_PROGRESS {"phase":"intrinsic_search","batches_done":3,"batches_total":10}']
    rendered=text(v,now,logs=True)
    assert 'WANG_GPU' not in rendered and '[red]plain message[/red]' in rendered
    assert '3/10 batches' in rendered


def test_more_than_two_current_jobs_are_accessible_in_pages_and_by_notebook_key(monkeypatch,tmp_path):
    v,now=fixture();opened=[]
    for row in v['rows'][2:]:
        row.update(status='RUNNING',url='https://www.kaggle.com/code/'+row['account']+'/current')
    second=text(v,now,selected_task=1)
    assert '[3]' in second and '[4]' in second and '3-4/4' in second
    monkeypatch.setattr(ui.webbrowser,'open',lambda url:opened.append(url))
    ui.open_action('4',v,tmp_path/'repo')
    assert opened==[v['rows'][3]['url']]


def test_cpu_records_are_not_labeled_as_verified_live_processes():
    v,now=fixture();v['local']=[dict(task='3class',stage='human fit',status='running',phase='Powell',progress_age_seconds=900)]
    rendered=text(v,now,cpu=True)
    assert 'Powell' in rendered and 'Saved progress is not proof' in rendered


def test_current_coupling_errors_are_not_confused_with_the_old_readout_comparison():
    v,now=fixture();scores=dict(choice_jsd=.2,time_quantile=.3,confidence_quantile=.1)
    v['context'].update(fit_report_kind='coupling',fit_report=dict(tasks={'3class':dict(
        heldout_patterns=dict(reference=dict(accuracy=.4),selected=dict(accuracy=.5)),
        aggregate=dict(reference=scores,selected=scores),relative_total_error_increase=-.01,promoted=False)}))
    rendered=text(v,now)
    assert 'Choice error' in rendered and '40.0% → 50.0%' in rendered
    assert 'good human fit not established' in rendered and 'current-stage human fit pending' not in rendered


def test_latest_verified_causal_comparison_takes_priority_and_links_actual_native_proof(tmp_path,monkeypatch):
    import json
    from tools import watch_research
    root=tmp_path/'repo';root.mkdir();work=tmp_path/'work';phase=work/'iterative_human_fit/round';phase.mkdir(parents=True)
    latest=work/'causal/comparison.json';latest.parent.mkdir()
    latest.write_text(json.dumps(dict(status='complete_verified',tasks={'3class':{'promoted':False}})))
    old=work/'old/comparison.json';old.parent.mkdir();old.write_text(json.dumps(dict(status='complete_verified',tasks={})))
    (phase/'continuation.json').write_text(json.dumps(dict(controlled_coupling=dict(complete_comparison=str(old)),
        causal_native_comparison=dict(complete_comparison=str(latest),run_ids=['current']))))
    monkeypatch.setattr(watch_research,'submitted',lambda root:[])
    v,_=fixture();updated=ui.attach_context(v,root)
    assert updated['context']['result_directory']==str(latest.parent)
    assert updated['context']['fit_report']['tasks']['3class']['promoted'] is False
    assert updated['rows'][0]['human_comparison_stage']=='reviewed_not_promoted'


def test_links_and_directory_actions_are_restricted_to_the_viewer_scope(tmp_path,monkeypatch):
    root=tmp_path/'repo';root.mkdir();v,_=fixture();opened=[]
    monkeypatch.setattr(ui.webbrowser,'open',lambda url:opened.append(url))
    ui.open_action('1',v,root);assert opened==[v['rows'][0]['url']]
    v['rows'][0]['url']='https://example.com/code/run';ui.open_action('1',v,root)
    assert len(opened)==1
    assert ui.managed(tmp_path/'private',root) is None
    assert ui.managed(root.parent/'work/results',root) is not None


def test_overview_keeps_all_accounts_and_ended_workers_distinct_from_live_measurements():
    v,now=fixture()
    rendered=text(v,now,overview=True)
    assert all(account in rendered for account in ui.ACCOUNTS)
    assert '85% LIVE' in rendered and 'Ended; no active run' in rendered
    assert '[4] thisisyrs' in rendered and 'ALL FOUR ACCOUNTS' in rendered
    assert 'Historical sample only' not in rendered
    for row in v['rows'][:2]:row['status']='COMPLETE'
    v['context']['research_stage']=dict(evidence_status='prepared_not_submitted',visual_status='complete_verified')
    rendered=text(v,now,overview=True)
    assert 'No tracked notebook is currently running.' in rendered
    assert 'NOT SUBMITTED' in rendered and '85% LIVE' not in rendered
    assert 'TRAIN connector review complete' in rendered
    narrow=text(v,now,width=80,height=34,overview=True)
    assert 'NOT SUBMITTED' in narrow and 'No tracked notebook is currently running' in narrow
    assert '[4] thisisyrs' in narrow and 'does not stop Kaggle' in narrow


def test_overview_read_failure_never_claims_no_notebooks_are_running():
    v,now=fixture()
    for row in v['rows']:row['status']='READ_ERROR'
    rendered=text(v,now,overview=True)
    assert 'activity is unconfirmed' in rendered
    assert 'No tracked notebook is currently running' not in rendered


def test_new_submitted_causal_stage_does_not_keep_the_local_not_submitted_banner():
    v,now=fixture();v['context']['research_stage']=dict(evidence_status='prepared_not_submitted')
    v['rows'][0]['job_spec']['controlled_coupling_design']='causal_train_v1'
    assert 'NOT SUBMITTED' not in text(v,now,overview=True)


def test_overview_number_keys_open_each_account_including_historical_fourth(tmp_path,monkeypatch):
    v,now=fixture();opened=[]
    v['rows'][3]['url']='https://www.kaggle.com/code/thisisyrs/previous'
    monkeypatch.setattr(ui.webbrowser,'open',lambda url:opened.append(url))
    ui.open_action('4',v,tmp_path/'repo',overview=True)
    assert opened==['https://www.kaggle.com/code/thisisyrs/previous']
    assert '[4] thisisyrs' in text(v,now,width=80,height=34,overview=True)


def test_artifact_view_counts_only_available_files_and_does_not_invent_weights():
    v,now=fixture();v['rows'][0]['artifact_details']=dict(bytes=1024,categories=ui.artifact_categories([
        dict(name='population_activity.npz'),dict(name='input_model.npz'),dict(name='report.json')]))
    v['rows'][0]['backup']=dict(downloaded_files=3,available_files=3,backup_complete=True)
    rendered=text(v,now,artifacts=True)
    assert '3/3 files' in rendered and 'Weights / models: 1' in rendered
    assert 'Activity / features: 1' in rendered and 'do not retrain convolution weights' in rendered
