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


def test_full_progress_requires_matching_verified_native_files_not_complete_status():
    v,now=fixture();r=v['rows'][0];r['status']='COMPLETE'
    r['native_validation']=dict(status='verified',errors=[],ref=r['job_spec']['kernel_slug'],version=1,verified_batches=10,native_trials=200)
    assert ui.progress(r)['source']=='verified_raw' and ui.progress(r)['done']==10
    assert 'Native coverage verified' in ui.phase(r)
    r['human_comparison_stage']='reviewed_not_promoted'
    assert ui.phase(r)=='Native verified; human comparison reviewed'
    r['native_validation']['version']=2
    assert ui.progress(r)['source']=='worker_log' and ui.progress(r)['done']==3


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
    assert 'human-fit criteria still unmet' in rendered and 'current-stage human fit pending' not in rendered


def test_links_and_directory_actions_are_restricted_to_the_viewer_scope(tmp_path,monkeypatch):
    root=tmp_path/'repo';root.mkdir();v,_=fixture();opened=[]
    monkeypatch.setattr(ui.webbrowser,'open',lambda url:opened.append(url))
    ui.open_action('1',v,root);assert opened==[v['rows'][0]['url']]
    v['rows'][0]['url']='https://example.com/code/run';ui.open_action('1',v,root)
    assert len(opened)==1
    assert ui.managed(tmp_path/'private',root) is None
    assert ui.managed(root.parent/'work/results',root) is not None
