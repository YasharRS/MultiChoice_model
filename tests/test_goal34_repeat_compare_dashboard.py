from copy import deepcopy
from datetime import datetime,timedelta,timezone
import hashlib,json
from pathlib import Path
from rich.console import Console
import pytest
from tools import watch_research as watcher,research_dashboard as ui


def entries(tmp_path):
    folder=tmp_path/'work/kaggle_parallel_vision/goal34-incumbent-repeat-compare-current'
    folder.mkdir(parents=True);result=[]
    for r,account in ((1,'yasharrshahir'),(2,'yshahir')):
        job=dict(job='paired-r'+str(r),account=account,kernel_slug=account+'/paired-current',n_choices=4,
            tasks=['4class'],run_id=folder.name,incumbent_repeat_compare_v34=True,gpu_required=True,
            incumbent_precision_v34=False,native_plan=dict(additional_repeat=r,
                batches=[dict(items=[{}]*20)]*80,coverage=dict(native_data_paths=1440,
                    reused_R0_paths_per_condition=720,native_conditions_per_image=2)))
        result.append(dict(job=job,state_path=folder/'deployment.json',stamp='new',
            saved=dict(ref=job['kernel_slug'],version_number=1)))
    return folder,result


def test_current_two_notebook_scope_and_owned_controller(tmp_path):
    folder,items=entries(tmp_path)
    (folder/'class_shared_coupling_native_controller.json').write_text(json.dumps(dict(
        schema='finite_goal33_class_shared_native_controller_v33',status='running',phase='oldAx')))
    path=folder/'incumbent_repeat_compare_native_controller.json'
    record=dict(schema='finite_goal34_incumbent_repeat_compare_native_controller_v34',status='running',
        phase='monitoring_exact_versions',jobs_manifest=dict(path=str(folder/'jobs_manifest.json'),sha256='a'))
    path.write_text(json.dumps(record));value=watcher.repeat_compare_view(items)
    assert value['jobs']==2 and value['new_native_paths']==2880
    assert value['cached_R0_paths']==1440 and value['planned_R3_paths']==4320
    assert 'source_0 TRAIN choices only' in value['stage'] and 'NOT ACCEPTED' in value['stage']
    assert watcher.controller_label(value['controller']).startswith('Goal34 paired R3:')
    record['jobs_manifest']['path']=str(folder.parent/'foreign/jobs_manifest.json');path.write_text(json.dumps(record))
    assert watcher.repeat_compare_view(items)['controller'] is None


def test_roles_and_new_context_cannot_show_stale_Ax_observers(tmp_path):
    _,items=entries(tmp_path);now=datetime.now(timezone.utc)
    rows=[watcher.enrich(dict(account=e['job']['account'],status='RUNNING',version=1,lines=[]),e,now) for e in items]
    assert 'repeat 1: a1 vs a1.5' in rows[0]['role'] and 'repeat 2: a1 vs a1.5' in rows[1]['role']
    assert all('1440 NEW paths / 80 batches' in r['role'] and not r['gpu_fresh'] for r in rows)
    scope=watcher.repeat_compare_view(items)
    value=dict(rows=rows,round_id='round',local=[],updated_at=now,goal34_repeat_compare=scope,
        active_goal_stage=scope['stage'],goal33=dict(statistics={'4class':dict(pending_trials=[99])}))
    view=watcher.dashboard_context(value,tmp_path)
    assert 'goal33' not in view and view['context']['fit_report']=={}
    assert view['context']['fit_report_kind']=='Goal34_paired_R3_choice_confirmation'
    console=Console(record=True,width=190,height=48)
    console.print(ui.build_dashboard(view,width=190,height=48,overview=True))
    text=console.export_text()
    assert 'Goal34' in text and 'NOT ACCEPTED' in text
    assert 'Pending Ax trials' not in text and 'Goal33 Ax' not in text


def test_prepared_and_terminal_are_not_live_gpu_or_completed_human_fit(tmp_path):
    _,items=entries(tmp_path);now=datetime.now(timezone.utc);e=items[0]
    prepared=watcher.enrich(dict(account=e['job']['account'],status='NOT_SUBMITTED',version=None,lines=[]),e,now)
    assert 'Prepared locally' in prepared['stage_line'] and not prepared['gpu_fresh']
    terminal=watcher.enrich(dict(account=e['job']['account'],status='COMPLETE',version=1,lines=[]),e,now)
    assert 'paired R3 union' in terminal['stage_line'] and 'NOT ACCEPTED' in terminal['stage_line']
    assert not terminal['gpu_fresh']


def test_gpu_age_identity_and_progress_eta_remain_measured(tmp_path):
    _,items=entries(tmp_path);now=datetime.now(timezone.utc);e=items[0]
    history=[dict(phase='goal34_K4t5_paired_precision_additional_repeat_images',batches_total=80,
        batches_done=n,measured_at=(now-timedelta(seconds=(20-n)*15)).isoformat()) for n in (12,14,16,18,20)]
    sample=dict(ref=e['job']['kernel_slug'],version_number=1,measured_at=now.isoformat(),
        gpus=[dict(index=0,name='Tesla T4',utilization_percent=86,memory_used_bytes=1024**2)])
    row=dict(account=e['job']['account'],status='RUNNING',version=1,
        lines=['WANG_PROGRESS '+json.dumps(p) for p in history]+['WANG_GPU '+json.dumps(sample)])
    current=watcher.enrich(row,e,now)
    assert current['gpu_fresh'] and current['batch_eta']['seconds']==900
    assert ui.gpu_rows(current,now)[0]['fresh']
    assert not ui.gpu_rows(current,now+timedelta(seconds=91))[0]['fresh']
    current['gpu']['version_number']=2
    assert ui.gpu_rows(current,now)==[]


def test_prepared_actual_manifest_offline_without_remote_poll_or_state_mutation(tmp_path,monkeypatch):
    manifest=watcher.ROOT/'dist/kaggle_parallel_vision/goal34-incumbent-repeat-compare-20261105t091334z/jobs_manifest.json'
    assert manifest.exists();before=hashlib.sha256(manifest.read_bytes()).hexdigest()
    data=json.loads(manifest.read_text());state=tmp_path/'deployment.json'
    state.write_text(json.dumps(dict(schema='parallel_vision_deployment_v1',run_id=data['run_id'],jobs={})))
    state_before=state.read_bytes();round_id=data['round_id']
    monkeypatch.setattr(watcher,'poll_one',lambda *a:pytest.fail('Prepared version must not invoke Kaggle'))
    monkeypatch.setattr(watcher,'related_rounds',lambda *a:[round_id])
    value=watcher.snapshot(round_id,watcher.ROOT,jobs_path=manifest,state_path=state)
    assert len(value['rows'])==2 and {r['status'] for r in value['rows']}=={'NOT_SUBMITTED'}
    assert value['goal34_repeat_compare']['new_native_paths']==2880
    assert value['goal34_repeat_compare']['planned_R3_paths']==4320 and value['local']==[]
    assert all(r['version'] is None and not r['gpu_fresh'] for r in value['rows'])
    assert state.read_bytes()==state_before and hashlib.sha256(manifest.read_bytes()).hexdigest()==before


def test_explicit_foreign_submitted_ref_is_never_reinterpreted_as_prepared(tmp_path):
    manifest=watcher.ROOT/'dist/kaggle_parallel_vision/goal34-incumbent-repeat-compare-20261105t091334z/jobs_manifest.json'
    data=json.loads(manifest.read_text());job=data['jobs'][0];state=tmp_path/'wrong.json'
    state.write_text(json.dumps(dict(schema='parallel_vision_deployment_v1',run_id=data['run_id'],
        jobs={job['job']:dict(ref='foreign/notebook',version_number=1,status='RUNNING')})))
    with pytest.raises(ValueError,match='ref/version differs'):
        watcher.explicit_entries(manifest,state,data['round_id'])
