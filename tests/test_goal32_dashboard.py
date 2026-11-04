from datetime import datetime,timedelta,timezone
import json
import pytest

from tools import watch_research as dashboard
from tools import watch_kaggle_vision as launcher
from tools import research_dashboard as ui


def entry(tmp_path,task='3class',run='fresh32',stamp='2026-11-05T09:00:00Z'):
    spec=dict(job='K'+task[0],kernel_slug='account/'+run,tasks=[task],n_choices=int(task[0]),
        current_six_intrinsic=True,run_id=run,joint_intrinsic_design=dict(parameter_key='abcdef123456'),
        native_plan=dict(batches=[dict(items=[{}]*20) for _ in range(40)]))
    return dict(job=spec,state_path=tmp_path/run/'deployment.json',round_id='round',stamp=stamp,
        saved=dict(ref=spec['kernel_slug'],version_number=1))


def test_explicit_goal32_round_does_not_fall_back_to_old_view():
    m=dict(stage='research_goal32_six_intrinsic_actual_native_initial',round_id='new-round')
    assert launcher._research_manifest_round(m,dashboard)=='new-round'
    with pytest.raises(ValueError,match='explicit research round_id'):
        launcher._research_manifest_round(dict(stage=m['stage']),dashboard)
    assert launcher._research_manifest_round(dict(stage='reference_control'),dashboard) is None


def test_explicit_actual_shaped_prepared_six_job_view_never_polls_historical_jobs(tmp_path,monkeypatch):
    root=tmp_path/'repo';folder=root/'dist/kaggle_parallel_vision/fresh32';folder.mkdir(parents=True)
    statefolder=tmp_path/'work/kaggle_parallel_vision/fresh32';statefolder.mkdir(parents=True)
    jobs=[];saved={}
    for i,(task,account) in enumerate([('3class','yasharrs'),('3class','yshahir'),('3class','aahm18766'),
            ('4class','yasharrshahir'),('4class','ibrainbytes'),('4class','barekati77')]):
        j=entry(tmp_path,task)['job'];j.pop('current_six_intrinsic')
        j.update(job=f'point{i}',account=account,kernel_slug=account+'/point',current_goal32_six_intrinsic=True,
            current_joint_intrinsic_v30=True,stage='research_goal32_six_intrinsic_actual_native_initial')
        jobs.append(j);saved[j['job']]=dict(ref=j['kernel_slug'],version_number=None,status='PREPARED_NOT_SUBMITTED')
    manifest=dict(schema='parallel_vision_jobs_v1',run_id='fresh32',round_id='round',jobs=jobs,
        stage='research_goal32_six_intrinsic_actual_native_initial')
    jp=folder/'jobs_manifest.json';jp.write_text(json.dumps(manifest))
    sp=statefolder/'deployment.json';sp.write_text(json.dumps(dict(run_id='fresh32',jobs=saved)))
    def forbidden(*args):raise AssertionError('Historical discovery/API polling of prepared rows occurred')
    monkeypatch.setattr(dashboard,'submitted',forbidden);monkeypatch.setattr(dashboard,'poll_one',forbidden)
    value=dashboard.snapshot('round',root,jobs_path=jp,state_path=sp)
    assert len(value['rows'])==6 and {r['account'] for r in value['rows']}=={j['account'] for j in jobs}
    assert all(r['status']=='PREPARED_NOT_SUBMITTED' and r['version'] is None for r in value['rows'])
    assert all('Prepared locally' in r['stage_line'] and not r['gpu_fresh'] for r in value['rows'])
    assert 'Goal32' in value['active_goal_stage'] and value['local']==[]
    attached=ui.attach_context(value,root)
    attached['account_quotas']={'thisisyrs':dict(remaining_hours=20)}
    assert len(ui.account_rows(attached))==6 and len(ui.current_rows(attached))==6
    assert attached['context']['focus_run_id']=='fresh32'
    assert ui.phase(value['rows'][0])=='Prepared locally; not submitted to Kaggle'


def test_immutable_builder_goal32_flag_is_supported(tmp_path):
    e=entry(tmp_path)
    e['job'].pop('current_six_intrinsic')
    e['job'].update(current_goal32_six_intrinsic=True,current_joint_intrinsic_v30=True)
    assert dashboard.current_wang_bo(e['job']) and dashboard.goal32_job(e['job'])
    assert dashboard.goal32_view([e])['run_id']=='fresh32'
    row=dashboard.enrich(dict(status='RUNNING',version=1,lines=[]),e,datetime.now(timezone.utc))
    assert 'Goal32' in row['role'] and 'source_0' in row['role']
    row.update(account='account',job_spec=e['job'])
    value=ui.attach_context(dict(rows=[row],round_id='round'),tmp_path/'repo')
    assert value['context']['focus_run_id']=='fresh32'
    assert not dashboard.goal32_job(dict(current_joint_intrinsic_v30=True))


def test_newest_goal32_controller_and_scope_ignore_historical405(tmp_path):
    e=entry(tmp_path);folder=e['state_path'].parent;folder.mkdir()
    saved=dict(run_id='fresh32',status='running',phase='monitoring_exact_versions')
    (folder/'goal32_native_controller.json').write_text(json.dumps(saved))
    old=dict(job=dict(current_protected_kinetic_image_v30=True),state_path=tmp_path/'old405/deployment.json',stamp='old')
    view=dashboard.goal32_view([old,e])
    assert view['run_id']=='fresh32' and view['controller']['dashboard_goal32_scope']
    assert 'source_0' in view['stage'] and 'R1' in view['stage'] and 'not full-fold' in view['stage']
    assert 'Goal32' in dashboard.controller_label(view['controller'])
    saved['run_id']='different';(folder/'goal32_native_controller.json').write_text(json.dumps(saved))
    assert dashboard.goal32_view([e])['controller'] is None
    assert dashboard.current_wang_bo(e['job'])


def test_goal32_real_batch_progress_not_compile_or_complete_status(tmp_path):
    e=entry(tmp_path);now=datetime.now(timezone.utc)
    progress=[dict(phase=dashboard.GOAL32_DATA_PHASE,batches_done=4+2*i,batches_total=40,
        measured_at=(now-timedelta(seconds=90-30*i)).isoformat()) for i in range(4)]
    row=dashboard.enrich(dict(account='account',version=1,status='RUNNING',
        lines=['WANG_PROGRESS '+json.dumps(p) for p in progress]),e,now)
    assert 'all540' in row['role'] and 'source_0' in row['role'] and 'not finalR10' in row['role']
    assert row['batch_eta']['observed_batches']==6 and not row['gpu_fresh']
    compile_row=dashboard.enrich(dict(status='RUNNING',version=1,lines=[]),e,now)
    assert 'batch_eta' not in compile_row and not compile_row['gpu_fresh']
    ended=dashboard.enrich(dict(status='COMPLETE',version=1,lines=[]),e,now)
    assert 'verify all540/720' in ended['stage_line'] and 'not accepted fit' in ended['stage_line']


def test_goal32_utilization_needs_fresh_exact_native_sample(tmp_path):
    e=entry(tmp_path);now=datetime.now(timezone.utc)
    sample=dict(ref=e['job']['kernel_slug'],version_number=1,measured_at=now.isoformat(),
        gpus=[dict(index=0,name='Tesla T4',utilization_percent=80,memory_used_bytes=1024)])
    def row(data,at,status='RUNNING'):
        return dashboard.enrich(dict(version=1,status=status,lines=['VISION_GPU '+json.dumps(data)]),e,at)
    assert row(sample,now)['gpu_fresh']
    assert not row(sample,now+timedelta(seconds=91))['gpu_fresh']
    assert not row(dict(sample,version_number=2),now)['gpu_fresh']
    assert not row(dict(sample,ref='other/account'),now)['gpu_fresh']
    assert not row(sample,now,'COMPLETE')['gpu_fresh']


def test_goal32_context_avoids_historical_continuation_and_old_focus(tmp_path,monkeypatch):
    e=entry(tmp_path)
    row=dict(account='account',job='K3',version=1,status='COMPLETE',job_spec=e['job'],state_directory=str(e['state_path'].parent))
    old=dict(account='old',status='COMPLETE',job_spec=dict(run_id='old405',current_Wang_BO_initial_v29=True))
    def forbidden(*args):raise AssertionError('Historical continuation/source discovery was read')
    monkeypatch.setattr(ui,'read_json',forbidden)
    # No folder inside managed workspace exists, so no inventory is loaded.
    value=ui.attach_context(dict(round_id='round',rows=[old,row],local=[]),tmp_path/'repo')
    assert value['context']['focus_run_id']=='fresh32'
    assert value['context']['fit_report']=={} and not value['context']['research_stage']['human_goal_complete']
    assert ui.current_rows(value)==[row]


@pytest.mark.parametrize('phase',('monitoring_exact_versions','native_bank_collection','ownTRAIN_native_objective'))
def test_goal32_controller_labels_do_not_claim_accepted_fit(phase):
    text=dashboard.controller_label(dict(phase=phase,dashboard_goal32_scope=True))
    assert text.startswith('Goal32:') and 'nominal-control' not in text
