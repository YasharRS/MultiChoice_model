from datetime import datetime,timezone
import json
from pathlib import Path
from rich.console import Console
from tools import watch_research as watcher,research_dashboard as ui


def entry(tmp_path):
    root=tmp_path/'repo';root.mkdir()
    folder=tmp_path/'work/kaggle_parallel_vision/goal33-Ax-native-new';folder.mkdir(parents=True)
    optimizer=tmp_path/'work/optimizer';optimizer.mkdir()
    request=optimizer/'requests.json';request.write_text(json.dumps(dict(tasks={'3class':dict(candidates=[dict(trial_index=3,method='Ax_BoTorch_qLogNEI_constraints_pending')])})))
    spec=dict(job='K3',account='yasharrs',kernel_slug='yasharrs/new-Ax-run',tasks=['3class'],n_choices=3,
        stage='research_goal33_Ax_six_intrinsic_actual_native',run_id=folder.name,
        current_goal32_six_intrinsic=True,current_joint_intrinsic_v30=True,
        Ax_trial_index=3,Ax_analysis_registration=dict(path='registration',sha256='a'*64),Ax_requests=dict(path=str(request)),
        joint_intrinsic_design=dict(parameter_key='abcdef012345',method='Ax_actual_native'),
        native_plan=dict(batches=[dict(items=[{}]*20) for _ in range(32)]))
    e=dict(job=spec,state_path=folder/'deployment.json',round_id='round',stamp='new',saved=dict(ref=spec['kernel_slug'],version_number=1))
    return root,folder,optimizer,e


def test_Ax_trial_has_current_goal_method_and_explicit_platform_clock(tmp_path):
    root,folder,optimizer,e=entry(tmp_path)
    p=dict(phase='parallel_gpu_validation_and_compile',remaining_work_seconds=42800,batches_done=0,batches_total=32)
    row=watcher.enrich(dict(account='yasharrs',status='RUNNING',version=1,lines=['WANG_PROGRESS '+json.dumps(p)]),e,datetime.now(timezone.utc))
    assert 'Goal33 Ax trial 3' in row['role'] and 'BoTorch qLogNEI' in row['role'] and 'Goal32' not in row['role']
    assert 'canonical image batches not started' in row['stage_line']
    assert 'platform session limit remaining' in row['stage_line'] and '42800s left' not in row['stage_line']
    assert not row['gpu_fresh'] and 'batch_eta' not in row


def test_current_Ax_host_and_measured_J_do_not_claim_accepted_fit(tmp_path):
    root,folder,optimizer,e=entry(tmp_path)
    (folder/'goal33_ax_native_controller.json').write_text(json.dumps(dict(schema='finite_goal33_Ax_native_controller_v1',phase='monitoring_exact_versions',status='running')))
    for i,status in [(1,'needs_cause_or_scientific_review'),(2,'running')]:
        (optimizer/f'host_controller_{i:02d}.json').write_text(json.dumps(dict(schema='finite_goal33_Ax_host_controller_v1',
            status=status,phase='waiting_actual_native_measurements',updated_at=f'2026-11-05T10:0{i}:00Z',
            native_registration=dict(path=str(folder/'execution_registration.json')))))
    for task in ('3class','4class'):
        (optimizer/(task+'.json')).write_text(json.dumps(dict(identity=dict(task=task,context='source_0',objective_sha256='a'*64),
            records=[dict(status='valid',objective=.75),dict(status='measured_infeasible',objective=.7),dict(status='pending',trial_index=3)])))
    ax=watcher.goal33_view([e],root)
    assert ax['host']['status']=='running' and 'host_controller_02' in ax['host']['record_path']
    assert ax['statistics']['3class']['best_feasible_J']==.75
    assert ax['statistics']['3class']['pending_trials']==[3]
    assert 'Goal33' in ax['stage'] and 'NOT ACCEPTED' in ax['stage']
    assert watcher.controller_label(ax['controller']).startswith('Goal33 Ax:')
    row=watcher.enrich(dict(account='yasharrs',status='RUNNING',version=1,lines=[]),e,datetime.now(timezone.utc))
    value=ui.attach_context(dict(rows=[row],round_id='round',goal33=ax,active_goal_stage=ax['stage']),root)
    assert value['context']['fit_report_kind']=='Goal33_Ax'
    console=Console(record=True,width=180,height=48)
    console.print(ui.build_dashboard(value,width=180,height=48,overview=True))
    text=console.export_text()
    assert 'Goal33' in text and 'Ax trial 3' in text and 'best feasible J=0.7500' in text
    assert 'Goal32' not in text and 'NOT accepted human fit' in text


def test_foreign_Ax_observer_identity_is_not_shown_as_current_score(tmp_path):
    root,folder,optimizer,e=entry(tmp_path)
    (optimizer/'3class.json').write_text(json.dumps(dict(identity=dict(task='3class',context='source_0',objective_sha256='b'*64),records=[dict(status='valid',objective=.1)])))
    assert watcher.goal33_view([e],root)['statistics']=={}


def test_shared_transfer_uses_its_own_state_and_fixed_intrinsic_scope(tmp_path):
    root,folder,optimizer,e=entry(tmp_path)
    job=e['job'];job.pop('Ax_analysis_registration')
    job['class_shared_coupling_v33']=True
    job['class_shared_coupling_design']=dict(parameters=dict(mix=.4,gain=.9,temporal_tilt=-.1))
    registration=dict(path='new-objective',sha256='b'*64)
    state=optimizer/'new-state.json'
    state.write_text(json.dumps(dict(schema='goal33_class_shared_persisted_Ax_v33',task='3class',
        context='source_0',registration=registration,identity_sha256='new-family',records=[
            dict(status='valid',objective=.72,kind='equivalent_cached_native_identity_not_a_new_simulation'),
            dict(status='pending',trial_index=3)])))
    transaction=optimizer/'transaction.json'
    transaction.write_text(json.dumps(dict(states=[dict(path=str(state),state=dict(identity_sha256='new-family'))])))
    Path(job['Ax_requests']['path']).write_text(json.dumps(dict(schema='goal33_class_shared_Ax_native_requests_v33',
        registration=registration,transaction=dict(path=str(transaction)),tasks={})))
    (folder/'class_shared_coupling_native_controller.json').write_text(json.dumps(dict(
        schema='finite_goal33_class_shared_native_controller_v33',phase='monitoring_exact_versions')))
    # Older six-dimensional observations cannot become this family's results.
    (optimizer/'3class.json').write_text(json.dumps(dict(records=[dict(status='valid',objective=.01)])))
    value=watcher.goal33_view([e],root)
    assert value['statistics']['3class']['observations']==1
    assert value['statistics']['3class']['best_feasible_J']==.72
    assert value['statistics']['3class']['pending_trials']==[3]
    assert 'fixed best Wang' in value['stage'] and 'NOT ACCEPTED' in value['stage']
    row=watcher.enrich(dict(account='yasharrs',status='RUNNING',version=1,lines=[]),e,datetime.now(timezone.utc))
    assert 'class-shared transfer' in row['role'] and 'relative gain=0.900' in row['role']
    assert 'fixed best Wang' in row['role'] and not row['gpu_fresh']
    broken=json.loads(state.read_text());broken['registration']=dict(path='foreign',sha256='c'*64)
    state.write_text(json.dumps(broken))
    assert watcher.goal33_view([e],root)['statistics']=={}
