"""Synthetic orchestration only: no API, native data, human rows or fits."""
from copy import deepcopy
import json
from pathlib import Path
import threading

import pytest

from behavioral.research.goal32_gp_search import new_history,append_record,evaluation_key
from behavioral.research.joint_intrinsic_domain import key
from tools import monitor_goal32_native as controller


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


def prepared(tmp_path):
    root=tmp_path/'r';root.mkdir(parents=True)
    work=root.parent/'work/kaggle_parallel_vision/g32';work.mkdir(parents=True)
    api=tmp_path/'isolated-api.exe';api.write_bytes(b'')
    numerical=root.parent/'work/vision_runtime/Scripts/python.exe'
    numerical.parent.mkdir(parents=True);numerical.write_bytes(b'')
    objective=tmp_path/'objective.json';write(objective,dict(schema='synthetic'))
    jobs=[];reservations={};specs={}
    for task in ('3class','4class'):
        identity=dict(task=task,context='source_0',head_sha256=str(task[0])*64,
            objective_sha256=controller.sha(objective),support_sha256='a'*64,
            noise_assumption='unresolved_R1_prior',assumed_R1_observation_variance=.01)
        history=new_history(identity)
        for index,unit in enumerate(([.5]*6,[.51]*6,[.49]*6)):
            name=f'{task}-point{index}'
            row=dict(id=name,unit_point=unit,parameter_key=key(task,'source_0',unit),
                evaluation_key=evaluation_key(identity,unit),identity_sha256=history['identity_sha256'],
                status='pending',objective=None,held_outcomes_used=False)
            history=append_record(history,row)
            specs[name]=dict(task=task,context='source_0',parameter_key=row['parameter_key'],unit_point=unit)
            jobs.append(dict(job=name,account=f'account{task[0]}{index}',tasks=[task],
                kernel_slug=f'account{task[0]}{index}/synthetic-run',expected_version_number=1,
                GP_pending_record_id=name,joint_intrinsic_design=specs[name]))
        history_path=work/'histories'/task/'pending.json';write(history_path,history)
        reservations[task]=controller.bind(history_path)
    design=work/'design.json';write(design,dict(run_id=work.name,jobs=specs))
    manifest=tmp_path/'jobs_manifest.json'
    write(manifest,dict(schema='parallel_vision_jobs_v1',run_id=work.name,
        native_measurement_design=controller.bind(design),jobs=jobs))
    state=work/'deployment.json'
    write(state,dict(schema='parallel_vision_deployment_v1',run_id=work.name,
        jobs_manifest=str(manifest),jobs={j['job']:dict(ref=j['kernel_slug'],version_number=1,
        status='RUNNING') for j in jobs}))
    write(work/'server_submission_validation_01.json',dict(status='verified',jobs_manifest=controller.bind(manifest)))
    fixture=tmp_path/'CPU_review.json';write(fixture,dict(status='synthetic'))
    registration=tmp_path/'execution.json'
    write(registration,dict(schema='registered_goal32_six_actual_native_execution_v1',
        status='ready_for_single_exact_submission',run_id=work.name,jobs_manifest=controller.bind(manifest),
        state_path=str(state.resolve()),
        native_design=controller.bind(design),objective_registration=controller.bind(objective),
        source_sha256={},reserved_histories=reservations,API_interpreter=str(api),
        numerical_interpreter=str(numerical),input_weight_backup_root=str(work/'weights'),
        child_idle_watchdogs_seconds=dict(status=300.,backup=3600.,collection=1800.,scoring=1260.,quota=300.),
        quota=controller.bind(fixture),
        prior_GPU_costs={},prior_local_costs={},joint_CPU_fixture_review=controller.bind(fixture)))
    return root,work,manifest,state,registration,numerical,jobs


def test_lifecycle(tmp_path,monkeypatch):
    root,work,manifest,state,registration,numerical,jobs=prepared(tmp_path)
    monkeypatch.setattr(controller,'ROOT',root)
    monkeypatch.setattr(controller.sys,'executable',str(numerical))
    monkeypatch.setattr(controller.time,'sleep',lambda _:None)
    commands=[];lock=threading.Lock()
    metrics=dict(choice_jsd=.1,accuracy_mae=.1,max_response_bias=.02,tie_fraction=0.,timeout_fraction=.01)

    class Child:
        def __init__(self,command,**kwargs):
            self.command=list(map(str,command));self.returncode=None;self.polls=0
            with lock:
                self.pid=900000+len(commands);commands.append(self.command)
            args=self.command;script=Path(args[2]).name
            def argument(name):return Path(args[args.index(name)+1])
            if script=='kaggle_parallel_vision.py':
                value=controller.read(state)
                for saved in value['jobs'].values():saved['status']='COMPLETE'
                write(state,value)
            elif script=='backup_vision_outputs.py':
                for job in jobs:write(work/'artifact_inventory'/(job['job']+'.json'),dict(backup_complete=True))
            elif script=='collect_joint_intrinsic_images.py':
                write(argument('--output')/'comparison.json',dict(status='verified',native_data_paths=3780,actual_process_seconds=.02))
            elif script=='score_goal32_native_point.py':
                output=argument('--output');index=int(output.name[-1]);task=args[args.index('--task')+1]
                status=('valid','infeasible','invalid')[index]
                result=dict(status=status,task=task,parameter_key=args[args.index('--parameter-key')+1],
                    actual_process_seconds=.01,objective=1. if status=='valid' else None,
                    choice_metrics=dict(candidate=deepcopy(metrics),reference=deepcopy(metrics)),
                    choice_guards={name:status!='infeasible' for name in metrics},
                    reason='synthetic native choice failure',error='synthetic observer nonconvergence')
                write(output/'result.json',result)
            elif script=='goal32_native_api.py':write(argument('--output'),dict(status='synthetic-quota'))
            else:raise AssertionError('Unexpected controller child: '+script)
        def poll(self):
            self.polls+=1
            if self.polls==1:return None
            self.returncode=0;return 0

    monkeypatch.setattr(controller.subprocess,'Popen',Child)
    result=controller.monitor(manifest,state,registration)
    assert result['status']=='initial_native_results_scored'
    assert len(result['exact_statuses'])==6 and all(result['full_artifact_backups'].values())
    assert result['actual_native_image_paths']==3780
    assert not result['new_scientific_submissions'] and not result['goal_complete']
    assert all(child['status']=='terminal' and child['exit_code']==0 and child['observed_alive']
               for child in result['children'].values())
    score_commands=[c for c in commands if Path(c[2]).name=='score_goal32_native_point.py']
    assert len(score_commands)==6
    assert all('submit' not in c for c in commands)
    for task in ('3class','4class'):
        summary=controller.read(work/'ownTRAIN_objectives'/task/'summary.json')
        history=controller.read(summary['terminal_history']['path'])
        assert [r['status'] for r in history['records']]==['valid','infeasible','invalid_objective']
        assert len(history['transitions'])==3
        assert history['records'][2].get('feasibility_label') is None
        assert history['records'][2]['objective'] is None
        for command in score_commands:
            if command[command.index('--task')+1]!=task:continue
            output=Path(command[command.index('--output')+1])
            assert ('--reference-cache' in command)==(not output.name.endswith('0'))
    # Neither a live nor a terminal record may silently start another monitor.
    count=len(commands)
    with pytest.raises(FileExistsError,match='Reconcile'):
        controller.monitor(manifest,state,registration)
    assert len(commands)==count


@pytest.mark.parametrize('drift',('state_run','state_ref','server_proof','watchdog'))
def test_startup_rejects_drift_before_spawning(tmp_path,monkeypatch,drift):
    root,work,manifest,state,registration,numerical,jobs=prepared(tmp_path)
    monkeypatch.setattr(controller,'ROOT',root)
    monkeypatch.setattr(controller.sys,'executable',str(numerical))
    def forbidden(*args,**kwargs):raise AssertionError('Rejected startup spawned a child')
    monkeypatch.setattr(controller.subprocess,'Popen',forbidden)
    if drift in ('state_run','state_ref'):
        value=controller.read(state)
        if drift=='state_run':value['run_id']='foreign-run'
        else:value['jobs'][jobs[0]['job']]['ref']='foreign/exact-run'
        write(state,value)
    elif drift=='server_proof':
        proof=work/'server_submission_validation_01.json';value=controller.read(proof)
        value['jobs_manifest']['sha256']='f'*64;write(proof,value)
    else:
        value=controller.read(registration);value['child_idle_watchdogs_seconds']['status']=0.
        write(registration,value)
    with pytest.raises(ValueError):controller.monitor(manifest,state,registration)
    assert not (work/'goal32_native_controller.json').exists()


def test_idle_watchdog_terminates_only_its_owned_child(tmp_path,monkeypatch):
    root,work,manifest,state,registration,numerical,jobs=prepared(tmp_path)
    value=controller.read(registration)
    value['child_idle_watchdogs_seconds']['status']=.1;write(registration,value)
    monkeypatch.setattr(controller,'ROOT',root)
    monkeypatch.setattr(controller.sys,'executable',str(numerical))
    clock=[0.]
    def tick():clock[0]+=1.;return clock[0]
    monkeypatch.setattr(controller.time,'monotonic',tick)
    monkeypatch.setattr(controller.time,'sleep',lambda _:None)
    children=[];kills=[]
    class StalledChild:
        def __init__(self,command,**kwargs):
            self.pid=987654;self.returncode=None;self.command=command;children.append(self)
        def poll(self):return self.returncode
        def terminate(self):kills.append(self.pid);self.returncode=-9
        def wait(self,timeout):self.returncode=-9;return -9
    def terminate_tree(command,**kwargs):
        assert command==['taskkill','/PID',str(children[0].pid),'/T','/F']
        kills.append(children[0].pid)
    monkeypatch.setattr(controller.subprocess,'Popen',StalledChild)
    monkeypatch.setattr(controller.subprocess,'run',terminate_tree)
    with pytest.raises(TimeoutError,match='Owned local child'):
        controller.monitor(manifest,state,registration)
    assert len(children)==1 and kills==[children[0].pid]
    saved=controller.read(work/'goal32_native_controller.json')
    assert saved['status']=='needs_cause_review'
    child=saved['children']['exact-status']
    assert child['pid']==children[0].pid and child['status']=='terminal_idle_watchdog'
    assert child['all_partial_outputs_preserved']
    assert not (work/'ownTRAIN_objectives').exists()
