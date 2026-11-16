"""Read-only account view for one iterative fitting round."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import hashlib,json,math,re,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.watch_kaggle_vision import poll_one,SnapshotMemory,safe_message

ACCOUNTS=('yasharrs','yasharrshahir','yshahir','thisisyrs')
ACTIVE={'RUNNING','QUEUED'}
GOAL32_DATA_PHASE='six_intrinsic_full_noisy_native_objective_R1'

def repeat_compare_job(job):
    return job.get('incumbent_repeat_compare_v34') is True


def repeat_compare_view(entries):
    """Current fixed-case sampling confirmation; historical Ax state is unrelated."""
    current=[e for e in entries if repeat_compare_job(e['job'])]
    if not current:return None
    newest=max(current,key=lambda e:e.get('stamp',''))
    run=newest['job'].get('run_id',newest['state_path'].parent.name)
    same=[e for e in current if e['job'].get('run_id')==run]
    saved=_small_json(newest['state_path'].parent/'incumbent_repeat_compare_native_controller.json')
    path=saved.get('jobs_manifest',{}).get('path')
    owned=bool(path and Path(path).parent.name==run)
    controller=(dict(saved,dashboard_goal34_repeat_compare_scope=True) if owned and
        saved.get('schema')=='finite_goal34_incumbent_repeat_compare_native_controller_v34' else None)
    paths=sum(e['job']['native_plan']['coverage']['native_data_paths'] for e in same)
    coverage=newest['job']['native_plan']['coverage']
    cached=coverage.get('reused_R0_paths_per_condition',720)*coverage.get('native_conditions_per_image',2)
    return dict(run_id=run,controller=controller,jobs=len(same),new_native_paths=paths,
        cached_R0_paths=cached,planned_R3_paths=cached+paths,
        stage=f'Goal34: paired K4 a1 vs a1.5, fixed models | {len(same)} notebooks / {paths} NEW paths + {cached} cached R0 = {cached+paths} planned R3 paths | source_0 TRAIN choices only; human fit NOT ACCEPTED')

def precision_job(job):
    return job.get('incumbent_precision_v34') is True


def precision_view(entries):
    current=[e for e in entries if precision_job(e['job'])]
    if not current:return None
    newest=max(current,key=lambda e:e.get('stamp',''))
    run=newest['job'].get('run_id',newest['state_path'].parent.name)
    same=[e for e in current if e['job'].get('run_id')==run]
    folder=newest['state_path'].parent
    saved=_small_json(folder/'incumbent_precision_native_controller.json')
    controller=(dict(saved,dashboard_goal34_precision_scope=True) if
        saved.get('schema')=='finite_goal34_incumbent_precision_native_controller_v34' else None)
    paths=sum(e['job']['native_plan']['coverage']['native_data_paths'] for e in same)
    return dict(run_id=run,controller=controller,jobs=len(same),native_paths=paths,
        stage=f'Goal34: fixed-incumbent mean-matched sensory-event variance | {len(same)} GPU jobs / {paths} native R1 paths | source_0 ownTRAIN; human fit NOT ACCEPTED')


def goal33_job(job):
    return (type(job.get('Ax_trial_index')) is int
            and (isinstance(job.get('Ax_analysis_registration'),dict)
                 or (job.get('class_shared_coupling_v33') is True
                     and isinstance(job.get('Ax_requests'),dict))))


def _small_json(path):
    try:return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError,ValueError,TypeError):return {}


def shared_coupling_view(job,folder,run,root=ROOT):
    """Keep the new three-dimensional family separate from old intrinsic BO."""
    controller=None
    saved=_small_json(folder/'class_shared_coupling_native_controller.json')
    if saved.get('schema')=='finite_goal33_class_shared_native_controller_v33':
        controller=dict(saved,dashboard_goal33_scope=True)
    request=_small_json(job.get('Ax_requests',{}).get('path',''))
    transaction=_small_json(request.get('transaction',{}).get('path',''))
    statistics={}
    if request.get('schema')=='goal33_class_shared_Ax_native_requests_v33':
        for spec in transaction.get('states',[]):
            original=spec.get('state',{});state=_small_json(spec.get('path',''))
            task=state.get('task')
            if (task not in ('3class','4class') or state.get('schema')!='goal33_class_shared_persisted_Ax_v33'
                    or state.get('context')!='source_0' or state.get('registration')!=request.get('registration')
                    or not state.get('identity_sha256') or state.get('identity_sha256')!=original.get('identity_sha256')):
                continue
            observed=[r for r in state.get('records',[]) if r.get('status') in ('valid','measured_infeasible')
                and isinstance(r.get('objective'),(int,float)) and math.isfinite(r['objective'])]
            feasible=[r['objective'] for r in observed if r['status']=='valid']
            statistics[task]=dict(observations=len(observed),infeasible=sum(r['status']=='measured_infeasible' for r in observed),
                best_feasible_J=min(feasible) if feasible else None,
                pending_trials=[r['trial_index'] for r in state.get('records',[]) if r.get('status')=='pending'])
    stage='Goal33: bounded class-shared transfer, fixed best Wang parameters | Ax/BoTorch | source_0 TRAIN R1; human fit NOT ACCEPTED'
    continued=_small_json(Path(root)/'research/GOAL_EXECUTION_20261105_v34.json')
    if (continued.get('schema')=='goal34_prioritized_execution' and continued.get('status')=='active_unachieved'
            and continued.get('current_run_id')==run):
        stage='Goal34: improve class-shared connector + Wang; separate human-error thresholds | current Goal33 native wave / source_0 TRAIN R1; human fit NOT ACCEPTED'
    return dict(run_id=run,controller=controller,host={},statistics=statistics,stage=stage)


def goal33_view(entries,root=ROOT):
    """Read current Ax/native progress only; no fitting or process claims."""
    current=[e for e in entries if goal33_job(e['job'])]
    if not current:return None
    newest=max(current,key=lambda e:e.get('stamp',''));job=newest['job']
    run=job.get('run_id',newest['state_path'].parent.name);folder=newest['state_path'].parent
    if job.get('class_shared_coupling_v33') is True:
        return shared_coupling_view(job,folder,run,root)
    saved=_small_json(folder/'goal33_ax_native_controller.json');controller=None
    if saved.get('schema')=='finite_goal33_Ax_native_controller_v1':
        controller=dict(saved,dashboard_goal33_scope=True)
    request=job.get('Ax_requests',{});optimizer=Path(request['path']).parent if request.get('path') else None
    hosts=[]
    if optimizer:
        for path in optimizer.glob('host_controller*.json'):
            host=_small_json(path)
            registration=host.get('native_registration',{}).get('path')
            if host.get('schema')=='finite_goal33_Ax_host_controller_v1' and registration and Path(registration).parent.name==run:
                hosts.append(dict(host,record_path=str(path)))
    host=max(hosts,key=lambda h:h.get('updated_at',''),default={})
    statistics={}
    if optimizer:
        for task in ('3class','4class'):
            state=_small_json(optimizer/(task+'.json'));identity=state.get('identity',{})
            if (identity.get('task')!=task or identity.get('context')!='source_0'
                    or identity.get('objective_sha256')!=job['Ax_analysis_registration'].get('sha256')):continue
            observed=[r for r in state.get('records',[]) if r.get('status') in ('valid','measured_infeasible')
                and isinstance(r.get('objective'),(int,float)) and math.isfinite(r['objective'])]
            feasible=[r['objective'] for r in observed if r['status']=='valid']
            statistics[task]=dict(observations=len(observed),infeasible=sum(r['status']=='measured_infeasible' for r in observed),
                best_feasible_J=min(feasible) if feasible else None,
                pending_trials=[r['trial_index'] for r in state.get('records',[]) if r.get('status')=='pending'])
    return dict(run_id=run,controller=controller,host=host,statistics=statistics,
        stage='Goal33: Ax/BoTorch actual Wang fitting | source_0 TRAIN | six GPU trials | R1; human fit NOT ACCEPTED')

def goal32_job(job):
    """Read immutable builder identities without rewriting submitted manifests."""
    return job.get('current_goal32_six_intrinsic') is True or job.get('current_six_intrinsic') is True


def current_wang_bo(job):
    if repeat_compare_job(job):return True
    if precision_job(job):return True
    if goal33_job(job):return True
    if goal32_job(job):return True
    if job.get('current_protected_kinetic_image_v30') is True:return True
    if job.get('current_protected_kinetic_v30') is True:return True
    if job.get('current_log_gain_confirmation_v30') is True:return True
    if job.get('current_population_gain_v30') is True:return True
    if job.get('current_synaptic_image_v30') is True or job.get('current_recurrence_image_v30') is True:return True
    if job.get('current_synaptic_precision_v30') is True:return True
    if job.get('current_recurrence_ablation_v29') or job.get('current_class_mix_image_v29') or job.get('current_class_mix_step_v29'):return True
    return bool(job.get('current_Wang_BO_initial_v29') or job.get('current_Wang_BO_adaptive_v29') or job.get('current_rank1_native_residual_v29') or job.get('current_rank1_native_step_v29') or job.get('current_background_variance_v29') or job.get('current_native_critic_Wang_GP_v29') or job.get('current_incumbent_Wang_transfer_v29') or job.get('current_native_aware_coupling_v29') or job.get('current_Wang_time_scale_v29') or job.get('current_NMDA_charge_v29') or job.get('current_NMDA_area_image_v29') or job.get('current_NMDA_train_confirmation_v29'))

def time_scale_closed_review(root,entries):
    """A closure may describe only the newest exact submitted time-scale bank."""
    current=[e for e in entries if e['job'].get('current_Wang_time_scale_v29')]
    if not current:return None
    latest=max(current,key=lambda e:e.get('stamp',''))
    try:
        review=json.loads((Path(root)/'research/WANG_TIME_SCALE_RESULT_20261103_v29.json').read_text(encoding='utf-8'))
        bank=Path(review['native_bank']['path'])
        expected=Path(latest['state_path']).parent/'verified_01/comparison.json'
        if (bank.resolve()!=expected.resolve()
                or review.get('status')!='verified_scientific_negative_protected_best_unchanged'
                or not review.get('all_current_native_jobs_terminal')
                or hashlib.sha256(bank.read_bytes()).hexdigest()!=review['native_bank']['sha256']):return None
        return review
    except (OSError,ValueError,KeyError,TypeError):return None

def goal32_view(entries):
    """Newest immutable six-intrinsic batch; no previous pilot substitution."""
    current=[e for e in entries if goal32_job(e['job'])]
    if not current:return None
    newest=max(current,key=lambda e:e.get('stamp',''))
    run=newest['job'].get('run_id',newest['state_path'].parent.name)
    controller=None
    path=newest['state_path'].parent/'goal32_native_controller.json'
    try:
        saved=json.loads(path.read_text(encoding='utf-8-sig'))
        if saved.get('run_id',run)==run:
            controller=dict(saved,dashboard_goal32_scope=True)
    except (OSError,ValueError,TypeError):pass
    return dict(run_id=run,controller=controller,
        stage='Goal32: six intrinsic Wang parameters; frozen protected SNN/connector/input; '
              'full540/720 noisy-image R1 measurements, original source_0 ownTRAIN objective; '
              'not full-fold validation, accepted human fit or finalR10')


def research_round_id(manifest):
    if manifest.get('round_id'):
        return manifest['round_id']
    if manifest.get('jobs') and all(j.get('current_class_mix_image_v29') is True or j.get('current_class_mix_step_v29') is True for j in manifest['jobs']):
        value=manifest.get('run_id','').split('-',1)[0]
        if re.fullmatch(r'[0-9]{8}t[0-9]{6}z',value):return value
    # A read-only compatibility view; the submitted manifest bytes stay fixed.
    if (manifest.get('stage')=='research_NMDA_area_fixed_images'
            and manifest.get('jobs')
            and all(j.get('current_NMDA_area_image_v29') is True for j in manifest['jobs'])):
        value=manifest.get('run_id','').split('-',1)[0]
        if re.fullmatch(r'[0-9]{8}t[0-9]{6}z',value):return value
    return None


def submitted(root=ROOT,round_id=None):
    entries=[]
    for path in (Path(root)/'dist/kaggle_parallel_vision').glob('*/jobs_manifest.json'):
        try:
            manifest=json.loads(path.read_text());rid=research_round_id(manifest)
            stage=manifest.get('stage','')
            if not stage and manifest.get('jobs') and all(j.get('current_class_mix_image_v29') is True for j in manifest['jobs']):stage='research_human_TRAIN_class_mix_native'
            if not (stage.startswith('research_') or stage=='gpu_account_qualification') or not rid or round_id and rid!=round_id:continue
            state_path=Path(root).parent/'work/kaggle_parallel_vision'/manifest['run_id']/'deployment.json'
            state=json.loads(state_path.read_text())
            if state['run_id']!=manifest['run_id']:continue
            for job in manifest['jobs']:
                saved=state.get('jobs',{}).get(job['job'],{})
                if type(saved.get('version_number')) is int and saved['version_number']==1 and saved.get('ref')==job['kernel_slug']:
                    entries.append(dict(round_id=rid,job=job,saved=saved,state_path=state_path,stamp=saved.get('submitted_at','')))
        except (OSError,ValueError,KeyError,TypeError):continue
    return entries


def explicit_entries(jobs_path,state_path,round_id):
    """Honor an explicit prepared/current run; never substitute its old round."""
    jobs_path,state_path=Path(jobs_path).resolve(),Path(state_path).resolve()
    manifest=json.loads(jobs_path.read_text(encoding='utf-8-sig'))
    state=json.loads(state_path.read_text(encoding='utf-8-sig'))
    if (manifest.get('schema')!='parallel_vision_jobs_v1'
            or manifest.get('run_id')!=state.get('run_id') or research_round_id(manifest)!=round_id):
        raise ValueError('Explicit research jobs/state/round identity differs')
    fallback=datetime.fromtimestamp(jobs_path.stat().st_mtime,timezone.utc).isoformat()
    entries=[]
    for job in manifest['jobs']:
        saved=state.get('jobs',{}).get(job['job'],{})
        if not saved and repeat_compare_job(job):
            saved=dict(ref=job['kernel_slug'],version_number=None,status='NOT_SUBMITTED')
        version=saved.get('version_number')
        if (saved.get('ref')!=job['kernel_slug']
                or not(version is None or type(version) is int and version==1)):
            raise ValueError('Explicit notebook ref/version differs')
        entries.append(dict(round_id=round_id,job=job,saved=saved,state_path=state_path,
            stamp=saved.get('submitted_at') or state.get('updated_at') or state.get('created_at') or fallback))
    return entries


def poll_entry(entry):
    if entry['saved'].get('version_number') is None:
        job=entry['job']
        return dict(job=job['job'],account=job['account'],version=None,
            status=entry['saved'].get('status','NOT_SUBMITTED'),lines=[],all_lines=[],
            url='https://www.kaggle.com/code/'+job['kernel_slug'],
            note='Prepared locally; no submitted version or live GPU measurement exists')
    return poll_one(entry['job'],entry['saved'],100)

def goal36_joint_status(entries,registration,spec):
    """Read only receipts tied to this exact joint registration and source set."""
    work=entries[0]['state_path'].parent
    binding=dict(path=str(registration),sha256=hashlib.sha256(registration.read_bytes()).hexdigest())
    result={}
    waiter=_small_json(work/'joint_dispatch_wait_01.json')
    if (waiter.get('schema')=='finite_goal36_joint_dispatch_wait_v1' and waiter.get('registration')==binding
            and isinstance(waiter.get('status'),str) and type(waiter.get('dispatch_attempted')) is bool):
        result['waiter']={key:waiter.get(key) for key in ('status','updated_at','poll_seconds','dispatch_attempted')}

    folder=work/'prestaged_goal36_sources_01'
    prep=_small_json(folder/'registration.json')
    controller=_small_json(folder/'source_upload_controller.json')
    manifest=spec['jobs_manifest']
    if (prep.get('schema')!='goal36_six_private_source_prestage_v1' or prep.get('joint_execution')!=binding
            or prep.get('jobs')!=manifest or prep.get('raw_human_uploads') is not False
            or prep.get('notebook_submissions')!=0 or controller.get('schema')!='column_joint_source_upload_v1'
            or controller.get('run_id')!=work.name or controller.get('jobs_manifest')!=manifest['path']
            or controller.get('jobs_manifest_sha256')!=manifest['sha256'] or controller.get('notebook_submissions')!=0):
        return result
    ready=0
    for entry in entries:
        job=entry['job']
        expected=job['bundle_input']
        journal=folder/'private_sources'/(job['job']+'.json')
        reported=controller.get('jobs',{}).get(job['job'],{})
        if (reported.get('journal')!=str(journal) or reported.get('status')!='ready_private_v1'
                or reported.get('account')!=job['account'] or reported.get('ref')!=expected['ref']):
            continue
        source=_small_json(journal)
        if (source.get('status')=='ready_private_v1' and source.get('ref')==expected['ref']
                and source.get('bundle_sha256')==expected['sha256'] and source.get('is_private') is True
                and type(source.get('version')) is int and source['version']==1
                and source.get('notebook_submitted') is False):
            ready+=1
    result['private_sources']=dict(ready=ready,total=len(entries))
    return result


def goal36_entries(round_id,root):
    """Discover only the registered Goal 36 lanes, including unsubmitted jobs."""
    root=Path(root).resolve()
    research=root/'research'
    revisions=sorted(research.glob('GOAL36_EXECUTION_20261110_[0-9][0-9].json'))
    if not revisions:return []
    registration=revisions[-1]
    current=_small_json(registration)
    runtime_status=current.get('runtime_status',current.get('app_goal_status'))
    if current.get('schema')!='goal36_execution_20261110_v1' or runtime_status!='active':
        return []
    dist=root/'dist/kaggle_parallel_vision'
    work=root.parent/'work/kaggle_parallel_vision'

    def bound(spec,parent):
        path=Path(spec['path']).resolve()
        if not path.is_relative_to(parent) or hashlib.sha256(path.read_bytes()).hexdigest()!=spec['sha256']:
            raise ValueError('Goal36 registration binding differs')
        return path

    lanes=[]
    for lane,stage in (('smoke','column_joint_cuda_reference_smoke'),
                       ('matched','precontrast_column_joint_native_optimization'),
                       ('joint','precontrast_column_joint_native_optimization')):
        try:
            if lane=='smoke':
                spec=current[lane]
                manifest=bound(spec['jobs'],dist)
                state=Path(spec['deployment'])
            elif lane=='matched':
                spec=current[lane]
                manifest=bound(spec['manifest'],dist)
                state=Path(_small_json(bound(spec['preparation'],work))['state'])
            else:
                joint_revisions=sorted(research.glob('GOAL36_JOINT_SCREEN_EXECUTION_20261110*.json'),reverse=True)
                for joint_registration in joint_revisions:
                    spec=_small_json(joint_registration)
                    if (spec.get('schema')=='goal36_offline_joint_execution_v1'
                            and spec.get('original_execution',{}).get('path')==str(registration)
                            and bound(spec['original_execution'],research)==registration):
                        break
                else:
                    continue
                manifest=bound(spec['jobs_manifest'],dist)
                state=Path(spec['state'])
            if state.resolve()!=work/manifest.parent.name/'deployment.json':
                continue
            if _small_json(manifest).get('stage')!=stage:
                continue
            entries=explicit_entries(manifest,state,round_id)
            if lane=='smoke' and (len(entries)!=1 or entries[0]['saved'].get('version_number')!=spec['version']
                                  or spec['version']!=1 or entries[0]['job']['kernel_slug']!=spec['ref']):
                continue
            if any(entry['saved'].get('version_number') is None and entry['saved'].get('status') in ACTIVE
                   for entry in entries):
                continue
            if lane=='smoke':
                entries[0]['goal36_smoke_registration']=spec
            if lane=='joint' and entries:
                entries[0]['goal36_details']=goal36_joint_status(entries,joint_registration,spec)
            lanes.extend(dict(entry,goal36_lane=lane) for entry in entries)
        except (OSError,ValueError,KeyError,TypeError):
            continue
    return lanes


def goal36_view(rows):
    names={'smoke':'CUDA smoke','matched':'Matched','joint':'Joint'}
    labels=[]
    for lane,name in names.items():
        selected=[row for row in rows if row.get('goal36_lane')==lane]
        if lane=='smoke' and selected:
            labels.append(f"{name} v{selected[0]['version']} {selected[0]['status']}")
        elif selected:
            statuses={}
            for row in selected:
                status='prepared' if row['status']=='PREPARED_NOT_SUBMITTED' else row['status']
                statuses[status]=statuses.get(status,0)+1
            labels.append(name+' '+', '.join(f'{n} {status}' for status,n in statuses.items()))
    return ' | '.join(labels)


def goal36_queue_age(row,saved):
    """Elapsed queue time at the last confirmed exact-version status check."""
    if row.get('status')!='QUEUED' or row.get('version')!=1:
        return None
    checked=row.get('checked_at') or saved.get('checked_at')
    try:
        start=datetime.fromisoformat(saved['submitted_at'])
        end=datetime.fromisoformat(checked)
        seconds=(end-start).total_seconds()
    except (KeyError,TypeError,ValueError):
        return None
    return dict(seconds=seconds,checked_at=checked) if seconds>=0 and start.tzinfo and end.tzinfo else None


def goal36_smoke_worker_phase(lines):
    markers={
        'WANG_SMOKE compile original full Wang science graph':'compile',
        'WANG_SMOKE replay baseline':'baseline',
        'WANG_SMOKE replay parent':'parent',
    }
    order=('fixture','compile','baseline','parent','worker_complete')
    observed=set()
    for line in lines:
        if line in markers:
            observed.add(markers[line])
        elif re.fullmatch(r'WANG_SMOKE protected CPU/CUDA fixture on PCI [0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]',line):
            observed.add('fixture')
        elif line.startswith('WANG_FINISHED '):
            try:
                payload=json.loads(line.split(' ',1)[1])
                if (payload.get('status')=='complete' and payload.get('new_human_fits')==0
                        and payload.get('human_fit_accepted') is False):
                    observed.add('worker_complete')
            except (ValueError,AttributeError):
                pass
    return next((phase for phase in reversed(order) if phase in observed),None)


def goal36_smoke_review_verified(row,entry):
    if row.get('status')!='COMPLETE' or type(row.get('version')) is not int or row['version']!=1:
        return False
    spec=entry['goal36_smoke_registration']
    server=spec.get('server_submission')
    if not isinstance(server,dict):return False
    folder=entry['state_path'].parent.resolve()
    review=_small_json(folder/'independent_smoke_review_01.json')
    if (review.get('schema')!='independent_Wang_CXX17_smoke_review_v1'
            or review.get('ref')!=spec['ref'] or review.get('version')!=1
            or review.get('kaggle_status')!='COMPLETE' or review.get('status')!='technical_smoke_verified'
            or review.get('rollout_eligible') is not True or review.get('jobs')!=spec['jobs']
            or review.get('server')!=server
            or review.get('new_candidate_measurements')!=0 or review.get('Ax_observations')!=0):
        return False
    controller=_small_json(folder/'smoke_controller.json')
    if (controller.get('schema')!='column_joint_cuda_smoke_controller_v1' or controller.get('ref')!=spec['ref']
            or controller.get('version')!=1 or controller.get('status')!='terminal_preserved'
            or controller.get('exact_status')!='COMPLETE' or controller.get('backup_complete') is not True
            or controller.get('jobs_manifest_sha256')!=spec['jobs']['sha256']
            or controller.get('server_audit_sha256')!=server.get('sha256')):
        return False
    paths={'deployment':folder/'terminal_deployment_01.json',
           'artifact_inventory':folder/'artifact_inventory'/(entry['job']['job']+'.json')}
    try:
        return (review['deployment']['sha256']==controller['terminal_sha256']
                and all(Path(review[key]['path']).resolve()==path
                        and hashlib.sha256(path.read_bytes()).hexdigest()==review[key]['sha256']
                        for key,path in paths.items()))
    except (KeyError,TypeError,ValueError,OSError):
        return False


def latest_round(root=ROOT):
    entries=submitted(root)
    if not entries:raise ValueError('No submitted research round')
    return max(entries,key=lambda e:e['stamp'])['round_id']

def pick(entries):
    selected=[]
    for account in (*ACCOUNTS,*sorted({e['job']['account'] for e in entries}-set(ACCOUNTS))):
        candidates=[e for e in entries if e['job']['account']==account]
        if not candidates:continue
        latest=max(candidates,key=lambda e:e['stamp'])
        # One account may have several workers. Never hide a second active run.
        selected.extend(sorted([e for e in candidates if e['saved'].get('status') in ACTIVE or e is latest],
            key=lambda e:e['stamp'],reverse=True))
    return selected


def related_rounds(round_id,root=ROOT):
    from tools.wang_bo_dashboard import current
    current_goal=current(root)
    if current_goal.get('project_definition_revision')==29 and current_goal.get('run_id','').startswith(round_id+'-'):
        return [round_id]
    """Only explicitly linked research phases share a view; unrelated jobs stay out."""
    try:
        value=json.loads((Path(root).parent/'work/iterative_human_fit'/round_id/'continuation.json').read_text())
        linked=value.get('dashboard_related_rounds',[round_id])
        if (not isinstance(linked,list) or any(not isinstance(r,str) or not re.fullmatch('[a-z0-9]{1,80}',r) for r in linked)):
            return [round_id]
        return sorted(set([round_id,*linked]))
    except (OSError,ValueError,TypeError):return [round_id]

def retained_lines(entry):
    """Exact-version captured logs survive a short/empty live stream read."""
    root=entry['state_path'].parent
    try:
        value=json.loads((root/'artifact_inventory'/(entry['job']['job']+'.json')).read_text(encoding='utf-8-sig'))
        if value.get('ref')!=entry['job']['kernel_slug'] or type(value.get('version_number')) is not int or value['version_number']!=1:return []
        p=Path(value['live_log_backup']['manifest_path']).resolve()
        if not p.is_relative_to(root.resolve()):return []
        log=json.loads(p.read_text(encoding='utf-8-sig'))
        if log.get('schema')!='vision_live_log_backup_v1' or log.get('source')!='kaggle_exact_version_log_stream' or log.get('ref')!=entry['job']['kernel_slug'] or type(log.get('version_number')) is not int or log['version_number']!=1:return []
        return [line for event in log.get('events',[]) for line in event.get('data','').splitlines()]
    except (OSError,ValueError,KeyError,TypeError):return []


def paired_pilot(job):
    return job.get('family')=='paired_sg_stdp' and job.get('stage')=='research_paired_sg_stdp_pilot'


def exact_paired_stream(row,entry):
    """Progress inherits the SDK/retained stream's exact identity,not a guess."""
    saved=entry.get('saved',{})
    return (type(row.get('version')) is int and row['version']==1
        and (not saved or type(saved.get('version_number')) is int and saved['version_number']==1
             and saved.get('ref')==entry['job']['kernel_slug'])
        and (not row.get('url') or row['url']=='https://www.kaggle.com/code/'+entry['job']['kernel_slug']))


def paired_update(progress,job):
    """Extract reported matched work; never infer coverage from Kaggle status."""
    if (progress.get('phase')!='paired_conv3_training' or progress.get('family')!='paired_sg_stdp'
            or progress.get('task')!=job.get('tasks',[None])[0]):return None
    done,total,epoch,pairs=(progress.get(k) for k in ('done','total','epoch','matched_completed_pairs'))
    epochs=job.get('max_epochs')
    if (any(type(v) is not int for v in (done,total,epoch,pairs,epochs)) or total<1 or epochs!=2
            or not 1<=epoch<=epochs or not 0<=done<=total or pairs!=(epoch-1)*total+done):return None
    arms=progress.get('arms',{});metrics=progress.get('metrics',{});values={}
    for arm in ('sg','stdp'):
        record=arms.get(arm,{});counts=record.get('counts',{})
        if type(record.get('completed_presentations')) is not int or record['completed_presentations']!=pairs:return None
        updates,silence=counts.get('updates',0),counts.get('silence',0)
        if any(type(v) is not int or not 0<=v<=pairs for v in (updates,silence)):return None
        values[arm]=dict(completed_presentations=pairs,updates=updates,silence=silence,
            last_metrics=metrics.get(arm,{}) if isinstance(metrics.get(arm,{}),dict) else {})
    return dict(epoch=epoch,max_epochs=epochs,epoch_done=done,epoch_total=total,
        matched_completed_pairs=pairs,total_pairs=epochs*total,arms=values,measured_at=progress.get('measured_at'))


def measured_batch_eta(history,now):
    """Recent observed batch throughput; never confuse a deadline with an ETA."""
    points={}
    for p in history:
        if p.get('phase') not in ('full_repeated_evaluation','shared_variability_noisy_R1','input_compression_noisy_R1','input_reliability_noisy_R1','background_drive_noisy_R1','human_bridge_noisy_R1','native_link_noisy_R1','human_head_contrast_noisy_R1','drive_time_TRAIN_pilot_R1','drive_matched_TRAIN_pilot_R1','native_precision_TRAIN_R3_extension','Wang_BO_initial_R3_images','Wang_context_GP_R3_images','rank1_native_residual_TRAIN_R3','rank1_native_step_TRAIN_R3','background_variance_paired_R3_images','Wang_critic_guided_GP_R3_images','incumbent_paired_Wang_TRAIN_R3_images','bounded_coupling_TRAIN_paired_R3_images','class_mix_paired_source0_TRAIN_R3','native_class_mix_step_source0_TRAIN_R3'):continue
        try:
            done,total=p['batches_done'],p['batches_total'];stamp=datetime.fromisoformat(p['measured_at'].replace('Z','+00:00'))
            if type(done) is int and type(total) is int and 2<done<=total and 0<=(now-stamp).total_seconds():
                points[stamp]=(done,total)
        except (ValueError,KeyError,TypeError):continue
    recent=sorted(points.items())
    if not recent or (now-recent[-1][0]).total_seconds()>90:return None
    end,(done,total)=recent[-1];recent=[(t,d) for t,d in recent if (end-t).total_seconds()<=180 and d[1]==total]
    distinct=[]
    for item in reversed(recent):
        if not distinct or item[1][0]<distinct[-1][1][0]:distinct.append(item)
    if len(distinct)<4:return None
    start,(first,_)=distinct[-1];seconds=(end-start).total_seconds()
    if seconds<60 or done-first<4:return None
    return dict(seconds=(total-done)*seconds/(done-first),observed_seconds=seconds,
        observed_batches=done-first,scope='Remaining native batches only; saving/review/download excluded')


def enrich(row,entry,now,*,include_saved_output=False):
    row['round_id']=entry.get('round_id')
    row['state_directory']=str(entry['state_path'].parent.resolve())
    row.setdefault('job_spec',entry['job']);row['role']=entry['job'].get('family',entry['job'].get('role',''))
    paired=paired_pilot(entry['job']);paired_stream=exact_paired_stream(row,entry) if paired else True
    if paired:row['role']=entry['job']['tasks'][0]+' paired SG / class-modulated STDP; Conv3 only; Conv1/2 fixed; human fit pending'
    if entry['job'].get('comparison_design')=='matched_activation_lower_layers_and_noise_v1':
        if entry['job'].get('operation')=='train':
            rule='R-STDP' if entry['job']['family']=='rstdp' else 'STDP'
            row['role']=f"{entry['job']['tasks'][0]} {rule} Conv3 training; Conv1/2 fixed; human fit pending"
        else:row['role']='Frozen layer evidence audit on visual TRAIN; no human fit'
    variant=entry['job'].get('plasticity_variant')
    if variant in ('synaptic_normalization', 'winner_history'):
        intervention='bounded synaptic normalization' if variant=='synaptic_normalization' else 'winner-history eligibility'
        row['role']=f"{entry['job']['tasks'][0]} R-STDP + {intervention}; Conv1/2 fixed; human fit pending"
    if variant in ('incoming_mass_threshold','synaptic_budget'):
        intervention='physical channel thresholds from initial masses' if variant=='incoming_mass_threshold' else 'shrink-only synaptic budget'
        row['role']=f"{entry['job']['tasks'][0]} R-STDP + {intervention}; Conv1/2 fixed; human fit pending"
    if variant=='multiwinner_class_modulated':
        row['role']=entry['job']['tasks'][0]+' k8 class-modulated additive STDP; fixed physical channel thresholds; human fit pending'
    if entry['job'].get('stage')=='research_frozen_case_cache':
        row['role']=entry['job']['tasks'][0]+' frozen Conv3: original / threshold-only / trained; no learning'
    if entry['job'].get('stage')=='research_paired_learning_cache':
        row['role']='3class four frozen SNN cases: initial / physical / SG / class-STDP; two source shards; no training or Wang simulation'
    if entry['job'].get('parameter_order') and entry['job'].get('proposal_sha256') and entry['job'].get('sensory_kind')=='prepared_evidence_capsule':row['role']='Optimize 6 Wang circuit parameters; SNN/connector/input fixed'
    if entry['job'].get('joint_search'):row['role']='Optimize 6 Wang parameters + input gain/contrast/duration; TRAIN connectors fixed'
    if entry['job'].get('controlled_coupling'):row['role']='Compare frozen connectors / input duration and strength; original full Wang fixed'
    if entry['job'].get('controlled_coupling_design')=='causal_train_v1':row['role']='Compare causal connectors; gain8 / 1000ms; original full Wang fixed'
    if entry['job'].get('kernel_comparison'):row['role']='Linear gain8 vs causal kernel gain8/16; full original2000-neuron Wang; human fit follows locally'
    if entry['job'].get('controlled_intrinsic'):row['role']='Tune w_plus / inhibition / NMDA; frozen TRAIN connector and input; full Wang'
    repeated=entry['job'].get('native_plan',{})
    if repeated.get('stage') in ('robust_full_repeated','robust_subset_repeated'):
        coverage=repeated['coverage'];scope='full image set' if repeated['stage']=='robust_full_repeated' else 'internal image subset'
        circuit=repeated.get('candidates',[{}])[0].get('circuit',{})
        defaults=dict(w_plus=1.6,inhibition_scale=1.,tau_nmda_ms=100.,background_scale=1.,selective_recurrence_scale=1.,excitatory_tau_ms=20.)
        kind='locked'
        if all(key in circuit for key in defaults):
            kind='tuned' if any(abs(circuit[key]-v)>1e-12 for key,v in defaults.items()) else 'original'
        row['role']=(f"{entry['job']['n_choices']}-choice {kind} Wang; {coverage['native_repeats_per_image']} paths/image; "
            f"shard {coverage['shard_index']+1}/{coverage['shard_count']} ({scope})")
        if entry['job'].get('native_execution') in ('two_gpu_repeated_v1','two_gpu_case_policy_v1'):row['role']+='; two-device backend'
        if entry['job'].get('kernel_repeated_comparison'):
            setting=repeated['candidates'][0]
            row['role']+=' | '+entry['job']['component']+' '+setting['evidence_case']+f" gain{setting['gain']:g}"
    if entry['job'].get('current_trained_R10') and not entry['job'].get('current_NMDA_area_image_v29'):
        c=repeated['coverage']
        row['role']=(f"{entry['job']['n_choices']}-choice fixed current model | full{c['noisy_images']} noisy images | plannedR10 "
            f"shard{c['shard_index']+1}/{c['shard_count']} | two GPUs | no SNN training")
    if entry['job'].get('current_variability_R1'):
        c=repeated['coverage'];conditions=', '.join(s['sensory_variability']['condition'] for s in repeated['candidates'])
        row['role']=(f"{entry['job']['n_choices']}-choice shared-input variability | {conditions} | "
            f"all{c['noisy_images']} noisy images | pairedR1 | full2000-neuron Wang | two GPUs")
    if entry['job'].get('current_compression_R1'):
        c=repeated['coverage'];settings=', '.join(f"g{x['input_compression']['gain_fraction']:g}/c{x['input_compression']['contrast_fraction']:g}" for x in repeated['candidates'])
        row['role']=(f"{entry['job']['n_choices']}-choice deterministic input compression | {settings} | "
            f"all{c['noisy_images']} noisy images | pairedR1 | full2000-neuron Wang | two GPUs; no SNN training")
    if entry['job'].get('current_reliability_R1'):
        c=repeated['coverage'];conditions=', '.join(s['input_reliability']['condition'] for s in repeated['candidates'])
        row['role']=(f"{entry['job']['n_choices']}-choice causal-input reliability | {conditions} | "
            f"all{c['noisy_images']} noisy images | pairedR1 | full2000-neuron Wang | two GPUs; no SNN training")
    if entry['job'].get('current_background_R1'):
        c=repeated['coverage'];scales=', '.join(str(s['background_drive']['scale']) for s in repeated['candidates'])
        row['role']=(f"{entry['job']['n_choices']}-choice native Wang background scale {scales} | "
            f"all{c['noisy_images']} noisy images | pairedR1 | full2000neurons | two GPUs; SNN/input/readout fixed")
    if entry['job'].get('current_native_link_R1'):
        c=repeated['coverage'];group=c['contexts'][0].split('_')[0]
        row['role']=(f"4-choice human-TRAIN native-link heads | {group} {len(c['contexts'])}/5 | all720 noisy images/head | "
            'pairedR1 | full2000neurons | two GPUs; SNN/circuit fixed; human fit pending')
    if entry['job'].get('current_human_head_contrast_R1'):
        c=repeated['coverage'];settings=', '.join(f"{s['evidence_case']}:c{s['input_compression']['contrast_fraction']:g}" for s in repeated['candidates'])
        row['role']=(f"3-choice human-head contrast | {settings} | all540 noisy images/head | "
            'pairedR1 | full2000neurons | two GPUs; total drive fixed; human fit pending')
    if entry['job'].get('current_drive_time_connector_TRAIN_pilot'):
        c=repeated['coverage']
        row['role']=(f"{entry['job']['n_choices']}-choice TRAIN connector probe | {len(c['contexts'])} heads / {c['native_data_paths']} paths | "
            'pairedR1 | full2000neurons | two GPUs; R-STDP vision fixed; not final human fit')
    if entry['job'].get('current_drive_matched_input_control'):
        c=repeated['coverage'];gains=[s['gain'] for s in repeated['candidates']]
        span=f"{min(gains):.3g}" if min(gains)==max(gains) else f"{min(gains):.3g}-{max(gains):.3g}"
        row['role']=(f"{entry['job']['n_choices']}-choice TRAIN mean-drive gain {span} | {len(c['contexts'])} frozen heads / {c['native_data_paths']} paths | "
            'pairedR1 | full2000neurons | two-GPU backend; SNN/head/q95 fixed; not final human fit')
    if entry['job'].get('current_native_precision_R3'):
        c=repeated['coverage']
        row['role']=(f"{entry['job']['n_choices']}-choice fixed-parameter TRAIN precision | {repeated['gain_rule']} | new repeat{repeated['reference_repeat']} | "
            f"{len(c['contexts'])} heads / {c['native_data_paths']} new paths | full2000neurons | two GPUs; combine cachedR1 plus both extensions for R3; not final fit/R10")
    if entry['job'].get('current_Wang_BO_initial_v29'):
        c=repeated['coverage']
        row['role']=(f"{entry['job']['n_choices']}-choice Wang fitting initialization | {len(c['candidate_ids'])} parameter points / {c['native_data_paths']} pairedR3 paths | "
            'gain/contrast/recurrence/inhibition; SNN and visual connector fixed; human-fit score pending')
    if entry['job'].get('current_Wang_BO_adaptive_v29'):
        c=repeated['coverage']
        row['role']=(f"{entry['job']['n_choices']}-choice ownTRAIN Bayesian Wang fitting | {len(c['candidate_ids'])} physical settings / {c['native_data_paths']} pairedR3 paths | "
            'shared identical simulations retain separate context ownership; human choices/DT/RT/confidence acceptance pending')
    if entry['job'].get('current_native_critic_Wang_GP_v29'):
        c=repeated['coverage']
        row['role']=(f"{entry['job']['n_choices']}-choice source_0 Wang GP proposal | {c['native_data_paths']} pairedR3 paths | "
            'native-choice emulator screens proposals only; actual full2000neuron/two-GPU measurement; visualW0 fixed; human-fit score pending')
    if entry['job'].get('current_incumbent_Wang_transfer_v29'):
        c=repeated['coverage']
        row['role']=(f"3-choice protected incumbent / frozen human-TRAIN source_0 head | {c['native_data_paths']} pairedR3 paths / two Wang arms | "
            'baseline vs relative gain/contrast/recurrence/inhibition perturbation; full2000neurons/two GPUs; human-fit improvement unverified')
    if entry['job'].get('current_native_aware_coupling_v29'):
        row['role']='3class bounded human-prior input link; SNN/Wang fixed; paired native R3; human fit pending'
    if entry['job'].get('current_NMDA_train_confirmation_v29'):
        plan=entry['job']['native_plan']
        row['role']=f"3-choice frozen human-TRAIN head | paired NMDA100/75 shared graph | {plan['coverage']['native_data_paths']} new R3 paths | full ownTRAIN confirmation, not held/final fit"
    if entry['job'].get('current_recurrence_ablation_v29'):
        row['role']=f"{entry['job']['n_choices']}-choice full2000-neuron recurrence ON/OFF | 200 label-free nominal paths / two physical GPUs | no image or human fitting"
    if entry['job'].get('current_class_mix_image_v29'):
        row['role']=f"4-choice human-TRAIN12parameter global class mix | {repeated['coverage']['native_data_paths']} pairedR3 image paths | full2000neurons/two GPUs; SNN/Wang/q95 fixed; native human fit pending"
    if entry['job'].get('current_NMDA_area_image_v29'):
        c=repeated['coverage'];s=repeated['candidates'][0];p=s['circuit']
        scope='human-TRAIN frozen head' if entry['job']['human_supervised_connector'] else 'visual-TRAIN frozen head'
        row['role']=(f"{entry['job']['n_choices']}-choice {scope} | NMDA {p['tau_nmda_ms']:g}ms/gamma{p['nmda_conductance_scale']:.4g} | "
            f"{c['native_data_paths']} pairedR3 image paths | full2000neurons/two GPUs; human fit pending")
    if entry['job'].get('current_NMDA_charge_v29'):
        row['role']=f"{entry['job']['n_choices']}-choice full2000-neuron NMDA decay/amplitude nominal controls; SNN unchanged; no images or human fit"
    if entry['job'].get('current_Wang_time_scale_v29'):
        points='/'.join(entry['job']['native_plan']['time_scale_point_ids'])
        row['role']='3class Wang membrane/NMDA '+points+'; qualified input fixed; full2000neurons/pairedR3; human fit pending'
    if entry['job'].get('current_rank1_native_residual_v29') or entry['job'].get('current_rank1_native_step_v29'):
        c=repeated['coverage']
        row['role']=(f"{entry['job']['n_choices']}-choice rank1 human-TRAIN connector transfer | {len(c['contexts'])} heads / {c['native_data_paths']} pairedR3 paths | "
            'full2000neurons/two GPUs; SNN/Wang/q95 fixed; actual human choice/DT/RT/confidence fit pending')
        if entry['job'].get('current_rank1_native_step_v29'):row['role']=row['role'].replace('rank1 human-TRAIN connector transfer','native step-amplitude control gamma.25/.5')
    if entry['job'].get('stage')=='research_paired_learning_wang':
        row['role']='3class '+str(entry['job'].get('snn_case'))+' evidence -> full Wang; two GPUs; R1 screen; human fit follows locally'
    if entry['job'].get('current_background_variance_v29'):
        c=repeated['coverage']
        row['role']=(f"{entry['job']['n_choices']}-choice native background variance | eta1.5/2, mean fixed | {c['native_data_paths']} pairedR3 paths | full2000neurons; SNN/visualW0 fixed; human fit pending")
    row['gpu']=None;row['stage_line']='Waiting for progress logs';row['progress_history']=[]
    if paired:
        row.pop('paired_training',None)
        row.pop('progress',None)
    retained=retained_lines(entry)
    observed=row.get('all_lines') or row.get('lines',[])
    captured=retained+observed
    exact_output=include_saved_output and type(row.get('version')) is int and row['version']==1
    if exact_output and not observed and retained:
        row['all_lines']=retained
    if entry.get('goal36_lane')=='smoke':
        row['goal36_smoke_worker_phase']=goal36_smoke_worker_phase(captured) if exact_paired_stream(row,entry) else None
    for line in captured:
        if line.startswith(('VISION_GPU ','WANG_GPU ')):
            try:
                sample=json.loads(line.split(' ',1)[1])
                if (sample.get('ref')==entry['job']['kernel_slug'] and type(sample.get('version_number')) is int
                        and sample['version_number']==1 and paired_stream
                        and (not row['gpu'] or sample.get('measured_at','')>=row['gpu'].get('measured_at',''))):row['gpu']=sample
            except ValueError:pass
        if line.startswith(('VISION_TRAIN ','VISION_CACHE ','RESEARCH_AUDIT ','WANG_PROGRESS ','WANG_STAGE ')):
            try:
                p=json.loads(line.split(' ',1)[1])
                if paired and (not paired_stream or p.get('family','paired_sg_stdp')!='paired_sg_stdp'
                        or p.get('task',entry['job']['tasks'][0])!=entry['job']['tasks'][0]):continue
                if p.get('measured_at') and type(p.get('batches_done')) is int and type(p.get('batches_total')) is int:
                    row['progress_history'].append(p)
                if p.get('measured_at') and row.get('progress',{}).get('measured_at','')>p['measured_at']:continue
                update=paired_update(p,entry['job']) if paired else None
                if paired and p.get('phase')=='paired_conv3_training' and update is None:continue
                row['progress']=p
                if update is not None:row['paired_training']=update
                row['stage_line']=str(p.get('phase','source audit'))
                if 'epoch' in p:row['stage_line']+=f" | epoch {p['epoch']}"
                if 'done' in p:row['stage_line']+=f" | {p['done']}/{p.get('total')}"
                if p.get('competition'):
                    c=p['competition']
                    row['stage_line']+=f" | learning winners {c.get('active_channels')}/{c.get('channels')}; top {100*c.get('dominant_channel_fraction',0):.1f}%"
                if 'batches_total' in p:row['stage_line']+=f" | {p.get('batches_done',0)}/{p['batches_total']} batches"
                if 'condition' in p:row['stage_line']+=' | '+str(p['condition'])
                if 'remaining_seconds' in p:row['stage_line']+=f" | {int(p['remaining_seconds'])}s "+('platform session limit remaining' if goal33_job(entry['job']) else 'left')
                elif 'remaining_work_seconds' in p:
                    label=('platform session limit remaining' if goal33_job(entry['job']) else 'worker time limit' if any(entry['job'].get(k) for k in ('current_native_link_R1','current_human_head_contrast_R1','current_drive_time_connector_TRAIN_pilot','current_drive_matched_input_control','current_native_precision_R3')) else
                        'platform budget' if any(entry['job'].get(k) for k in ('current_trained_R10','current_variability_R1','current_compression_R1','current_reliability_R1','current_background_R1','current_Wang_BO_initial_v29','current_Wang_BO_adaptive_v29','current_rank1_native_residual_v29','current_rank1_native_step_v29','current_background_variance_v29','current_native_critic_Wang_GP_v29','current_incumbent_Wang_transfer_v29','current_native_aware_coupling_v29','current_Wang_time_scale_v29','current_NMDA_charge_v29','current_NMDA_area_image_v29','current_NMDA_train_confirmation_v29','current_class_mix_image_v29')) else 'left')
                    row['stage_line']+=f" | {int(p['remaining_work_seconds'])}s {label}"
                if paired and row.get('paired_training'):
                    arms=row['paired_training']['arms']
                    row['stage_line']+=f" | matched pairs {row['paired_training']['matched_completed_pairs']} | SG {arms['sg']['updates']} / class-STDP {arms['stdp']['updates']} updates"
            except (ValueError,TypeError):pass
    row.pop('batch_eta',None)
    if (any(entry['job'].get(k) for k in ('current_trained_R10','current_variability_R1','current_compression_R1','current_reliability_R1','current_background_R1','current_native_link_R1','current_human_head_contrast_R1','current_drive_time_connector_TRAIN_pilot','current_drive_matched_input_control','current_native_precision_R3','current_Wang_BO_initial_v29','current_Wang_BO_adaptive_v29','current_rank1_native_residual_v29','current_rank1_native_step_v29','current_background_variance_v29','current_native_critic_Wang_GP_v29','current_incumbent_Wang_transfer_v29','current_native_aware_coupling_v29','current_Wang_time_scale_v29','current_NMDA_charge_v29','current_NMDA_area_image_v29','current_NMDA_train_confirmation_v29','current_class_mix_image_v29')) and row.get('status')=='RUNNING'
            and row.get('progress',{}).get('phase') in ('full_repeated_evaluation','shared_variability_noisy_R1','input_compression_noisy_R1','input_reliability_noisy_R1','background_drive_noisy_R1','native_link_noisy_R1','human_head_contrast_noisy_R1','drive_time_TRAIN_pilot_R1','drive_matched_TRAIN_pilot_R1','native_precision_TRAIN_R3_extension','Wang_BO_initial_R3_images','Wang_context_GP_R3_images','rank1_native_residual_TRAIN_R3','rank1_native_step_TRAIN_R3','background_variance_paired_R3_images','Wang_critic_guided_GP_R3_images','incumbent_paired_Wang_TRAIN_R3_images','bounded_coupling_TRAIN_paired_R3_images','qualified_head_intrinsic_time_scale_TRAIN_R3_images','NMDA_area75_paired_ownTRAIN_R3_images','NMDA_full_TRAIN_complement_paired_R3_images','class_mix_paired_source0_TRAIN_R3')):
        eta=measured_batch_eta(row['progress_history'],now)
        if eta:
            row['batch_eta']=eta;row['stage_line']+=f" | batch ETA~{eta['seconds']/60:.0f}min (recent measured rate)"
    if entry['job'].get('operation')=='audit' and row['stage_line']=='Waiting for progress logs':row['stage_line']='CPU source/mask audit; detailed log published at completion'
    if row.get('status')=='COMPLETE':
        row['stage_line']='GPU circuit bank finished; human fitting is separate' if entry['job'].get('operation')=='wang_intrinsic_search' else 'Finished; published results available'
        if entry['job'].get('current_trained_R10') and not entry['job'].get('current_NMDA_area_image_v29'):row['stage_line']='Native shard finished; complete R10 union and local human-fit validation still required'
        if entry['job'].get('current_NMDA_train_confirmation_v29'):row['stage_line']='Complement shard ended; verify all raw paths and cached full TRAIN union before human fitting; not finalR10/accepted fit'
        if entry['job'].get('current_class_mix_image_v29'):
            row['stage_line']='Class-mix shard ended; preserve and independently verify both shards before unchanged ownTRAIN choice guards; not accepted fit/finalR10'
            from tools.class_mix_native_dashboard_status import verified_review as class_mix_review
            if class_mix_review(ROOT,entry['job'].get('run_id','')):
                row['stage_line']='Verified600paths/1088files: bias better, choice/accuracy/omission guards fail; no new time/confidence fit; best unchanged'
        if entry['job'].get('current_recurrence_ablation_v29'):
            row['stage_line']='On/off canary ended; preserve and independently replay all CUDA/nominal paths before fair behavioral tuning; no recurrence-necessity claim'
            from tools.recurrence_nominal_dashboard_status import verified_review as recurrence_review
            if recurrence_review(ROOT,entry['job'].get('run_id','')):
                row['stage_line']='Verified:400nominal paths/all84argument loads/1062files; fair label-free thresholds reviewed; no human-fit or recurrence-necessity result'
        if entry['job'].get('current_variability_R1'):row['stage_line']='Paired input pilot finished; verify spikes and fit TRAIN observer locally; not R10 or accepted human fit'
        if entry['job'].get('current_compression_R1'):row['stage_line']='Input compression pilot finished; verify actual native paths before TRAIN fitting; not R10 or accepted human fit'
        if entry['job'].get('current_reliability_R1'):row['stage_line']='Sensory-reliability pilot finished; preserve and verify native paths before TRAIN fitting; not R10 or accepted human fit'
        if entry['job'].get('current_background_R1'):row['stage_line']='Native parameter pilot finished; verify rate arguments/spikes and ownTRAIN selection; not R10 or accepted human fit'
        if entry['job'].get('current_native_link_R1'):row['stage_line']='Native-link shard finished; preserve and verify both shards before ownTRAIN behavioral calibration; not accepted human fit'
        if entry['job'].get('current_human_head_contrast_R1'):row['stage_line']='Human-head contrast shard finished; verify all three shards before ownTRAIN choice selection; not accepted human fit'
        if entry['job'].get('current_drive_time_connector_TRAIN_pilot'):row['stage_line']='TRAIN connector shard finished; verify all six shards and paired ownTRAIN choices; not full coverage/R10 or accepted human fit'
        if entry['job'].get('current_rank1_native_residual_v29') or entry['job'].get('current_rank1_native_step_v29'):row['stage_line']='Rank1 pairedR3 TRAIN transfer finished; verify all raw paths then compare actual behavior; not accepted human fit/R10'
        if entry['job'].get('current_drive_matched_input_control'):row['stage_line']='TRAIN mean-drive control finished; verify all six shards against paired original-gain controls; not full coverage/R10 or accepted human fit'
        if entry['job'].get('current_native_precision_R3'):row['stage_line']='Fixed-parameter stream extension finished; preserve/verify all six, then combine exact cachedR1 plus repeats1/2; not full coverage/finalR10 or accepted fit'
        if entry['job'].get('current_background_variance_v29'):row['stage_line']='Native variance shard finished; preserve/verify all six and ownTRAIN behavior; not accepted human fit/R10'
    elif row.get('status')=='ERROR':
        exceptions=[safe_message(line.strip()) for line in captured
                    if re.match(r'^(?:[A-Za-z_][\w.]*Error|[A-Za-z_][\w.]*Exception):',line.strip())]
        if exceptions and not row.get('failure_message'):row['failure_message']=exceptions[-1][:180]
        if row['stage_line']=='Waiting for progress logs':
            row['stage_line']='Run failed before any worker progress was reported'
        if (entry['job'].get('staged_intrinsic') and any(
                line in ("NameError: name 'zipfile' is not defined", "NameError: name 'io' is not defined")
                for line in exceptions)):
            row['stage_line']='Source package assembly failed before native simulation'
    if entry['job'].get('current_class_mix_step_v29'):
        from tools.class_mix_step_dashboard_status import role as native_mix_role,stage as native_mix_stage
        row['role']=native_mix_role(entry['job'])
        row['stage_line']=native_mix_stage(ROOT,entry['job'],row.get('status'),row['stage_line'])
    if entry['job'].get('current_synaptic_precision_v30') is True:
        row['role']=(f"{entry['job']['n_choices']}-choice full2000-neuron synaptic/sensory-event controls | "
            'tauI / AMPA / GABA / sensory amplitude; two physical GPUs; no human fit')
        if row.get('status')=='COMPLETE':
            row['stage_line']='Physical probe ended; raw CUDA/readback/nominal review required; no new human-fit result'
    if entry['job'].get('current_log_gain_confirmation_v30') is True:
        job=entry['job'];fraction=job['log_gain_design']['gain_fraction']
        row['role']=(f"3-choice locked log-gain / constant-mean control x{fraction:g} | "
            f"{job['native_plan']['coverage']['native_data_paths']} NEW actual pairedR3 TRAIN paths | frozen full2000-neuron model")
        if row.get('status')=='COMPLETE':
            row['stage_line']='Native confirmation ended; full420-image union/equal-path/constant-mean review pending; no accepted human fit'
    if entry['job'].get('current_population_gain_v30') is True:
        job=entry['job'];fraction=job['population_gain_design']['gain_fraction']
        row['role']=(f"{job['n_choices']}-choice persistent population gain component x{fraction:g} | "
            f"{job['native_plan']['coverage']['native_data_paths']} actual pairedR3 TRAIN paths | fixed SNN/head/full2000-neuron Wang")
        if row.get('status')=='COMPLETE':
            row['stage_line']='Component finished; all raw-output/provenance review then ownTRAIN mixture fitting required; no human-fit acceptance'
            from tools.population_gain_dashboard import reviewed as population_review
            if population_review(ROOT,job.get('run_id','')):
                row['stage_line']='Verified native bank +24TRAINfits: K3partialchoice/biasgain but omissions fail; K4notqualified; no new reporter/best'
    if entry['job'].get('current_synaptic_image_v30') is True or entry['job'].get('current_recurrence_image_v30') is True:
        job=entry['job'];precision=job.get('current_synaptic_image_v30') is True
        name=('sensory precision a'+str(job['synaptic_image_design']['amplitude'])) if precision else 'true recurrent transmission OFF'
        row['role']=(f"{job['n_choices']}-choice {name} | {job['native_plan']['coverage']['native_data_paths']} actual R3 TRAIN paths | "
            'full2000neurons/two GPUs; frozen SNN/head; human-fit score pending')
        if row.get('status')=='COMPLETE':
            row['stage_line']='Native pilot ended; preserve all outputs, verify physical/input paths, then score original ownTRAIN endpoints; not accepted fit'
    if entry['job'].get('current_synaptic_fulltrain_v30') is True:
        job=entry['job'];part=job['confirmation_coverage']
        row['role']=(f"3-choice locked sensory a2.5 / complementary shard {part['shard_index']+1}/3 | "
            f"{part['new_paths']} NEW actual pairedR3 paths; union1260 includes450 cached; no repeated pilot or new head")
        if row.get('status')=='COMPLETE':
            row['stage_line']='Complementary shard ended; preserve and independently verify full420-image union before original choice guards and matched reports; no accepted fit'
    if goal32_job(entry['job']):
        job=entry['job'];n=180*job['n_choices']
        point=job.get('joint_intrinsic_design',{}).get('parameter_key') or job.get('native_plan',{}).get('point',{}).get('parameter_key','')
        row['role']=(f"{job['n_choices']}-choice Goal32 six-intrinsic point {point[:10]} | all{n} noisy images/R1 | "
            'source_0 ownTRAIN; frozen protected SNN/head/input; full2000neurons/two GPUs; not finalR10/accepted fit')
        if row.get('version') is None:
            row['stage_line']='Prepared locally; not submitted; no Kaggle worker or measured GPU utilization yet'
        if row.get('status')=='RUNNING' and row.get('progress',{}).get('phase')==GOAL32_DATA_PHASE:
            # Use the unchanged advancing-batch estimator after explicitly
            # selecting this stage's own measurements, never an old pilot.
            history=[dict(p,phase='full_repeated_evaluation') for p in row['progress_history'] if p.get('phase')==GOAL32_DATA_PHASE]
            eta=measured_batch_eta(history,now)
            if eta:
                row['batch_eta']=eta;row['stage_line']+=f" | batch ETA~{eta['seconds']/60:.0f}min (recent measured rate)"
        if row.get('status')=='COMPLETE':
            row['stage_line']='Goal32 native R1 point ended; preserve all files, verify all540/720 paths and ownTRAIN objective; not accepted fit/finalR10'
    if goal33_job(entry['job']):
        job=entry['job'];method=job.get('joint_intrinsic_design',{}).get('method','Ax actual native')
        # The immutable job stores the Ax origin; the request snapshot retains
        # the precise Bayesian/exploratory method without changing that job.
        request=_small_json(job.get('Ax_requests',{}).get('path',''))
        pending=request.get('tasks',{}).get(job['tasks'][0],{}).get('candidates',[])
        proposal=next((p for p in pending if p.get('trial_index')==job['Ax_trial_index']),{})
        method=proposal.get('method',method)
        row['Ax_trial_index']=job['Ax_trial_index'];row['Ax_method']=method
        row['role']=(f"{job['n_choices']}-choice Goal33 Ax trial {job['Ax_trial_index']} | "
            +('BoTorch qLogNEI' if 'qLogNEI' in method else 'Sobol exploration' if 'Sobol' in method else method)
            +f" | all{180*job['n_choices']} noisy images/R1 | source_0 ownTRAIN; full2000 neurons; not accepted fit")
        if job.get('class_shared_coupling_v33') is True:
            params=job['class_shared_coupling_design']['parameters']
            row['role']+=(f" | class-shared transfer: mix={params['mix']:.3f}, "
                f"relative gain={params['gain']:.3f}, temporal tilt={params['temporal_tilt']:.3f}; fixed best Wang")
            history=[dict(p,phase='full_repeated_evaluation') for p in row.get('progress_history',[])
                if p.get('phase')=='class_shared_coupling_actual_native_R1']
            if row.get('status')=='RUNNING' and row.get('progress',{}).get('phase')=='class_shared_coupling_actual_native_R1':
                eta=measured_batch_eta(history,now)
                if eta:
                    row['batch_eta']=eta;row['stage_line']+=f" | batch ETA~{eta['seconds']/60:.0f}min (recent measured rate)"
        if row.get('status')=='COMPLETE':
            row['stage_line']='Goal33 Ax trial ended; preserve/verify native paths then measure actual TRAIN J and constraints; not accepted fit/finalR10'
        if row.get('progress',{}).get('phase')=='parallel_gpu_validation_and_compile':
            row['stage_line']='CPU/CUDA validation and compilation; canonical image batches not started'
            remaining=row['progress'].get('remaining_work_seconds',row['progress'].get('remaining_seconds'))
            if isinstance(remaining,(int,float)):row['stage_line']+=f' | {int(remaining)}s platform session limit remaining'
    if precision_job(entry['job']):
        job=entry['job'];a=job['incumbent_precision_design']['amplitude']
        paths=job['native_plan']['coverage']['native_data_paths']
        row['role']=(f"{job['n_choices']}-choice Goal34 frozen incumbent | sensory event x{a:g}; Poisson rate /{a:g} | "
            f"mean input matched; {paths} native R1 paths; full2000 neurons / two GPUs; human fit NOT ACCEPTED")
        row['stage_line']=row.get('stage_line','Native measurement pending').replace('s left','s platform session limit remaining')
        phase=row.get('progress',{}).get('phase')
        if phase=='parallel_gpu_validation_and_compile':
            row['stage_line']='CPU/CUDA validation and compilation; canonical image batches not started'
        elif phase=='goal34_fixed_incumbent_precision_actual_R1':
            history=[dict(p,phase='full_repeated_evaluation') for p in row.get('progress_history',[])
                if p.get('phase')=='goal34_fixed_incumbent_precision_actual_R1']
            eta=measured_batch_eta(history,now)
            if row.get('status')=='RUNNING' and eta:
                row['batch_eta']=eta;row['stage_line']+=f" | batch ETA~{eta['seconds']/60:.0f}min (recent measured rate)"
        if row.get('status')=='COMPLETE':
            row['stage_line']='Native R1 ended; preserve every published file and independently verify spikes/input before ownTRAIN scoring; human fit NOT ACCEPTED'
    if repeat_compare_job(entry['job']):
        job=entry['job'];plan=job['native_plan'];repeat=plan['additional_repeat']
        paths=plan['coverage']['native_data_paths']
        row['stage_line']=row.get('stage_line','Native measurement pending').replace('s left','s platform session limit remaining')
        row['role']=(f"4-choice Goal34 paired confirmation | repeat {repeat}: a1 vs a1.5, fixed parameters | "
            f"{paths} NEW paths / {len(plan['batches'])} batches; full2000 neurons / two GPUs; source_0 TRAIN choices only; human fit NOT ACCEPTED")
        phase=row.get('progress',{}).get('phase')
        if row.get('version') is None:
            row['stage_line']='Prepared locally; exactv1 submission and actual GPU measurement pending'
        elif phase=='parallel_gpu_validation_and_compile':
            row['stage_line']='CPU/CUDA validation and compilation; canonical image batches not started'
        elif phase=='goal34_K4t5_paired_precision_additional_repeat_images':
            history=[dict(p,phase='full_repeated_evaluation') for p in row.get('progress_history',[])
                if p.get('phase')=='goal34_K4t5_paired_precision_additional_repeat_images']
            eta=measured_batch_eta(history,now)
            if row.get('status')=='RUNNING' and eta:
                row['batch_eta']=eta;row['stage_line']+=f" | batch ETA~{eta['seconds']/60:.0f}min (recent measured rate)"
        if row.get('status')=='COMPLETE':
            row['stage_line']='Exactv1 notebook ended; preserve and independently verify NEW paths, then review paired R3 union; human fit NOT ACCEPTED'
    gpu=row.get('gpu');fresh=False
    if gpu and row.get('status')=='RUNNING':
        try:fresh=0<=(now-datetime.fromisoformat(gpu['measured_at'].replace('Z','+00:00'))).total_seconds()<=90
        except (ValueError,KeyError,TypeError):pass
    row['gpu_fresh']=fresh
    path=entry['state_path'].parent/'artifact_inventory'/(entry['job']['job']+'.json')
    try:
        inventory=json.loads(path.read_text())
        if inventory.get('ref')==entry['job']['kernel_slug'] and inventory.get('version_number')==1:
            row['backup']=dict(downloaded_files=inventory.get('downloaded_files',0),
                available_files=inventory.get('available_files',inventory.get('currently_published_files',0)),
                backup_complete=inventory.get('status')=='backed_up')
            if exact_output and type(inventory['version_number']) is int and not row.get('artifact_details'):
                row['artifact_details']=dict(verified_files=inventory.get('downloaded_files'),
                                             bytes=inventory.get('downloaded_bytes'))
    except (OSError,ValueError):pass
    return row

def paired_learning_progress(config,base):
    """Display each registered fit/review without inferring worker liveness."""
    values=[]
    for task,path in config.get('fits',{}).items():
        folder=Path(path).resolve()
        if task!='3class' or not folder.is_relative_to(Path(base).resolve()):continue
        for case in ('original','physical_initial','sg','class_stdp'):
            try:
                stage=json.loads((folder/(case+'_stage.json')).read_text())
                progress=folder/case/'progress.json'
                p=json.loads(progress.read_text()) if progress.is_file() else {}
                report=folder/case/'comparison.json';result=json.loads(report.read_text()) if report.is_file() else {}
                checked=False;review=folder/(case+'_review')/'comparison.json'
                if result.get('status')=='complete' and review.is_file():
                    proof=json.loads(review.read_text())
                    digest=hashlib.sha256(report.read_bytes()).hexdigest()
                    checked=(proof.get('schema')=='independently_verified_paired_learning_kernel_TRAIN_v1'
                        and proof.get('status')=='verified' and proof.get('case')==case
                        and proof.get('comparison_sha256')==digest and proof.get('contexts_replayed')==41
                        and proof.get('normal_equation_fits_checked')==369)
                stamp=progress if progress.is_file() else folder/(case+'_stage.json')
                p.update(task=task,case=case,stage='Paired SG / class-STDP TRAIN connector: '+case,
                    status='complete' if checked else 'needs_review' if stage.get('phase')=='stopped_without_retry' else 'progress_recorded',
                    phase=stage.get('phase','pending'),outer_folds_total=5,
                    outer_folds_complete=len(result.get('outer_folds',[])) if result else p.get('outer',0),
                    independent_review_verified=checked,process_liveness_verified=False,
                    remaining_seconds_scope='case fit',
                    human_fit_accepted=False,wang_simulated=False,
                    progress_age_seconds=max(0,time.time()-stamp.stat().st_mtime))
                values.append(p)
            except (OSError,ValueError,TypeError):continue
    return values


def pooled_mean_progress(section,workspace):
    """Display recorded calibrations, without inferring worker or model success."""
    allowed=(Path(workspace)/'pooled_human_fit_20261101').resolve()
    try:
        path=Path(section['current_pooled_fit_ledger']).resolve()
        if not path.is_relative_to(allowed):return []
        ledger=json.loads(path.read_text())
        if ledger.get('schema')!='locked_full_pooled_fit_outer_ledger_v1':return []
        reviewed=False
        try:
            link=section['current_pooled_fit_review'];rp=Path(link['path']).resolve()
            if rp.is_relative_to(allowed) and hashlib.sha256(rp.read_bytes()).hexdigest()==link['sha256']:
                proof=json.loads(rp.read_text());cp=Path(proof['binding']['comparison']['path']).resolve()
                recorded={str(Path(a['result_path']).resolve()):a['result_sha256'] for a in ledger['attempts']}
                replayed={str(Path(a['path']).resolve()):a['sha256'] for a in proof['checked']}
                reviewed=(proof.get('schema')=='independently_replayed_full_pooled_mean_fit_v1'
                    and proof.get('status')=='verified' and proof.get('folds_replayed')==40
                    and cp.is_relative_to(allowed) and hashlib.sha256(cp.read_bytes()).hexdigest()==proof['binding']['comparison']['sha256']
                    and recorded==replayed and len(recorded)==40
                    and all(Path(p).is_relative_to(allowed) and hashlib.sha256(Path(p).read_bytes()).hexdigest()==s for p,s in recorded.items()))
        except (OSError,ValueError,KeyError,TypeError):pass
        expected={(g,f,c) for g in ('source','subject') for f in range(5)
                  for c in ('histogram','parametric')}
        values=[]
        for task in ('3class','4class'):
            attempts=[a for a in ledger['attempts'] if a.get('task')==task]
            keys=[(a.get('grouping'),a.get('fold'),a.get('confidence')) for a in attempts]
            if len(keys)!=len(set(keys)) or any(k not in expected for k in keys):return []
            valid={k for k,a in zip(keys,attempts) if a.get('status')=='converged'}
            complete=ledger.get('status')=='complete' and valid==expected
            terminal=ledger.get('status')=='complete'
            values.append(dict(task=task,stage='Pooled20 human means / current trained fullR1',
                status='complete' if complete else 'failed_or_incomplete' if terminal else 'progress_recorded',
                phase='Fixed neural choices; TRAIN-only time/confidence calibration',
                calibrations_complete=len(valid),calibrations_total=20,
                outer_folds_complete=sum(all((g,f,c) in valid for c in ('histogram','parametric'))
                    for g in ('source','subject') for f in range(5)),outer_folds_total=10,
                remaining_seconds=ledger['retained_before_run'][task]-ledger['total_process_wall_seconds'][task],
                progress_age_seconds=max(0,time.time()-path.stat().st_mtime),
                process_liveness_verified=False,fit_complete=complete,
                independent_review_verified=complete and reviewed,human_fit_accepted=False))
        return values
    except (OSError,ValueError,KeyError,TypeError):return []


def staged_pooled_progress(section,workspace):
    """Show the nested subset comparison without treating it as final human fit."""
    allowed=(Path(workspace)/'pooled_human_fit_20261101').resolve();values=[]
    try:
        config=section['staged_intrinsic'];base=Path(config['local_fitting_output']).resolve()
        if not base.is_relative_to(allowed):return []
        plan=json.loads((base/'plan.json').read_text())
        if plan.get('schema')!='staged_pooled_fit_execution_plan_v1':return []
    except (OSError,ValueError,KeyError,TypeError):return []
    reviewed=False;reviewed_tasks={};recovered={};reviewed_ledger=None
    try:
        proof=config['local_fit_comparison'];path=Path(proof['path']).resolve()
        if path.is_relative_to(allowed) and hashlib.sha256(path.read_bytes()).hexdigest()==proof['sha256']:
            summary=json.loads(path.read_text());binding=summary['binding'];review=summary['independent_arithmetic_review']
            reviewed=(summary['schema']=='staged_pooled_human_comparison_v1' and summary['status']=='complete'
                and review['status']=='verified' and review['all_required_views_verified'] is True
                and review['role_views_verified']==80 and Path(binding['ledger_path']).resolve()==(base/'outer_ledger.json').resolve()
                and hashlib.sha256((base/'outer_ledger.json').read_bytes()).hexdigest()==binding['ledger_sha256'])
            if reviewed:
                reviewed_ledger=json.loads((base/'outer_ledger.json').read_text())
                reviewed_tasks=summary['tasks']
                if binding.get('numerical_continuation_path'):
                    rp=Path(binding['numerical_continuation_path']).resolve()
                    if not rp.is_relative_to(allowed) or hashlib.sha256(rp.read_bytes()).hexdigest()!=binding['numerical_continuation_sha256']:
                        reviewed=False
                    else:
                        rv=json.loads(rp.read_text())
                        reviewed=(rv['status']=='complete' and rv['prior_ledger_sha256']==binding['ledger_sha256'])
                        if reviewed:
                            for row in rv['cases']:
                                if row['case']['status']=='converged':recovered[row['task']]=recovered.get(row['task'],0)+1
    except (OSError,ValueError,KeyError,TypeError):reviewed=False
    for task in ('3class','4class'):
        try:
            folder=base/task;result_path=folder/'result.json';progress_path=folder/'progress.json'
            result=json.loads(result_path.read_text()) if result_path.is_file() else {}
            task_reviewed=reviewed
            if task_reviewed:
                attempt=next((a for a in reviewed_ledger['attempts'] if a['task']==task),None)
                task_reviewed=bool(attempt and result_path.is_file() and hashlib.sha256(result_path.read_bytes()).hexdigest()==attempt['result_sha256'])
            p=json.loads(progress_path.read_text()) if progress_path.is_file() else {}
            p['phase']=p.get('stage',p.get('phase','Awaiting local fit'))
            if p.get('confidence'):p['phase']+=' | '+str(p['confidence'])
            folds=result.get('outer_folds',[]);expected={(g,f) for g in ('source','subject') for f in range(5)}
            def valid_fold(f):
                fits=f.get('calibrations',[])
                views=[(role,c.get('confidence')) for c in fits for role in c.get('roles',[])]
                return (f.get('status')=='complete' and all(c.get('status')=='converged' for c in fits)
                    and len(views)==4 and set(views)=={(r,k) for r in ('selected','reference') for k in ('histogram','parametric')})
            complete=(result.get('status')=='complete' and {(f.get('grouping'),f.get('fold')) for f in folds}==expected
                and len(folds)==10 and all(valid_fold(f) for f in folds))
            calibrations=[c for f in folds for c in f.get('calibrations',[])]
            original_converged=sum(c.get('status')=='converged' for c in calibrations)
            if task_reviewed:
                complete=all(reviewed_tasks[task][g][r][k]['all_required_folds_valid']
                    for g in ('source','subject') for r in ('selected','reference') for k in ('histogram','parametric'))
            terminal=result.get('status') in ('complete','failed_or_incomplete','failed_calibrations')
            p.update(task=task,stage='Nested Wang points / pooled human means (R1 subset)',
                status='complete' if complete else 'failed_or_incomplete' if terminal else 'progress_recorded',
                outer_folds_complete=len(folds),outer_folds_total=10,
                calibrations_complete=original_converged+(recovered.get(task,0) if task_reviewed else 0),fit_complete=complete,
                original_converged_calibrations=original_converged,numerically_recovered_calibrations=recovered.get(task,0) if task_reviewed else 0,
                independent_review_verified=complete and task_reviewed,process_liveness_verified=False,
                human_fit_accepted=False,full_human_fit_acceptance_met=False)
            if terminal:
                for n in ('candidate','confidence','grouping','fold','inner_fold'):p.pop(n,None)
                p.update(phase='Independent review complete; human fit not accepted' if task_reviewed else 'Fit ended; review pending' if complete else result.get('error','Fit incomplete'))
                p['calibrations_total']=len(calibrations)
                p.pop('remaining_seconds',None)
                if task_reviewed and task in summary.get('retained_local_fit_seconds',{}):
                    p.update(remaining_seconds=summary['retained_local_fit_seconds'][task],remaining_seconds_scope='retained local fitting budget')
            stamp=progress_path if progress_path.is_file() else result_path
            if stamp.is_file():p['progress_age_seconds']=max(0,time.time()-stamp.stat().st_mtime)
            values.append(p)
        except (OSError,ValueError,KeyError,TypeError):continue
    return values


def current_R10_progress(section,workspace):
    """Separate current full-native R10 calibration from older subset/R1 fits."""
    allowed=(Path(workspace)/'pooled_human_fit_20261101').resolve();values=[]
    try:
        config=section['current_reference_R10'];base=Path(config['fit_output']).resolve()
        if not base.is_relative_to(allowed):return []
        plan=json.loads((base/'plan.json').read_text())
        if plan.get('schema')!='current_reference_R10_local_fit_plan_v1':return []
    except (OSError,ValueError,KeyError,TypeError):return []
    review=None;ledger={}
    try:
        cp=(Path(config['comparison_output'])/'comparison.json').resolve()
        if cp.is_relative_to(allowed):
            candidate=json.loads(cp.read_text());lp=base/'outer_ledger.json'
            if (candidate.get('schema')=='current_reference_R10_human_comparison_v1' and candidate.get('status')=='complete'
                    and candidate['independent_arithmetic_review']['status']=='verified'
                    and candidate['independent_arithmetic_review']['calibrations_replayed']==40
                    and Path(candidate['binding']['ledger_path']).resolve()==lp.resolve()
                    and hashlib.sha256(lp.read_bytes()).hexdigest()==candidate['binding']['ledger_sha256']):
                ledger=json.loads(lp.read_text());review=candidate
    except (OSError,ValueError,KeyError,TypeError):pass
    for task in ('3class','4class'):
        try:
            folder=base/task;rp=folder/'result.json';pp=folder/'progress.json'
            result=json.loads(rp.read_text()) if rp.is_file() else {}
            p=json.loads(pp.read_text()) if pp.is_file() else {}
            folds=result.get('outer_folds',[]);keys=[(f.get('grouping'),f.get('fold')) for f in folds]
            expected={(g,i) for g in ('source','subject') for i in range(5)}
            def valid(f):
                fits=f.get('calibrations',[]);families=[c.get('confidence') for c in fits]
                return len(fits)==2 and set(families)=={'histogram','parametric'} and all(c.get('status')=='converged' for c in fits)
            complete=(result.get('status')=='complete' and len(keys)==10 and set(keys)==expected and all(valid(f) for f in folds))
            checked=False
            if review is not None:
                a=next(a for a in ledger['attempts'] if a['task']==task)
                checked=(complete and Path(a['result_path']).resolve()==rp.resolve()
                    and hashlib.sha256(rp.read_bytes()).hexdigest()==a['result_sha256'])
            terminal=result.get('status') in ('complete','failed_calibrations','failed_or_incomplete')
            p.update(task=task,stage='Pooled20 human means / current trained full noisyR10',
                status='complete' if complete else 'failed_or_incomplete' if terminal else 'progress_recorded',
                phase=p.get('stage','Awaiting local calibration'),outer_folds_complete=sum(valid(f) for f in folds),outer_folds_total=10,
                calibrations_complete=sum(c.get('status')=='converged' for f in folds for c in f.get('calibrations',[])),calibrations_total=20,
                fit_complete=complete,independent_review_verified=checked,process_liveness_verified=False,human_fit_accepted=False)
            if terminal:
                for n in ('candidate','confidence','grouping','fold'):p.pop(n,None)
                p['phase']='Independent arithmetic review complete; endpoint acceptance separate' if checked else 'Fits complete; review pending' if complete else result.get('error','Calibration incomplete')
            stamp=pp if pp.is_file() else rp
            if stamp.is_file():p['progress_age_seconds']=max(0,time.time()-stamp.stat().st_mtime)
            values.append(p)
        except (OSError,ValueError,KeyError,TypeError,StopIteration):continue
    return values


def shared_variability_progress(section,workspace):
    """TRAIN-only fitting progress; it never claims held prediction acceptance."""
    config=section.get('shared_input_variability',{});base=Path(workspace).resolve()/'pooled_human_fit_20261101'
    rows=[]
    for key,adaptive in (('fit_folder',False),('adaptive_fit_folder',True)):
        if not config.get(key):continue
        folder=Path(config[key]).resolve()
        if not folder.is_relative_to(base):continue
        for task in ('3class','4class'):
            result_path=folder/task/'result.json';progress_path=folder/task/'progress.json'
            if not result_path.is_file() and not progress_path.is_file():continue
            try:
                result=json.loads(result_path.read_text()) if result_path.is_file() else {}
                p=json.loads(progress_path.read_text()) if progress_path.is_file() else {}
                plan=json.loads((folder/'plan.json').read_text()) if (folder/'plan.json').is_file() else {}
                contexts=result.get('contexts',[]);calibrations=0
                for context in contexts:
                    for case in context['cases'].values():
                        path=Path(case['path']).resolve()
                        if not path.is_relative_to(folder) or hashlib.sha256(path.read_bytes()).hexdigest()!=case['sha256']:continue
                        value=json.loads(path.read_text());calibrations+=sum(c.get('status')=='converged' for c in value.get('calibrations',{}).values())
                done=result.get('status')==('own_TRAIN_selection_locked' if adaptive else 'initial_TRAIN_screen_complete') and len(contexts)==10
                reviewed=False
                if adaptive and config.get('adaptive_review_folder'):
                    report=Path(config['adaptive_review_folder']).resolve()/'comparison.json'
                    try:reviewed=report.is_relative_to(base) and json.loads(report.read_text()).get('status')=='complete'
                    except (OSError,ValueError):pass
                finished_phase=('Held comparison saved; scientific acceptance reviewed separately' if reviewed else
                    'TRAIN selections locked; held scoring pending' if adaptive else
                    'Initial TRAIN cache archived; adaptive pilot reviewed separately' if config.get('held_outcomes_evaluated') else
                    'TRAIN proposals ready; native confirmation and held scoring pending')
                rows.append(dict(p,task=task,stage='Pooled20 / input variability: '+('own-TRAIN GP confirmation fits' if adaptive else 'TRAIN observer and GP proposals'),
                    status='complete' if done else 'failed_or_incomplete' if result.get('status')=='failed_or_incomplete' else 'progress_recorded',
                    phase=finished_phase if done else p.get('stage','TRAIN fitting'),
                    outer_folds_complete=len(contexts),outer_folds_total=10,calibrations_complete=calibrations,
                    calibrations_total=plan.get('expected_calibrations',{}).get(task,120 if adaptive else 80),
                    fit_complete=done,held_outcomes_evaluated=reviewed,process_liveness_verified=False,human_fit_accepted=False))
            except (OSError,ValueError,KeyError,TypeError):continue
    return rows


def input_compression_progress(section,workspace):
    """Only report actual local fit/review artifacts; files are not liveness."""
    config=section.get('input_compression',{});base=Path(workspace).resolve()/'pooled_human_fit_20261101'
    if not config.get('fit_folder'):return []
    folder=Path(config['fit_folder']).resolve()
    if not folder.is_relative_to(base):return []
    reviewed=False
    if config.get('review_folder'):
        report=Path(config['review_folder']).resolve()/'comparison.json'
        try:reviewed=report.is_relative_to(base) and json.loads(report.read_text()).get('status')=='complete'
        except (OSError,ValueError):pass
    rows=[]
    for task in ('3class','4class'):
        result_path=folder/task/'result.json';progress_path=folder/task/'progress.json'
        if not result_path.exists() and not progress_path.exists():continue
        try:
            result=json.loads(result_path.read_text()) if result_path.exists() else {}
            p=json.loads(progress_path.read_text()) if progress_path.exists() else {}
            contexts=result.get('contexts',[]);calibrations=0
            for context in contexts:
                for item in context['cases'].values():
                    path=Path(item['path']).resolve()
                    if not path.is_relative_to(folder) or hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:continue
                    value=json.loads(path.read_text());calibrations+=sum(c.get('status')=='converged' for c in value.get('calibrations',{}).values())
            done=result.get('status')=='own_TRAIN_selection_locked' and len(contexts)==10
            rows.append(dict(p,task=task,stage='Pooled20 / deterministic input compression: own-TRAIN fitting',
                status='complete' if done else 'failed_or_incomplete' if result.get('status')=='failed_or_incomplete' else 'progress_recorded',
                phase=('Held comparison saved; scientific acceptance reviewed separately' if reviewed else 'TRAIN selections locked; held scoring pending') if done else p.get('stage','TRAIN fitting'),
                outer_folds_complete=len(contexts),outer_folds_total=10,calibrations_complete=calibrations,calibrations_total=80,
                fit_complete=done,held_outcomes_evaluated=reviewed,process_liveness_verified=False,human_fit_accepted=False))
        except (OSError,ValueError,KeyError,TypeError):continue
    return rows


def input_reliability_progress(section,workspace):
    """Sparse own-TRAIN fits; reused calibrations are not new neural repeats."""
    config=section.get('input_reliability',{})
    rows=input_compression_progress({'input_compression':config},workspace)
    for row in rows:
        row['stage']='Pooled20 / causal input reliability: TRAIN stability and report fitting'
        row['calibrations_total']=40
        if row.get('fit_complete'):
            try:
                result=json.loads((Path(config['fit_folder'])/row['task']/'result.json').read_text())
                # A rejected neural candidate never needs an observation fit.
                # Count the two confidence arms for actual saved cases, including
                # cached references, rather than the unused search capacity.
                row['calibrations_total']=2*sum(len(c['cases']) for c in result['contexts'])
            except (OSError,ValueError,KeyError,TypeError):
                row['calibrations_total']=None
        row['calibration_scope']='Saved cached/new report mappings; rejected candidates need no fit; not neural repetitions'
    return rows


def background_drive_progress(section,workspace):
    """Native coefficient selection is distinct from new observation fitting."""
    config=section.get('background_drive',{});base=Path(workspace).resolve()/'pooled_human_fit_20261101'
    if not config.get('fit_folder'):return []
    folder=Path(config['fit_folder']).resolve()
    if not folder.is_relative_to(base):return []
    reviewed=False
    if config.get('review_folder'):
        path=Path(config['review_folder']).resolve()/'comparison.json'
        try:
            value=json.loads(path.read_text());ledger=folder/'outer_ledger.json'
            reviewed=(path.is_relative_to(base) and value.get('schema')=='background_drive_human_R1_comparison_v1'
                and value.get('status')=='complete' and ledger.is_file()
                and value.get('binding',{}).get('ledger_sha256')==hashlib.sha256(ledger.read_bytes()).hexdigest())
        except (OSError,ValueError,TypeError):pass
    rows=[]
    for task in ('3class','4class'):
        path=folder/task/'result.json'
        if not path.exists():continue
        try:
            value=json.loads(path.read_text());n=len(value.get('contexts',[]))
            done=value.get('status')=='ownTRAIN_native_parameter_selection_locked' and n==10
            rows.append(dict(task=task,stage='Native Wang background coefficient / ownTRAIN selection; report maps fixed',
                status='complete' if done else value.get('status','progress_recorded'),
                phase='Independent held comparison saved' if reviewed else 'TRAIN parameter choices locked; held comparison pending' if done else 'TRAIN selection progress recorded',
                outer_folds_complete=n,outer_folds_total=10,fit_complete=done,held_outcomes_evaluated=reviewed,
                new_observation_fits=0,process_liveness_verified=False,human_fit_accepted=False))
        except (OSError,ValueError,TypeError):continue
    return rows


def human_spike_bridge_progress(section,workspace):
    """Show local bridge fitting separately from native Wang/human acceptance."""
    config=section.get('human_spike_bridge',{});base=Path(workspace).resolve()/'pooled_human_fit_20261101'
    if not config.get('fit_folder'):return []
    choices=[config.get('likelihood_folder'),config.get('fit_folder')]
    folder=next((Path(p).resolve() for p in choices if p and Path(p).resolve().is_relative_to(base)
        and Path(p).is_dir()),None)
    if folder is None:return []
    independent=None
    try:
        spec=config.get('likelihood_TRAIN_review',{})
        path=Path(spec['path']).resolve()
        if path.is_relative_to(base) and hashlib.sha256(path.read_bytes()).hexdigest()==spec['sha256']:
            value=json.loads(path.read_text())
            ledger=folder/'outer_ledger.json'
            if (value.get('status')=='verified' and value['fitted_ledger']['path']==str(ledger)
                    and value['fitted_ledger']['sha256']==hashlib.sha256(ledger.read_bytes()).hexdigest()):independent=value
    except (OSError,ValueError,KeyError,TypeError):pass
    rows=[]
    for task in ('3class','4class'):
        try:
            rp=folder/task/'result.json';pp=folder/task/'progress.json'
            if not rp.exists() and not pp.exists():continue
            result=json.loads(rp.read_text()) if rp.exists() else {}
            progress=json.loads(pp.read_text()) if pp.exists() else {}
            contexts=result.get('contexts',[]);status=result.get('status','progress_recorded')
            done=status in ('TRAIN_heads_locked','TRAIN_likelihood_heads_locked') and len(contexts)==10
            phase=progress.get('phase_detail','Own-TRAIN bridge fitting')
            if done:phase=f"TRAIN heads locked; source gate {result.get('source_contexts_qualified',0)}/5; native comparison pending"
            checked=independent.get('tasks',{}).get(task) if independent else None
            if checked:
                valid=sum(c.get('status')=='verified' for c in checked['contexts'])
                gates=sum(c.get('ownTRAIN_gate_qualified',False) and c.get('grouping')=='source' for c in checked['contexts'])
                phase=f"Independently reviewed {valid}/10 valid heads; source gate {gates}/5; "+('qualified for native transfer' if checked['ready_for_native_preparation'] else 'not qualified for native transfer')
            rows.append(dict(task=task,stage='Human TRAIN / causal spike bridge / CPU',
                status=('verified' if done else 'reviewed_with_invalid_contexts') if checked else 'complete' if done else status,phase=phase,
                context=progress.get('context'),alpha=progress.get('alpha'),inner_fold=progress.get('inner_fold'),
                outer_folds_complete=len(contexts),outer_folds_total=10,fit_complete=done,
                held_outcomes_evaluated=False,new_neural_paths=0,human_fit_accepted=False,
                independent_TRAIN_review_verified=bool(checked),
                independent_review_verified=bool(checked),
                native_preparation_qualified=checked['ready_for_native_preparation'] if checked else False,
                process_liveness_verified=False))
        except (OSError,ValueError,TypeError):continue
    return rows


def onpolicy_native_transfer_progress(workspace,execution_path=None):
    """Native-response proposal calibration is not a new human or GPU fit."""
    base=Path(workspace).resolve()/'pooled_human_fit_20261101'
    path=Path(execution_path) if execution_path else ROOT/'research/ONPOLICY_NATIVE_TRANSFER_EXECUTION_20261102.json'
    try:
        cfg=json.loads(path.read_text(encoding='utf-8-sig'));folder=Path(cfg['output_directory']).resolve()
        if not folder.is_relative_to(base):return []
    except (OSError,ValueError,KeyError,TypeError):return []
    proof=None
    try:
        spec=cfg['independent_review'];p=Path(spec['path']).resolve()
        if p.is_relative_to(base) and hashlib.sha256(p.read_bytes()).hexdigest()==spec['sha256']:
            v=json.loads(p.read_text())
            if v.get('status')=='verified' and v.get('fits_plan',{}).get('sha256')==hashlib.sha256((folder/'plan.json').read_bytes()).hexdigest():proof=v
    except (OSError,ValueError,KeyError,TypeError):pass
    rows=[]
    for task in ('3class','4class'):
        try:
            rp=folder/task/'task_result.json';pp=folder/task/'progress.json'
            r=json.loads(rp.read_text()) if rp.exists() else {};p=json.loads(pp.read_text()) if pp.exists() else {}
            done=r.get('status')=='native_calibrations_terminal' and len(r.get('records',[]))==10
            phase='Native-only calibration progress recorded; human fitting unchanged' if p else cfg.get('status','Preparation only')
            if done:phase='Native-response calibration ended; independent review pending; no new human fit'
            if proof:
                s=proof['summary'][task];phase=f"Native-predictive control reviewed; source gate {s['qualified_source_contexts']}/5; "+('eligible for proposals only' if s['eligible_for_proposals'] else 'not qualified; retain baseline')
            rows.append(dict(task=task,stage='Native response / drive-time surrogate / CPU',status='verified' if proof else 'complete' if done else r.get('status','progress_recorded'),
                phase=phase,context=None if done else p.get('context'),inner_fold=None if done else p.get('fold'),
                outer_folds_complete=10 if done else p.get('contexts_complete',0),outer_folds_total=10,fit_complete=done,
                independent_review_verified=bool(proof),held_outcomes_evaluated=False,human_fit_accepted=False,new_neural_paths=0,
                conditional_native_model_only=True,process_liveness_verified=False,goal_complete=False))
        except (OSError,ValueError,KeyError,TypeError):continue
    return rows


def drive_time_connector_progress(workspace,execution_path=None):
    """Report actual human-TRAIN head fits without claiming native acceptance."""
    base=Path(workspace).resolve()/'pooled_human_fit_20261101'
    path=Path(execution_path) if execution_path else ROOT/'research/DRIVE_TIME_BRIDGE_EXECUTION_20261102.json'
    try:
        cfg=json.loads(path.read_text(encoding='utf-8-sig'));folder=Path(cfg['output_directory']).resolve()
        if not folder.is_relative_to(base):return []
    except (OSError,ValueError,KeyError,TypeError):return []
    proof=None
    try:
        spec=cfg['independent_TRAIN_review'];p=Path(spec['path']).resolve()
        if p.is_relative_to(base) and hashlib.sha256(p.read_bytes()).hexdigest()==spec['sha256']:
            v=json.loads(p.read_text())
            if v.get('status')=='verified' and v.get('fit_plan',{}).get('sha256')==hashlib.sha256((folder/'plan.json').read_bytes()).hexdigest():proof=v
    except (OSError,ValueError,KeyError,TypeError):pass
    rows=[]
    for task in ('3class','4class'):
        try:
            rp=folder/task/'task_result.json';pp=folder/task/'progress.json'
            r=json.loads(rp.read_text()) if rp.exists() else {};p=json.loads(pp.read_text()) if pp.exists() else {}
            done=r.get('status')=='connector_attempts_terminal' and len(r.get('records',[]))==20
            phase=cfg.get('status','Preparation') if not p else 'Matched human TRAIN connector optimization progress recorded'
            if done:phase='CPU connector fits ended; independent TRAIN review pending'
            if proof:
                s=proof['summary'][task];phase=f"Reviewed TRAIN heads:full {s['full']['source_contexts_qualified']}/5,drive/time {s['drive_time']['source_contexts_qualified']}/5 source gates; native pilot not yet verified"
            rows.append(dict(task=task,stage='Human TRAIN connector / matched native drive-time loss / CPU',status='verified' if proof else 'complete' if done else r.get('status','progress_recorded'),phase=phase,
                context=None if done else p.get('context'),inner_fold=None if done else p.get('start'),outer_folds_complete=20 if done else p.get('contexts_complete',0),outer_folds_total=20,
                fit_complete=done,independent_review_verified=bool(proof),held_outcomes_evaluated=False,new_neural_paths=0,human_fit_accepted=False,goal_complete=False,process_liveness_verified=False))
        except (OSError,ValueError,KeyError,TypeError):continue
    return rows


def mean_confidence_progress(workspace,execution_path=None):
    """Read confidence fit snapshots; no GPU/process/fit-acceptance inference."""
    base=Path(workspace).resolve()/'pooled_human_fit_20261101'
    path=Path(execution_path) if execution_path else ROOT/'research/MEAN_CONFIDENCE_TRANSFER_EXECUTION_20261102.json'
    try:
        config=json.loads(path.read_text(encoding='utf-8-sig'));folder=Path(config['output_directory']).resolve()
        if not folder.is_relative_to(base):return []
    except (OSError,ValueError,KeyError,TypeError):return []
    verified=False;held=False
    try:
        spec=config['independent_TRAIN_review'];p=Path(spec['path']).resolve()
        if p.is_relative_to(base) and hashlib.sha256(p.read_bytes()).hexdigest()==spec['sha256']:
            proof=json.loads(p.read_text());verified=proof.get('status')=='verified' and proof.get('all40context_arm_views_verified') is True
    except (OSError,ValueError,KeyError,TypeError):pass
    try:
        spec=config['held_comparison'];p=Path(spec['path']).resolve()
        if p.is_relative_to(base) and hashlib.sha256(p.read_bytes()).hexdigest()==spec['sha256']:
            report=json.loads(p.read_text());held=verified and report.get('status')=='complete' and report.get('all_original_human_observations')==25200
    except (OSError,ValueError,KeyError,TypeError):pass
    values=[]
    for task in ('3class','4class'):
        try:
            rp=folder/task/'TRAIN_task.json';pp=folder/task/'progress.json'
            r=json.loads(rp.read_text()) if rp.exists() else {};p=json.loads(pp.read_text()) if pp.exists() else {}
            done=r.get('status')=='TRAIN_confidence_bank_locked' and len(r.get('records',[]))==20
            phase='Held confidence comparison saved; choices/times fixed; overall human fit unaccepted' if done and held else 'Independent TRAIN review passed; held comparison separate' if done and verified else 'TRAIN models locked; independent review pending' if done else p.get('phase','Awaiting progress')
            values.append(dict(task=task,stage='Current mean-confidence geometry / native-latency control / CPU',
                status='verified' if done and verified else 'complete' if done else r.get('status','progress_recorded'),phase=phase,
                context=None if done else p.get('context'),arm=None if done else p.get('arm'),inner_fold=None if done else p.get('inner'),
                confidence=None if done else p.get('family'),outer_folds_complete=20 if done else p.get('contexts_complete',0),outer_folds_total=20,
                fit_complete=done,independent_review_verified=verified,held_outcomes_evaluated=held,
                process_liveness_verified=False,new_neural_paths=0,choices_and_old_times_fixed=True,human_fit_accepted=False,goal_complete=False))
        except (OSError,ValueError,KeyError,TypeError):continue
    return values


def human_bridge_native_progress(section,workspace):
    """A sealed R1 comparison is distinct from CPU gates and final acceptance."""
    base=Path(workspace).resolve()/'pooled_human_fit_20261101'
    try:
        spec=section.get('human_spike_bridge',{}).get('native_human_review',{})
        path=Path(spec['path']).resolve()
        if not (path.is_relative_to(base) or path.is_relative_to(ROOT/'research')):return []
        if hashlib.sha256(path.read_bytes()).hexdigest()!=spec['sha256']:return []
        seal=json.loads(path.read_text())
        if seal.get('schema')!='sealed_human_TRAIN_bridge_native_human_comparison_v1' or seal.get('status')!='verified_not_accepted_human_fit':return []
        report=Path(seal['comparison']['path']).resolve()
        if not report.is_relative_to(base) or hashlib.sha256(report.read_bytes()).hexdigest()!=seal['comparison']['sha256']:return []
        data=json.loads(report.read_text())
        if data['status']!='complete' or seal['human_fit_accepted'] or seal['goal_complete']:return []
        ratio=seal['primary_source_ratios']['choice_jsd']
        return [dict(task='3class',stage='Human-trained bridge / full Wang R1 / held human comparison',
            status='reviewed_not_accepted',phase=f'Native paths verified; choice JSD error {ratio:.2f}x human margin; mean DT/RT/C pass margins; matched controls not beaten',
            outer_folds_complete=10,outer_folds_total=10,calibrations_complete=28,calibrations_total=28,
            fit_complete=True,independent_review_verified=True,new_neural_paths=seal['actual_native_image_paths'],
            human_fit_accepted=False,full_human_fit_acceptance_met=False,goal_complete=False,
            final_R10_confirmation=seal['final_R10_confirmation'],process_liveness_verified=False)]
    except (OSError,ValueError,KeyError,TypeError):return []


def native_choice_link_progress(section,workspace):
    """Reviewed surrogate heads are proposals for an actual native comparison."""
    base=Path(workspace).resolve()/'pooled_human_fit_20261101'
    config=section.get('human_spike_bridge',{}).get('native_choice_link',{})
    try:
        proofs=[]
        for name in ('source_review','subject_review'):
            spec=config[name];path=Path(spec['path']).resolve()
            if not path.is_relative_to(base) or hashlib.sha256(path.read_bytes()).hexdigest()!=spec['sha256']:return []
            proof=json.loads(path.read_text());target=Path(proof['fitted_result']['path']).resolve()
            if proof.get('status')!='verified' or not target.is_relative_to(base):return []
            if hashlib.sha256(target.read_bytes()).hexdigest()!=proof['fitted_result']['sha256']:return []
            proofs.append(proof)
        source,subject=proofs
        return [dict(task='4class',stage='Human TRAIN / native-choice surrogate / CPU',status='verified_CPU_proxy',
            phase=f"Reviewed source gate {source['source_gates']}/5; subject gate {subject['subject_gates']}/5; full Wang comparison pending",
            outer_folds_complete=10,outer_folds_total=10,fit_complete=True,independent_review_verified=True,
            new_neural_paths=0,native_preparation_qualified=bool(subject['ready_for_registered_native_preparation']),
            actual_native_benefit_verified=False,human_fit_accepted=False,full_human_fit_acceptance_met=False,
            final_R10_confirmation=False,goal_complete=False,process_liveness_verified=False)]
    except (OSError,ValueError,KeyError,TypeError):return []


def native_link_observer_progress(section,workspace):
    """Local calibration progress never implies native or human-fit acceptance."""
    base=Path(workspace).resolve()/'pooled_human_fit_20261101';config=section.get('native_link_observers',{})
    try:
        controller=Path(config['controller']).resolve();fits=Path(config['fits']).resolve()
        if not controller.is_relative_to(base) or not fits.is_relative_to(base):return []
        state=json.loads(controller.read_text());rows=[]
        for grouping in ('source','subject'):
            folder=fits/grouping;progress=folder/'progress.json';result=folder/'TRAIN_task.json'
            p=json.loads(progress.read_text()) if progress.is_file() else {}
            r=json.loads(result.read_text()) if result.is_file() else {}
            contexts=r.get('contexts',[]);calibrations=0
            for c in contexts:
                for model in c.get('models',{}).values():
                    spec=model.get('TRAIN_result',{});path=Path(spec.get('path','')).resolve()
                    if not path.is_relative_to(base) or not path.is_file():continue
                    fitted=json.loads(path.read_text());calibrations+=sum(a.get('status')=='converged' for a in fitted.get('calibrations',[]))
            rows.append(dict(task='4class',stage=f'Matched reference / human-head DT, RT, confidence / {grouping}',
                status=r.get('status',state.get('status','progress_recorded')),phase=p.get('phase',state.get('phase')),
                context=p.get('context'),arm=p.get('arm'),confidence=p.get('confidence'),
                calibrations_complete=calibrations,calibrations_total=20,outer_folds_complete=len(contexts),outer_folds_total=5,
                fit_complete=r.get('status')=='TRAIN_observers_locked',held_evaluation_performed=False,
                independent_review_verified=False,human_fit_accepted=False,full_human_fit_acceptance_met=False,
                final_R10_confirmation=False,goal_complete=False,process_liveness_verified=False))
        return rows
    except (OSError,ValueError,KeyError,TypeError):return []


def lower_readout_progress(section,workspace):
    """Offline spike views, TRAIN calibration and acceptance are separate facts."""
    base=Path(workspace).resolve()/'pooled_human_fit_20261101';link=section.get('lower_readout_followup',{})
    try:
        path=Path(link['path']).resolve()
        if hashlib.sha256(path.read_bytes()).hexdigest()!=link['sha256']:return []
        config=json.loads(path.read_text());folder=Path(config['fit_output']).resolve()
        if not folder.is_relative_to(base):return []
        report=Path(config['comparison_output']).resolve()/'comparison.json';review=None
        if report.is_relative_to(base) and report.is_file():
            value=json.loads(report.read_text());ledger=folder/'outer_ledger.json'
            if (value.get('schema')=='lower_causal_readout_human_R1_comparison_v1'
                    and ledger.is_file()
                    and value.get('binding',{}).get('ledger_sha256')==hashlib.sha256(ledger.read_bytes()).hexdigest()
                    and value.get('independent_selection_review',{}).get('status')=='verified'):
                review=value
        rows=[]
        for task in ('3class','4class'):
            result_path=folder/task/'result.json';progress=folder/task/'progress.json'
            if not result_path.exists() and not progress.exists():continue
            result=json.loads(result_path.read_text()) if result_path.exists() else {}
            p=json.loads(progress.read_text()) if progress.exists() else {};contexts=result.get('contexts',[])
            done=result.get('status')=='own_TRAIN_selection_locked' and len(contexts)==10
            p.update(task=task,stage='Pooled20 / lower causal readout of saved Wang spikes',
                status='complete' if done else 'failed_or_incomplete' if result.get('status')=='failed_or_incomplete' else 'progress_recorded',
                phase=('Held comparison saved; human acceptance reviewed separately' if review else 'TRAIN selection locked; held scoring pending') if done else p.get('stage','Own-TRAIN fitting'),
                outer_folds_complete=len(contexts),outer_folds_total=10,fit_complete=done,
                held_outcomes_evaluated=review is not None,new_neural_paths=0,human_fit_accepted=False,
                process_liveness_verified=False)
            if review:p['remaining_seconds']=review['retained_local_fit_seconds'][task]
            rows.append(p)
        return rows
    except (OSError,ValueError,KeyError,TypeError):return []


def collapsing_readout_progress(section,workspace):
    """A verified TRAIN-only choice screen is not a behavioral fit."""
    base=Path(workspace).resolve()/'pooled_human_fit_20261101';config=section.get('collapsing_readout_screen',{})
    try:
        link=config['independent_review'];path=Path(link['path']).resolve()
        if not path.is_relative_to(base) or hashlib.sha256(path.read_bytes()).hexdigest()!=link['sha256']:return []
        review=json.loads(path.read_text());bank_path=Path(review['bank']['path']).resolve()
        if (not bank_path.is_relative_to(base) or review.get('status')!='verified'
                or hashlib.sha256(bank_path.read_bytes()).hexdigest()!=review['bank']['sha256']):return []
        bank=json.loads(bank_path.read_text());rows=[]
        for task in ('3class','4class'):
            contexts=bank['tasks'][task]['contexts'];source=review['eligible_contexts_by_task_and_grouping'][task]['source']
            rows.append(dict(task=task,stage='Pooled20 / time-varying readout: TRAIN-only choice screen',
                status='complete',phase=f'{source}/5 source-TRAIN folds qualified; no time/confidence fitting',
                outer_folds_complete=len(contexts),outer_folds_total=10,fit_complete=False,
                observation_fitting_performed=False,new_native_paths=0,held_outcomes_evaluated=False,
                independent_review_verified=True,process_liveness_verified=False,human_fit_accepted=False))
        return rows
    except (OSError,ValueError,KeyError,TypeError):return []


def linked_readout_progress(round_id,root=ROOT):
    """Show explicitly linked local studies without inferring process liveness."""
    base=Path(root).parent/'work/iterative_human_fit';values=[]
    try:continuation=json.loads((base/round_id/'continuation.json').read_text())
    except (OSError,ValueError,TypeError):return values
    links=[(task,path,label) for section,label in [('readout_revision','nested sustained-readout human comparison'),
        ('controlled_coupling','nested connector / input human comparison'),
        ('kernel_human_comparison','nested kernel + full Wang human choice/time/confidence comparison'),
        ('kernel_gated_human_comparison','R10 causal decision-availability / dwell human comparison'),
        ('causal_native_comparison','nested causal connector human comparison'),
        ('targeted_intrinsic','nested intrinsic Wang human comparison'),
        ('background_readout_reselection','nested readout comparison after background controls'),
        ('fixed_R10_observer_recalibration','nested R10 time/confidence recalibration'),
        ('memory_timing_human_fit','nested input-duration/gain and readout comparison'),
        ('subset_sustained_readout','nested sustained readout on fixed-connector R10'),
        ('timed_confidence_followup','stage4 confidence-only nested calibration; choices/times fixed'),
        ('incoming_confidence_followup','stage4 incoming evidence + neural time confidence; choices/times fixed')]
        for task,path in continuation.get(section,{}).get('fits',{}).items()]
    for task,path,label in links:
        try:
            folder=Path(path).resolve()
            if task not in ('3class','4class') or not folder.is_relative_to(base.resolve()):continue
            progress=folder/'progress.json';p=json.loads(progress.read_text())
            if p.get('task')!=task:continue
            result=folder/'result.json';complete=False
            if result.is_file():
                r=json.loads(result.read_text());folds=r.get('folds',[])
                complete=(r.get('status')=='complete' and len(folds)==10 and
                    {(f.get('grouping'),f.get('fold')) for f in folds}=={(kind,n) for kind in ('source','subject') for n in range(5)} and
                    all(f.get('status')=='converged' for f in folds))
            recorded=p.get('status')
            status='complete' if complete else recorded if recorded in ('failed','failed_or_incomplete','incomplete_or_nonconverged','no_eligible_sustained_rule') else 'progress_recorded'
            p.update(stage=label,status=status,
                progress_age_seconds=max(0,time.time()-progress.stat().st_mtime),process_liveness_verified=False)
            values.append(p)
        except (OSError,ValueError,TypeError):continue
    kernel=continuation.get('kernel_control',{})
    for task,path in kernel.get('fits',{}).items():
        try:
            folder=Path(path).resolve()
            if task not in ('3class','4class') or not folder.is_relative_to(base.resolve()):continue
            p=json.loads((folder/'progress.json').read_text());report=folder/'comparison.json'
            result=json.loads(report.read_text());complete=result.get('status')=='complete' and len(result.get('outer_folds',[]))==5
            verified=False
            review=Path(kernel.get('reviews',{}).get(task,''))
            if complete and review.is_file() and review.resolve().is_relative_to(base.resolve()):
                proof=json.loads(review.read_text())
                with report.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
                verified=proof.get('status')=='verified' and proof.get('comparison_sha256')==digest and proof.get('contexts_replayed')==41
            p.update(stage='Causal-kernel visual TRAIN screen; no Wang/human fit',task=task,
                status='complete' if complete and verified else 'review_pending' if complete else 'progress_recorded',
                outer_folds_complete=len(result.get('outer_folds',[])),
                human_fit_accepted=False,wang_simulated=False,independent_review_verified=verified,
                process_liveness_verified=False)
            values.append(p)
        except (OSError,ValueError,TypeError):continue
    for task,path in continuation.get('frozen_case_analysis',{}).get('fits',{}).items():
        try:
            folder=Path(path).resolve()
            if task not in ('3class','4class') or not folder.is_relative_to(base.resolve()):continue
            progress=folder/'progress.json';p=json.loads(progress.read_text())
            if p.get('task')!=task:continue
            complete=False
            report=folder/'comparison.json'
            if report.is_file():
                result=json.loads(report.read_text())
                complete=(result.get('schema')=='matched_fixed_SNN_case_readout_comparison_v1'
                    and result.get('status')=='complete' and set(result.get('cases',{}))=={'original','physical_initial','trained'})
                if complete:
                    for case in result['cases'].values():
                        proof=Path(case['review'])
                        with proof.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
                        checked=json.loads(proof.read_text())
                        complete=complete and digest==case['review_sha256'] and checked.get('status')=='verified' and checked.get('contexts_replayed')==41
            p.update(stage='Matched original / threshold-only / trained SNN readout CV; TRAIN only, no human fit',
                status='complete' if complete else 'needs_review' if p.get('status')=='needs_review' else 'progress_recorded',
                independent_review_verified=complete,human_fit_accepted=False,wang_simulated=False,
                progress_age_seconds=max(0,time.time()-progress.stat().st_mtime),process_liveness_verified=False)
            case=p.get('case')
            if case in ('original','physical_initial','trained'):
                detail=folder/case/'progress.json'
                if detail.is_file():p['case_progress']=json.loads(detail.read_text())
            values.append(p)
        except (OSError,ValueError,KeyError,TypeError):continue
    values.extend(paired_learning_progress(continuation.get('paired_learning_connector_analysis',{}),base))
    values.extend(matched_case_human_progress(continuation.get('matched_case_human_comparison',{}),base))
    values.extend(matched_case_human_progress(continuation.get('gap_integral_human_comparison',{}),base,family='gap_integral'))
    values.extend(matched_case_human_progress(continuation.get('control_image_human_comparison',{}),base,family='control_images'))
    values.extend(matched_case_human_progress(continuation.get('paired_learning_human_comparison',{}),base,family='paired_learning'))
    values.extend(pooled_mean_progress(continuation.get('current_pooled_human_fit_goal_20261101',{}),base.parent))
    values.extend(staged_pooled_progress(continuation.get('current_pooled_human_fit_goal_20261101',{}),base.parent))
    values.extend(current_R10_progress(continuation.get('current_pooled_human_fit_goal_20261101',{}),base.parent))
    values.extend(shared_variability_progress(continuation.get('current_pooled_human_fit_goal_20261101',{}),base.parent))
    values.extend(input_compression_progress(continuation.get('current_pooled_human_fit_goal_20261101',{}),base.parent))
    values.extend(input_reliability_progress(continuation.get('current_pooled_human_fit_goal_20261101',{}),base.parent))
    values.extend(background_drive_progress(continuation.get('current_pooled_human_fit_goal_20261101',{}),base.parent))
    values.extend(human_spike_bridge_progress(continuation.get('current_pooled_human_fit_goal_20261101',{}),base.parent))
    values.extend(onpolicy_native_transfer_progress(base.parent))
    values.extend(drive_time_connector_progress(base.parent))
    values.extend(mean_confidence_progress(base.parent))
    values.extend(human_bridge_native_progress(continuation.get('current_pooled_human_fit_goal_20261101',{}),base.parent))
    values.extend(native_choice_link_progress(continuation.get('current_pooled_human_fit_goal_20261101',{}),base.parent))
    values.extend(native_link_observer_progress(continuation.get('current_pooled_human_fit_goal_20261101',{}),base.parent))
    values.extend(lower_readout_progress(continuation.get('current_pooled_human_fit_goal_20261101',{}),base.parent))
    values.extend(collapsing_readout_progress(continuation.get('current_pooled_human_fit_goal_20261101',{}),base.parent))
    return values


def matched_case_human_progress(section,base,*,family='matched'):
    """Read a stored local fit/review state; it does not prove process liveness.

    Terminal result metadata supersedes a stale progress file. A completed
    numerical fit, a bound independent review and human-fit acceptance remain
    separate facts. This R1 screen cannot establish full human acceptance.
    """
    schemas={
        'matched':('nested_matched_frozen_SNN_Wang_human_fit_v1','verified_nested_matched_frozen_SNN_Wang_human_review_v1'),
        'gap_integral':('nested_gap_integral_matched_human_fit_v1','verified_nested_gap_integral_matched_human_review_v1'),
        'control_images':('nested_control_qualified_intrinsic_human_fit_v1','verified_nested_control_qualified_intrinsic_human_review_v1'),
        'paired_learning':('nested_paired_learning_human_fit_v1','verified_nested_paired_learning_human_review_v1'),
    }
    if family not in schemas:raise ValueError('Unknown registered local human comparison')
    fit_schema,review_schema=schemas[family]
    stage={'gap_integral':'Causal gap-integral readout / nested human choice, time and confidence',
           'control_images':'Control-qualified Wang excitation/inhibition / nested human choice, time and confidence',
           'paired_learning':'Paired SG / class-modulated STDP + full Wang / nested human choice, time and confidence',
           'matched':'Matched SNN cases + physical Wang parameters / nested human choice, time and confidence'}[family]
    values=[];base=Path(base).resolve()
    if not isinstance(section,dict) or not isinstance(section.get('fits',{}),dict):return values
    reviews=section.get('reviews',{})
    if not isinstance(reviews,dict):reviews={}
    for task,path in section.get('fits',{}).items():
        try:
            if task not in ('3class','4class'):continue
            folder=Path(path).resolve()
            if not folder.is_relative_to(base):continue
            progress=folder/'progress.json';result_path=folder/'result.json';p={}
            if progress.is_file():
                recorded=json.loads(progress.read_text())
                if isinstance(recorded,dict) and recorded.get('task')==task:p=recorded
            result=None
            if result_path.is_file():result=json.loads(result_path.read_text())
            complete=False;terminal=None;folds=[]
            if result is not None:
                valid=(isinstance(result,dict) and result.get('schema')==fit_schema
                    and result.get('task')==task and result.get('native_repeats_per_image')==1
                    and result.get('full_human_fit_acceptance_met') is False)
                if not valid:terminal='needs_review'
                else:
                    folds=result.get('folds',[])
                    complete=(result.get('status')=='complete' and isinstance(folds,list) and len(folds)==10 and
                        {(f.get('grouping'),f.get('fold')) for f in folds if isinstance(f,dict)}==
                            {(kind,n) for kind in ('source','subject') for n in range(5)} and
                        all(isinstance(f,dict) and f.get('status')=='converged' and isinstance(f.get('models'),dict) and
                            set(f['models'])=={'reference','selected'} and
                            all(isinstance(m,dict) and m.get('status')=='converged' for m in f['models'].values()) for f in folds))
                    terminal='review_pending' if complete else result.get('status','needs_review')
                    if terminal=='complete':terminal='needs_review'
            verified=False;review_path=None
            if task in reviews:
                candidate=Path(reviews[task]).resolve()
                if candidate.is_relative_to(base):
                    review_path=candidate if candidate.suffix.lower()=='.json' else candidate/'comparison.json'
                    if complete and review_path.is_file():
                        try:review=json.loads(review_path.read_text())
                        except (OSError,ValueError):review={}
                        if not isinstance(review,dict):review={}
                        proof=review.get('proof',{})
                        if not isinstance(proof,dict):proof={}
                        with result_path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
                        verified=(review.get('schema')==review_schema
                            and review.get('status')=='verified' and review.get('task')==task
                            and review.get('native_repeats_per_image')==1
                            and review.get('full_human_fit_acceptance_met') is False
                            and proof.get('fit_result_sha256')==digest
                            and proof.get('outer_selections_checked')==10 and proof.get('outer_scores_reconstructed')==20)
            if verified:terminal='complete'
            status=terminal or (p.get('status') if p.get('status') in
                ('failed','failed_or_incomplete','incomplete_or_nonconverged','needs_review') else
                'progress_recorded' if p else 'not_started')
            p.update(task=task,stage=stage,comparison_family=family,
                status=status,fit_directory=str(folder),fit_complete=complete,fit_status=result.get('status') if isinstance(result,dict) else None,
                independent_review_verified=verified,human_fit_accepted=False,full_human_fit_acceptance_met=False,
                native_repeats_per_image=1,outer_folds_complete=sum(isinstance(f,dict) and f.get('status')=='converged' for f in folds) if isinstance(folds,list) else 0,
                outer_folds_total=10,process_liveness_verified=False,
                scope='Internal R1 screen; completed fits/reviews are not full human-fit acceptance')
            saved=result_path if result_path.is_file() else progress
            if saved.is_file():p['progress_age_seconds']=max(0,time.time()-saved.stat().st_mtime)
            else:p.pop('progress_age_seconds',None)
            if review_path is not None:p['independent_review_path']=str(review_path)
            if complete:p['phase']='independent_review_complete' if verified else 'fit_complete_review_pending'
            elif result is not None:p['phase']='terminal_fit_requires_review'
            elif not p.get('phase'):p['phase']='awaiting_local_fit'
            if result is not None:
                for field in ('grouping','fold','candidate','selected','view','readout_id','inner_fold','inner_candidates_done','remaining_seconds'):
                    p.pop(field,None)
            values.append(p)
        except (OSError,ValueError,KeyError,TypeError,AttributeError):continue
    return values


def snapshot(round_id,root=ROOT,memory=None,*,jobs_path=None,state_path=None,read_entry=None):
    linked=related_rounds(round_id,root)
    explicit=jobs_path is not None or state_path is not None
    if explicit and (jobs_path is None or state_path is None):raise ValueError('Explicit jobs and state must be paired')
    discovered=explicit_entries(jobs_path,state_path,round_id) if explicit else [e for e in submitted(root) if e['round_id'] in linked]
    goal36=[] if explicit else goal36_entries(round_id,root)
    if goal36:
        # Preserve other active work without polling unrelated terminal history.
        discovered=[entry for entry in discovered if entry['saved'].get('status') in ACTIVE]
    entries=goal36+pick(discovered);now=datetime.now(timezone.utc);rows=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending=[pool.submit(read_entry or poll_entry,e) for e in entries]
        for entry,future in zip(entries,pending):
            try:rows.append(future.result())
            except Exception as exc:rows.append(dict(job=entry['job']['job'],account=entry['job']['account'],version=1,status='READ_ERROR',lines=[],url='',error=type(exc).__name__))
    from tools.v30_native_result_dashboard import reviewed as reviewed_v30,applies as applies_v30,job_line as v30_job_line,local_rows as v30_local_rows
    v30_review=reviewed_v30(root)
    # Samples can arrive while polling. Compare their clocks with the completed
    # observation, not its start, which could mark a new sample as "future".
    now=datetime.now(timezone.utc)
    if memory is not None:rows=memory.update(round_id,rows,now)
    rows=[enrich(row,entry,now) for row,entry in zip(rows,entries)]
    for row,entry in zip(rows,entries):
        lane=entry.get('goal36_lane')
        if lane:
            row['goal36_lane']=lane
            row['role']={'smoke':'Goal36 full-Wang CUDA validation',
                         'matched':'Goal36 matched ownTRAIN pilot',
                         'joint':'Goal36 reserved joint ownTRAIN pilot'}[lane]
            row['goal36_queue_age']=goal36_queue_age(row,entry['saved'])
            if lane=='smoke':
                row['goal36_smoke_review_verified']=goal36_smoke_review_verified(row,entry)
            if row.get('version') is None:
                row['url']=''
                row['stage_line']='Prepared locally; no submitted version'
            continue
        if applies_v30(v30_review,entry['job']):
            row['stage_line']=v30_job_line(v30_review,entry['job'])
            row['role']=row.get('role','').replace('human-fit score pending','reviewed pilot; no accepted human fit')
    ordered=[]
    current_accounts={row['account'] for row in rows}
    order=(*[a for a in ACCOUNTS if not explicit or a in current_accounts],*sorted(current_accounts-set(ACCOUNTS)))
    for account in order:
        matches=[row for row in rows if row['account']==account]
        ordered.extend(matches or [dict(account=account,job=account+'-idle',version=None,status='IDLE',role='No job assigned',
            stage_line='No job assigned in this round',job_spec=dict(gpu_required=False),gpu_fresh=False,url='')])
    rows=ordered
    if goal36:
        details=next((entry['goal36_details'] for entry in goal36 if 'goal36_details' in entry),{})
        return dict(round_id=round_id,related_rounds=linked,rows=rows,local=[],updated_at=now,
                    active_goal_stage='Goal36 | '+goal36_view(rows),goal36=True,goal36_details=details)
    current_compare=repeat_compare_view(entries)
    if current_compare:
        return dict(round_id=round_id,related_rounds=linked,rows=rows,local=[],updated_at=now,
            controller=current_compare['controller'],active_goal_stage=current_compare['stage'],
            goal34_repeat_compare=current_compare)
    current_precision=precision_view(entries)
    if current_precision:
        return dict(round_id=round_id,related_rounds=linked,rows=rows,local=[],updated_at=now,
            controller=current_precision['controller'],active_goal_stage=current_precision['stage'],
            goal34_precision=current_precision)
    current33=goal33_view(entries,root)
    if current33:
        return dict(round_id=round_id,related_rounds=linked,rows=rows,local=[],updated_at=now,
            controller=current33['controller'],active_goal_stage=current33['stage'],goal33=current33)
    local=[]
    for task in ('3class','4class'):
        base=Path(root).parent/'work/iterative_human_fit'/round_id/'cpu'/task
        candidates=list(base.glob('*/progress.json'))+list(base.glob('*/*/progress.json'))
        full_reference=base.parent.parent/'full_reference_fit'/task/'progress.json'
        if full_reference.is_file():candidates.append(full_reference)
        for path in sorted((p for p in candidates if p.is_file()),key=lambda p:p.stat().st_mtime,reverse=True):
            try:
                p=json.loads(path.read_text());p.update(task=task,stage='full-image R10 reference human fit' if path==full_reference else str(path.parent.relative_to(base)),progress_age_seconds=max(0,time.time()-path.stat().st_mtime),process_liveness_verified=False);local.append(p);break
            except (OSError,ValueError):pass
        for folder,label in (('threshold_connectors','clean visual TRAIN threshold mappings'),
            ('augmented_connectors','noisy visual TRAIN mappings (not human fitting)'),
            ('temporal_connectors','regional/temporal visual TRAIN mappings (not human fitting)'),
            ('layer_probes','frozen layer information diagnostic (not human fitting)'),
            ('excitability_probes','fixed-weight TRAIN activation diagnostic (not human fitting)'),
            ('activation_connectors','full visual TRAIN activation confirmation (not human fitting)')):
            path=Path(root).parent/'work/iterative_human_fit'/round_id/folder/task/'progress.json'
            try:
                p=json.loads(path.read_text());p.update(task=task,stage=label,progress_age_seconds=max(0,time.time()-path.stat().st_mtime),process_liveness_verified=False);local.append(p)
            except (OSError,ValueError):pass
    for entry in entries:
        if entry['job'].get('operation')!='qualified_intrinsic_screen_r3':continue
        for folder,label in [('human_fit','paired intrinsic Wang human fit'),('predictive_profile','Wang predictive policy comparison')]:
            base=entry['state_path'].parent/folder
            paths=list(base.glob('*/progress.json'))
            if (base/'progress.json').is_file():paths.append(base/'progress.json')
            for path in sorted(paths,key=lambda p:p.stat().st_mtime,reverse=True):
                try:
                    p=json.loads(path.read_text())
                    p.update(task=entry['job']['tasks'][0],stage=label+' / '+path.parent.name,progress_age_seconds=max(0,time.time()-path.stat().st_mtime),process_liveness_verified=False)
                    local.append(p);break
                except (OSError,ValueError):pass
    native_bo=any(current_wang_bo(e['job']) for e in entries)
    if native_bo:
        from tools.wang_bo_dashboard import observer_progress
        local=observer_progress(root)
    else:local.extend(linked_readout_progress(round_id,root))
    controller=None
    controllers=[]
    controller_paths=[p for rid in linked for p in (Path(root).parent/'work/iterative_human_fit'/rid).glob('*controller.json')]
    controller_paths+=[e['state_path'].parent/'confirmation_controller.json' for e in entries]
    controller_paths+=[e['state_path'].parent/'control_controller.json' for e in entries]
    controller_paths+=[e['state_path'].parent/'parameter_controller.json' for e in entries]
    controller_paths+=[e['state_path'].parent/'population_gain_controller.json' for e in entries if e['job'].get('current_population_gain_v30')]
    controller_paths+=[e['state_path'].parent/'log_gain_confirmation_controller.json' for e in entries if e['job'].get('current_log_gain_confirmation_v30')]
    controller_paths+=[e['state_path'].parent/'protected_kinetic_controller.json' for e in entries if e['job'].get('current_protected_kinetic_v30')]
    controller_paths+=[e['state_path'].parent/'protected_kinetic_image_controller.json' for e in entries if e['job'].get('current_protected_kinetic_image_v30')]
    if native_bo:controller_paths+=[e['state_path'].parent/n for e in entries if current_wang_bo(e['job']) for n in ('stage_controller.json','native_controller.json','behavioral_stage_controller.json','nominal_controller.json','image_controller.json','recurrence_controller.json','class_mix_controller.json','class_mix_step_controller.json','synaptic_controller.json','v30_image_controller.json','sensory_fulltrain_controller.json')]
    for path in controller_paths:
        try:
            candidate=json.loads(path.read_text())
            current_native_controller=native_bo and path.parent in {e['state_path'].parent for e in entries if current_wang_bo(e['job'])} and candidate.get('status') in ('running','needs_review','requires_cause_review','native_bank_verified','nominal_bank_verified','image_bank_verified','full_TRAIN_bank_verified','recurrence_bank_verified','class_mix_bank_verified','class_mix_step_bank_verified','native_step_choices_reviewed','ownTRAIN_proposals_ready_native_measurement_required','synaptic_nominal_bank_verified','v30_native_banks_verified','full_TRAIN_native_bank_verified')
            if candidate.get('round_id') in linked or current_native_controller:controllers.append((candidate.get('status')=='running',path.stat().st_mtime,candidate))
        except (OSError,ValueError):pass
    if controllers:controller=max(controllers,key=lambda row:row[:2])[2]
    try:
        if any(e['job'].get('current_log_gain_confirmation_v30') is True for e in entries):
            active_goal_stage='Goal30: K3 locked log-gain confirmation vs constant-mean input;2880new actual TRAIN paths;pilot choicegain11.7% at equalR3,not full human-fit acceptance'
        elif any(e['job'].get('current_population_gain_v30') is True for e in entries):
            active_goal_stage='Goal30: six-account persistent class-common gain components; actual full Wang R3 TRAIN measurements, not fitted participant parameters or accepted human fit'
            from tools.population_gain_dashboard import reviewed as population_review,stage_label as population_label
            newest=max((e for e in entries if e['job'].get('current_population_gain_v30')),key=lambda e:e.get('stamp',''))
            if population_review(root,newest['job']['run_id']) and not any(r.get('status') in ACTIVE for r in rows):
                active_goal_stage=population_label()
        elif any(e['job'].get('current_synaptic_fulltrain_v30') is True for e in entries):
            active_goal_stage='Goal30: locked K3 sensory a2.5 full original ownTRAIN confirmation; three complementary GPU shards /810new+450cached paths; no accepted human fit'
        elif any(e['job'].get('current_synaptic_image_v30') is True or e['job'].get('current_recurrence_image_v30') is True for e in entries):
            active_goal_stage='Goal30: six-account actual native TRAIN pilot; four sensory-precision initial measurements plus two same-input recurrence-OFF controls; behavior/GP fitting follows verified paths'
        elif any(e['job'].get('current_synaptic_precision_v30') is True for e in entries):
            active_goal_stage='Goal30 ACTIVE: new Wang inhibitory/synaptic/sensory-event physical controls; same method, independent task fits; protected best unchanged'
        elif any(e['job'].get('current_class_mix_step_v29') for e in entries):
            active_goal_stage='Goal29:3native optimizer initial points on3accounts; global mixing strength/contrast;1800pairedR3 paths; no new accepted human fit'
        elif any(e['job'].get('current_class_mix_image_v29') for e in entries):
            active_goal_stage='Goal29: K4 explicit human-TRAIN class-mix connector / fixed full Wang,600pairedR3 paths on two accounts; recurrence controls separate; no accepted human fit'
            from tools.class_mix_native_dashboard_status import verified_review as class_mix_review,stage_label as class_mix_label
            newest=max((e for e in entries if e['job'].get('current_class_mix_image_v29')),key=lambda e:e.get('stamp',''))
            if class_mix_review(root,newest['job']['run_id']) and not any(r.get('status') in ACTIVE for r in rows):
                active_goal_stage=class_mix_label()
                if controller and controller.get('status')=='class_mix_bank_verified':controller=dict(controller,phase='reviewed_class_mix_choice_failure_no_new_reporter')
        elif any(e['job'].get('current_recurrence_ablation_v29') for e in entries):
            active_goal_stage='Goal29: full2000-neuron recurrence ON/OFF CUDA + label-free drive controls on two accounts; fair human tuning/contribution comparison still pending'
        elif any(e['job'].get('current_NMDA_train_confirmation_v29') for e in entries):
            active_goal_stage='Goal29: fixed K3 head; paired NMDA100/75 full ownTRAIN confirmation; three shards / 1710 new plus810 cached R3 paths; behavioral review pending'
            from tools.nmda_full_TRAIN_dashboard_status import verified_review,stage_label
            newest=max((e for e in entries if e['job'].get('current_NMDA_train_confirmation_v29')),key=lambda e:e.get('stamp',''))
            proof=verified_review(root,newest['job']['run_id'])
            if proof and not any(r.get('status') in ACTIVE for r in rows):
                active_goal_stage=stage_label(proof)
                if controller and controller.get('status')=='full_TRAIN_bank_verified':
                    controller=dict(controller,phase='full_TRAIN_reviewed_bias_guard_failed')
                for row in rows:
                    if row.get('job_spec',{}).get('current_NMDA_train_confirmation_v29'):
                        row['stage_line']='All outputs preserved and full TRAIN native paths verified; class-bias guard failed; no new human time/confidence fit'
        elif any(e['job'].get('current_NMDA_area_image_v29') for e in entries):
            active_goal_stage='Goal29: frozen-input NMDA image comparison and matched K3 four-cell control; actual human-fit review pending'
            from tools.nmda_image_dashboard_status import verified_review,stage_label
            newest=max((e for e in entries if e['job'].get('current_NMDA_area_image_v29')),key=lambda e:e.get('stamp',''))
            proof=verified_review(root,newest['job']['run_id'])
            if proof and not any(r.get('status') in ACTIVE for r in rows):
                active_goal_stage=stage_label(proof)
                if controller and controller.get('status')=='image_bank_verified':
                    controller=dict(controller,phase='reviewed_native_pilot_block_complete')
        elif any(e['job'].get('current_NMDA_charge_v29') for e in entries):active_goal_stage='Goal29: full2000-neuron NMDA decay/amplitude nominal control on two accounts; human-fit scores unchanged'
        elif any(e['job'].get('current_Wang_time_scale_v29') for e in entries):
            closed=time_scale_closed_review(root,entries)
            if closed:
                active_goal_stage='Goal29: membrane/NMDA and neural-readout reviews complete; no qualified improvement; protected best unchanged'
                if controller and controller.get('status')=='native_bank_verified':
                    controller=dict(controller,phase='reviewed_native_pilot_block_complete')
            else:active_goal_stage='Goal29: fixed qualified K3 link; actual full-Wang membrane/NMDA sensitivity on three accounts; human choice/time/confidence review pending'
        elif any(e['job'].get('current_background_variance_v29') for e in entries):active_goal_stage='Goal29: actual mean-preserving Wang background variance control; human fit pending'
        elif any(e['job'].get('current_rank1_native_step_v29') for e in entries):active_goal_stage='Goal29: actual native connector-step amplitude control; human behavioral validation pending'
        elif any(e['job'].get('current_rank1_native_residual_v29') for e in entries):active_goal_stage='Goal29: human-TRAIN rank1 residual connector transfer in full Wang; actual choice/DT/RT/confidence review pending'
        elif native_bo:active_goal_stage='Goal29: ownTRAIN Bayesian native Wang parameter fitting / pairedR3; human choice/DT/RT/confidence acceptance pending'
        else:
            continuation=json.loads((Path(root).parent/'work/iterative_human_fit'/round_id/'continuation.json').read_text())
            active_goal_stage=safe_message(str(continuation.get('current_pooled_human_fit_goal_20261101',{}).get('active_stage','')))[:800]
    except (OSError,ValueError,TypeError):active_goal_stage=''
    if v30_review and any(applies_v30(v30_review,e['job']) for e in entries):
        local=v30_local_rows(v30_review)+local
        # Old K4 rows may remain visible while the new K3 confirmation runs.
        # A closed pilot must never replace a newer stage or hide its controller.
        if all(applies_v30(v30_review,e['job']) for e in entries if current_wang_bo(e['job'])):
            from tools.v30_native_result_dashboard import stage_label as v30_stage_label
            active_goal_stage=v30_stage_label(v30_review)
            controller=None
    full_current=[e for e in entries if e['job'].get('current_synaptic_fulltrain_v30')]
    if full_current:
        from tools.sensory_fulltrain_dashboard import reviewed as full_review,stage_label as full_label,local_row as full_local
        newest=max(full_current,key=lambda e:e.get('stamp',''));sealed=full_review(root,newest['job']['run_id'])
        if sealed and all(r.get('status') not in ACTIVE for r in rows):
            active_goal_stage=full_label(sealed);local=[full_local(sealed)]+local;controller=None
            for row in rows:
                if row.get('job_spec',{}).get('current_synaptic_fulltrain_v30'):
                    row['stage_line']='All2165publishedfiles preserved; raw1260-path union and original choice guards reviewed; class-bias guard failed, no new report/best promotion'
    from tools.ordinal_confidence_dashboard import reviewed as ordinal_review,local_rows as ordinal_rows,stage_label as ordinal_label
    ordinal=ordinal_review(root)
    if ordinal:
        local=ordinal_rows(ordinal)+local
        if not controller and all(r.get('status') not in ACTIVE for r in rows):active_goal_stage=ordinal_label(ordinal)
    from tools.goal30_followup_dashboard import closure as followup_closure,local_rows as followup_rows,stage_label as followup_label
    followup=followup_closure(root)
    if (followup and any(e['job'].get('kernel_slug') in followup['_refs'] for e in entries)
            and not any(e['job'].get('current_protected_kinetic_v30') for e in entries)
            and all(r.get('status') not in ACTIVE for r in rows)):
        active_goal_stage=followup_label();local=followup_rows(root)+local;controller=None
        for row in rows:
            if row.get('job_spec',{}).get('kernel_slug') in followup['_refs']:
                row['stage_line']='All published files preserved; full ownTRAIN bias/omission guards failed; no observer rescue or best replacement'
    kinetic=[e for e in entries if e['job'].get('current_protected_kinetic_v30')]
    if kinetic:
        from tools.goal30_followup_dashboard import kinetic_stage
        active_goal_stage=kinetic_stage(kinetic)
    image_kinetic=[e for e in entries if e['job'].get('current_protected_kinetic_image_v30')]
    if image_kinetic:
        from tools.goal30_followup_dashboard import kinetic_image_stage
        active_goal_stage=kinetic_image_stage(image_kinetic)
    current32=goal32_view(entries)
    if current32:
        active_goal_stage=current32['stage'];controller=current32['controller']
        # Historical closed observer rows are not this new point bank's fits.
        local=[]
    return dict(round_id=round_id,related_rounds=linked,rows=rows,local=local,updated_at=now,controller=controller,
                active_goal_stage=active_goal_stage)


def controller_label(value):
    if value.get('dashboard_goal34_repeat_compare_scope'):
        return 'Goal34 paired R3: '+dict(
            monitoring_exact_versions='monitoring exact versions and preserving outputs',
            native_running='running fixed a1/a1.5 circuits; preserving outputs',
            preserving='backing up terminal published files',
            awaiting_registered_repeat_confirmation_review='new native paths verified; paired R3 union review pending',
            cause_review_before_new_attempt='failed exact version preserved; cause review required',
            controller_stopped='local controller needs cause review').get(value.get('phase'),str(value.get('phase','waiting')))
    if value.get('dashboard_goal34_precision_scope'):
        return 'Goal34 native precision: '+dict(
            monitoring_exact_versions='monitoring exact versions and preserving outputs',
            native_running='running full native circuits; preserving outputs',
            preserving='backing up terminal published files',
            awaiting_registered_ownTRAIN_behavioral_review='native bank independently verified; ownTRAIN behavioral review pending',
            cause_review_before_new_attempt='failed exact version preserved; cause review required',
            controller_stopped='local controller needs cause review').get(value.get('phase'),str(value.get('phase','waiting')))

    if value.get('dashboard_goal33_scope'):
        return 'Goal33 Ax: '+dict(monitoring_exact_versions='monitoring exact native trials and preserving outputs',
            scoring_actual_ownTRAIN_J='measuring actual TRAIN J and separate choice constraints',
            awaiting_host_Ax_update='verified observations ready for Ax tell',
            waiting_actual_native_measurements='waiting for the six current native trials',
            native_bank_collection='independently verifying actual native paths').get(value.get('phase'),str(value.get('phase','waiting')))
    phases=dict(waiting_for_existing_stage='Waiting for current simulations, backups and human fits',
        proposing_measured_cv_candidates='Choosing next Wang parameters from measured results',
        preparing_immutable_gpu_sources='Preparing the next fixed-weight circuit experiments',submitting_once='Submitting new candidate circuits',
        monitoring_native_jobs_and_backups='Running full Wang candidates and preserving outputs',
        verifying_full_native_banks_and_fitting_humans='Checking raw spikes and fitting human observations',
        candidate_requires_full_noisy_repeated_confirmation='Promising candidate: full repeated confirmation still required',
        bounded_search_finished_requires_review='Bounded search finished: results need review',stopped_without_retry='Needs review; no retry issued',
        proposing_actual_intrinsic_parameters='Proposing six actual Wang parameters; sensory input fixed',
        monitoring_exact_versions_and_all_backups='Running intrinsic Wang candidates; preserving all files',
        independent_native_verification_and_human_cv='Checking raw spikes and scoring human choice/time/confidence',
        bounded_intrinsic_search_finished='Six-parameter Wang search finished: review required',
        independent_raw_spike_and_input_verification='Verifying actual spikes and frozen sensory inputs',
        converged_internal_human_fit='Fitting human choice, time and confidence locally',
        joint_stage_complete_requires_scientific_review='Wang parameter search finished; human fit needs review')
    phases.update(monitoring_exact_version_and_preserving_every_file='Running locked native confirmation; preserving published files',
        all_published_files_preserved_requires_raw_verification='All published files preserved; raw native replay still needs review')
    phases.update(monitoring_exact_version_and_all_backups='Running paired intrinsic circuits; preserving all published files',
        independent_actual_input_and_spike_verification='Verifying actual paired sensory inputs and native spikes',
        local_all20_subject_and_source_validation='Comparing intrinsic Wang parameters against all20 humans locally',
        no_common_technically_eligible_readout='Circuit controls failed; no human fit score was created',
        paired_intrinsic_human_fit_finished_requires_review='Paired intrinsic human fit finished; scientific review required')
    phases.update(monitoring_frozen_coupling='Matched connector / input-timing experiment; original Wang fixed; preserving exact versions')
    phases.update(fit_ownTRAIN='Fitting human time/confidence report maps on training data',
        independent_TRAIN_review='Independently verifying human-training calculations',
        one_GP_proposal_per_ownTRAIN='Proposing next Wang parameters from verified human-training losses',
        native_proposal_preflight_pending='New Wang parameter proposals prepared; native measurement still required')
    phases.update(reviewed_native_pilot_block_complete='Native block preserved and reviewed; previous local collector error resolved; full Goal remains unmet')
    phases.update(awaiting_prospective_choice_experiment_if_qualified='Nominal bank verified; qualification required before any image or human fitting',monitoring_exact_versions='Checking exact nominal-control versions; no human fitting')
    phases.update(independent_cached_and_complementary_union='Verifying disjoint cached and new full-TRAIN native paths',
        awaiting_full_ownTRAIN_choice_and_matched_reporting='Full-TRAIN native bank verified; choice and matched behavioral reports pending')
    phases.update(full_TRAIN_reviewed_bias_guard_failed='Full TRAIN reviewed: choices closer, horse bias slightly worse; no new time/confidence fitting; protected best retained')
    phases.update(awaiting_preregistered_fair_behavioral_tuning='Recurrence on/off technical bank verified; fair ownTRAIN behavioral tuning and contribution audit still required')
    if value.get('schema')=='finite_class_mix_native_step_controller_v29':
        phases.update(monitoring_exact_versions='Monitoring3native optimizer initial points and preserving all outputs',actual_native_ownTRAIN_choice_screen='Measuring actual native ownTRAIN choice errors',independent_scalar_ownTRAIN_choice_review='Independently verifying original choice guards',awaiting_matched_reporting_for_qualified_points='Choice-qualified native points await matched time/confidence reporting',all_initial_points_failed_original_choice_guards_no_new_reporters='Initial native points failed original choice guards; no reporting rescue or best promotion')
    if value.get('schema')=='finite_six_account_native_image_controller_v30':
        phases.update(monitoring_exact_versions='Monitoring six native image pilots; preserving all published outputs',
            independent_raw_precision_collection='Independently verifying sensory-precision image paths and physical input parameters',
            independent_raw_recurrence_collection='Independently verifying same-input recurrence-OFF image paths',
            awaiting_ownTRAIN_choice_and_matched_observer_fitting='Native image banks verified; matched behavioral fitting and contribution audit pending',
            cause_review_before_immutable_corrective_attempt='Technical failure preserved; demonstrated cause review required before a fresh corrective attempt')
    if value.get('schema')=='finite_complementary_K3_full_TRAIN_controller_v30':
        phases.update(monitoring_exact_versions='Monitoring three complementary K3 full-TRAIN image shards; preserving all outputs',
            independent_raw_spike_parameter_and_input_collection='Independently checking actual complementary spikes, parameters and inputs',
            independent_disjoint_cached_and_new_path_union='Verifying disjoint450cached+810new full-TRAIN paths',
            awaiting_original_ownTRAIN_guards_and_matched_behavioral_comparison='Full420-image native bank verified; original choice guards and matched reports pending')
    if value.get('dashboard_goal32_scope'):
        phases.update(monitoring_exact_versions='Goal32: monitoring exact six-parameter points and preserving every published output',
            native_bank_collection='Goal32: verifying full native R1 inputs, spikes, physical parameters and controls',
            ownTRAIN_native_objective='Goal32: scoring original source_0 TRAIN choices, mean DT/RT and confidence; no held scoring',
            native_bank_verified='Goal32 native point verified; original ownTRAIN objective still required')
    phase=phases.get(value.get('phase'),str(value.get('phase','Unknown phase')))
    if value.get('schema')=='finite_NMDA_full_TRAIN_confirmation_controller_v29' and value.get('phase')=='monitoring_exact_versions':
        phase='Monitoring exact paired K3 full-TRAIN versions and preserving all published files'
    return phase+(' | '+value['part'] if value.get('part') else '')

def gpu_label(row):
    if row.get('status')=='IDLE':return 'Not assigned in this round'
    if not row['job_spec'].get('gpu_required',True):return 'CPU task; no GPU requested'
    gpu=row.get('gpu')
    if not gpu:return 'No authenticated utilization sample'
    devices=gpu.get('gpus',[])
    if not devices:return 'No CUDA/GPU measurement available'
    values='; '.join(f"GPU{r['index']} {r['utilization_percent']}% / {r['memory_used_bytes']/1024**2:.0f} MiB" for r in devices)
    return values+(' (live)' if row['gpu_fresh'] else ' (last recorded, not live)')


def local_label(progress):
    detail=progress.get('phase',str(progress.get('cases_done',progress.get('candidates_done',0)))+' cases')
    for field,label in (('candidate','candidate'),('selected','selected'),('readout_id','readout'),('view','view'),('inner_candidates_done','screened'),('threshold','Conv3 threshold'),('threshold_hz','decision Hz'),('alpha','Ridge alpha'),('grouping','groups'),('family','mapping'),('mode','drive')):
        if field in progress:detail+=' | '+label+' '+str(progress[field])
    if isinstance(progress.get('fold'),int):detail+=f" | fold {progress['fold']+1}/5"
    if isinstance(progress.get('inner_fold'),int):detail+=f" | inner fold {progress['inner_fold']+1}/3"
    if 'outer_folds_total' in progress:detail+=f" | outer folds {progress.get('outer_folds_complete',0)}/{progress['outer_folds_total']}"
    if 'calibrations_total' in progress:detail+=f" | calibrations {progress.get('calibrations_complete',0)}/{progress['calibrations_total']}"
    terminal=progress.get('status') in ('complete','verified','failed','needs_review','review_pending','invalid','stopped','incomplete_or_invalid','incomplete_or_nonconverged')
    if 'remaining_seconds' in progress and not terminal:detail+=f" | {progress.get('remaining_seconds_scope','last recorded budget')} {int(progress['remaining_seconds'])}s left".replace('|  ','| ')
    if 'progress_age_seconds' in progress:detail+=f" | saved {int(progress['progress_age_seconds'])}s ago"
    if progress.get('fit_complete'):detail+=' | fit complete; independent review '+('verified' if progress.get('independent_review_verified') else 'pending')
    if progress.get('full_human_fit_acceptance_met') is False:detail+=' | human fit not accepted'
    return detail

def dashboard_context(value,root=ROOT):
    from tools.research_dashboard import attach_context,artifact_categories
    compare=value.get('goal34_repeat_compare');precision=value.get('goal34_precision')
    goal36=value.get('goal36')
    if not compare and not precision and not goal36:return attach_context(value,root)
    if goal36:
        scoped=[row for row in value['rows'] if row.get('goal36_lane')]
        focus=next((row for row in scoped if row.get('status') in ACTIVE),scoped[0])
        run=focus['job_spec']['run_id']
        kind='Goal36_native_pilot_pending';name=value['active_goal_stage']
    else:
        scope=compare or precision;run=scope['run_id']
        kind='Goal34_paired_R3_choice_confirmation' if compare else 'Goal34_precision_pending'
        name='Goal34 fixed a1/a1.5 paired R3 choice confirmation' if compare else 'Goal34 frozen incumbent / mean-matched sensory variance'
    result=dict(value)
    if compare:
        result.pop('goal33',None);result.pop('goal34_precision',None)
    context=dict(focus_run_id=run,
        fit_report={},fit_report_kind=kind,report_is_previous_stage=False,
        result_directory=None,backup_directory=None,history=[],research_stage=dict(
            name=name,
            visual_status=None if goal36 else 'complete_verified',human_goal_complete=False))
    for row in result['rows']:
        if goal36:
            if not row.get('goal36_lane'):continue
        elif not (repeat_compare_job if compare else precision_job)(row.get('job_spec',{})):
            continue
        context['history'].append(dict(account=row['account'],ref=row['job_spec']['kernel_slug'],
            version=row.get('version'),status=row.get('status')))
        folder=Path(row['state_directory'])
        if not goal36 or row['job_spec']['run_id']==run:
            context['backup_directory']=str(folder)
        inv=_small_json(folder/'artifact_inventory'/(row.get('job',row['job_spec']['job'])+'.json'))
        if inv.get('ref')!=row['job_spec']['kernel_slug'] or inv.get('version_number')!=row.get('version'):continue
        row['artifact_details']=dict(bytes=inv.get('downloaded_bytes',0),
            verified_files=sum(f.get('backup_status') in ('downloaded','verified') for f in inv.get('files',[])),
            log_retained=bool(inv.get('live_log_backup',{}).get('manifest_path')),
            errors=[safe_message(str(e)) for e in inv.get('errors',[])][:2],
            categories=artifact_categories(inv.get('files',[])))
    result['context']=context;return result


def render(value,plain=False):
    if plain:
        print(f"\nITERATIVE HUMAN FIT | {value['round_id']} | {value['updated_at']:%H:%M:%S UTC}")
        print('Pooled 20 subjects/task; internal validation; no independent final test')
        if len(value.get('related_rounds',[]))>1:print('Linked phases: '+', '.join(value['related_rounds']))
        if value.get('active_goal_stage'):print('CURRENT GOAL: '+value['active_goal_stage'])
        if value.get('controller'):print('CONTROLLER: '+controller_label(value['controller']))
        for row in value['rows']:
            backup=row.get('backup',{});version='v'+str(row['version']) if row.get('version') else '—';print(f"\n{row['account']} | {row['role']} | {version} | {row['status']}\n  {row['stage_line']}\n  {gpu_label(row)}")
            print(f"  Backup {backup.get('downloaded_files',0)}/{backup.get('available_files',0)} published files | {row.get('url','')}")
        for p in value['local']:print(f"LOCAL {p['task']} | {p['stage']} | {p['status']} | {local_label(p)}")
        return
    from rich.console import Console
    from tools.research_dashboard import build_dashboard,attach_context
    console=Console(highlight=False,safe_box=True)
    console.print(build_dashboard(dashboard_context(value,ROOT),width=console.width,height=max(console.height,36),overview=True))

def loop(round_id,args,root=ROOT):
    memory=SnapshotMemory()
    def fetch():
        current=latest_round(root) if getattr(args,'follow_latest_research',False) else round_id
        value=snapshot(current,root,memory,jobs_path=getattr(args,'jobs',None),state_path=getattr(args,'state',None))
        from tools.kaggle_account_quota import snapshot as quota_snapshot
        value['account_quotas']=quota_snapshot(Path(root).parent/'work/dashboard_live_20261031/account_gpu_quotas.json')
        if getattr(args,'html_snapshot',None):
            from tools.export_research_dashboard import export_html
            export_html(dashboard_context(value,root),args.html_snapshot,
                        refresh_seconds=None if args.once else args.interval)
        return value
    if not args.plain and not args.once:
        try:
            from tools.research_dashboard import live_loop,attach_context
            return live_loop(lambda:dashboard_context(fetch(),root),args,root)
        except ImportError:pass
    while True:
        started=time.monotonic();value=fetch()
        try:render(value,args.plain)
        except ImportError:render(value,True)
        if args.once:return 0
        time.sleep(max(0,args.interval-(time.monotonic()-started)))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id');p.add_argument('--once',action='store_true');p.add_argument('--plain',action='store_true');p.add_argument('--interval',type=float,default=30)
    p.add_argument('--html-snapshot',type=Path,help='Refresh a local browser copy of the terminal snapshot')
    a=p.parse_args();raise SystemExit(loop(a.round_id or latest_round(),a))
