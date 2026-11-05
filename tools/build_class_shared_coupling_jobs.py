"""Six complete thin private native capsules; prepare only, never submit.

Original BOOT excludes wheelhouse extraction and installs pinned Brian from
pip. Omit only those unused wheels in NEW archives; keep every old archive.
All numerical code, frozen features, weights and CPU/native fixtures remain.
"""
import ast,base64,hashlib,json,lzma,os,re,shutil,sys,time,zipfile
from pathlib import Path
from copy import deepcopy
from contextlib import ExitStack
from datetime import datetime,timezone
import argparse
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.score_goal33_native_point import read,bind,bound
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.build_goal32_native_jobs import ACCOUNTS
from tools.build_nmda_charge_image_jobs import BOOT as ORIGINAL_BOOT
from behavioral.research.class_shared_coupling_objective import registration_inputs
from behavioral.research.class_shared_coupling_plan import load_capsule,make_plan,BACKEND
from bridge.class_shared_coupling_capsule import mapping_identity
WORK=ROOT.parent/'work'
SAVE_RESERVE=512*1024**2
BOOT=ORIGINAL_BOOT.replace('behavioral.research.nmda_charge_image_gpu','behavioral.research.class_shared_coupling_gpu').replace(
    'validation_evidence/nmda_charge','validation_evidence/protected_kinetics')


def payload_spec(parent,template,parameters,weights,parent_fixture):
    m=deepcopy(template);m['parameters']=parameters;m['mapping_sha256']=mapping_identity(m)
    overrides={n:ROOT/n for n in bound(parent['objective'])['source_sha256']}
    overrides['class_shared_evidence/operator_weights.npz']=Path(weights)
    overrides[parent_fixture['relative_path']]=Path(parent_fixture['local_path'])
    if bind(parent_fixture['local_path'])['sha256']!=parent_fixture['sha256']:
        raise ValueError('Fixed-parent raster/input fixture changed')
    with zipfile.ZipFile(parent['job']['bundle_path']) as z:
        old=json.loads(z.read('source_manifest.json'))
        if (set(z.namelist())!=set(old['files'])|{'source_manifest.json'}
                or any(old.get(n,False) for n in ('contains_human_data','human_outcomes_included','contains_vision_weights',
                    'human_response_targets_included','raw_human_records_included'))):
            raise ValueError('Original private source inventory/privacy changed')
        final={n:d for n,d in old['files'].items() if not n.startswith('wheelhouse/')}
        final.update({n:bind(p)['sha256'] for n,p in overrides.items()})
        encoded=json.dumps(m,indent=2,ensure_ascii=False,allow_nan=False).encode()+b'\n'
        final['class_shared_evidence/manifest.json']=hashlib.sha256(encoded).hexdigest()
        total=sum((len(encoded) if n=='class_shared_evidence/manifest.json' else
            overrides[n].stat().st_size if n in overrides else z.getinfo(n).file_size) for n in final)
        omitted={n:d for n,d in old['files'].items() if n.startswith('wheelhouse/')}
        omitted_bytes=sum(z.getinfo(n).file_size for n in omitted)
    return dict(manifest=m,encoded=encoded,files=final,overrides=overrides,old=old,
        payload_bytes=total,omitted_wheels=omitted,omitted_wheel_bytes=omitted_bytes)


def materialize(parent,spec,portable,bundle):
    portable.mkdir(parents=True,exist_ok=False)
    def link(source,target):
        source=Path(source).resolve();target=target.resolve()
        if not target.is_relative_to(portable.resolve()):raise ValueError('Payload escaped new source root')
        target.parent.mkdir(parents=True,exist_ok=True)
        if source.suffix=='.py':shutil.copyfile(source,target)  # never alias mutable repository code
        else:
            try:os.link(source,target)
            except OSError:shutil.copyfile(source,target)
    with zipfile.ZipFile(parent['bundle_path']) as old,zipfile.ZipFile(bundle,'x',zipfile.ZIP_STORED) as out:
        for name,digest in sorted(spec['files'].items()):
            dest=(portable/name).resolve()
            if not dest.is_relative_to(portable.resolve()):raise ValueError('Unsafe source member')
            dest.parent.mkdir(parents=True,exist_ok=True)
            if name=='class_shared_evidence/manifest.json':dest.write_bytes(spec['encoded'])
            elif name in spec['overrides']:link(spec['overrides'][name],dest)
            else:
                with old.open(name) as src,dest.open('xb') as target:shutil.copyfileobj(src,target,1024*1024)
            if bind(dest)['sha256']!=digest:raise ValueError('Assembled source bytes differ')
            info=zipfile.ZipInfo(name,(1980,1,1,0,0,0));info.create_system=3;info.external_attr=0o600<<16
            with dest.open('rb') as src,out.open(info,'w') as target:shutil.copyfileobj(src,target,1024*1024)
        sm=dict(schema='complete_thin_shared_coupling_source_v33',files=spec['files'],
            retained_parent_bundle_sha256=parent['bundle_sha256'],omitted_unused_wheelhouse=spec['omitted_wheels'],
            omitted_unused_wheel_bytes=spec['omitted_wheel_bytes'],original_complete_source_retained=True,
            BOOT_does_not_extract_or_install_wheelhouse=True,pinned_Brian_install_command_unchanged=True,
            contains_human_data=False,human_outcomes_included=False,human_response_targets_included=False,
            raw_human_records_included=False,contains_vision_weights=False,
            contains_human_TRAIN_learned_class_transfer=True,fixed_parent_SNN_and_head=True,
            connector_weights_changed=True,actual_training_scope_declared_per_input=True)
        encoded=json.dumps(sm,sort_keys=True,separators=(',',':')).encode();out.writestr('source_manifest.json',encoded)
        (portable/'source_manifest.json').write_bytes(encoded)
    return bind(bundle)


def build(stamp,initial_jobs,requests,request_review,optimizer_registration,output_registration,quota,check_only=False):
    cpu,tick=time.process_time(),time.monotonic()
    if not re.fullmatch(r'\d{8}t\d{6}z',stamp):raise ValueError('Fresh canonical UTC stamp required')
    req=read(requests);review=read(request_review);oreg=read(optimizer_registration);reg=read(output_registration)
    if (review['status'] not in ('verified_six_pending_initial_native_requests_no_fantasy_results',
                                'verified_six_pending_adaptive_native_requests_no_fantasy_results')
            or review['requests']!=bind(requests) or req['registration']!=bind(output_registration)
            or oreg['pending_requests']!=bind(requests) or oreg['independent_exact_SDK_request_review']!=bind(request_review)):
        raise ValueError('Exact independently reviewed existing Ax requests required')
    for n,digest in oreg['source_sha256'].items():
        if bind(ROOT/n)['sha256']!=digest:raise ValueError('Registered Ax source changed')
    if ('wheelhouse/' not in ORIGINAL_BOOT or "if not name.startswith('wheelhouse/')" not in ORIGINAL_BOOT
            or "'brian2==2.10.1','brian2cuda==1.0b1'" not in ORIGINAL_BOOT):
        raise ValueError('Unused-wheel omission is no longer justified by actual BOOT')
    initial=read(initial_jobs);initial_work=WORK/'kaggle_parallel_vision'/initial['run_id']
    prep=read(initial_work/'preparation.json');quotas=read(quota);prepared=[]
    for task,data in req['tasks'].items():
        registration_inputs(output_registration,task)
        template=bound(reg['families'][task]['template_manifest'])
        state=bound(data['state_snapshot']);pending=[r for r in state['records'] if r['status']=='pending']
        measured=[r for r in state['records'] if r['status'] in ('valid','measured_infeasible')]
        if (pending!=data['candidates'] or len(pending)!=3 or len(state['records'])!=len(measured)+3
                or len(measured)!=review['tasks'][task].get('actual_observed_points',1)):
            raise ValueError('Do not duplicate/replace pending native requests')
        # The separately bound identity plan fixes all original image/physical anchors.
        runtime=bound(oreg['input_runtime_proof']);identity_plans=bound(runtime['preparation'])
        identity_design=bound(identity_plans['tasks'][task]['design'])
        source=Path(reg['families'][task]['template_manifest']['path']).parent
        weights=source/'operator_weights.npz'
        for (account,profile),candidate in zip(ACCOUNTS[task],pending):
            parent=next(j for j in initial['jobs'] if j['account']==account and j['tasks']==[task])
            q=quotas[account];age=(datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds()
            if q['status']!='available' or q['profile']!=profile or not 0<=age<600 or q['remaining_hours']<=0:
                raise ValueError('Fresh available real quota required')
            if bind(parent['bundle_path'])['sha256']!=parent['bundle_sha256']:raise ValueError('Preserved complete parent source changed')
            anchor=dict(reg['families'][task]['parent_anchor'],local_path=reg['families'][task]['parent_fixture']['path'])
            payload=payload_spec(dict(job=parent,objective=bind(output_registration)),template,candidate['parameters'],weights,anchor)
            if payload['manifest']['mapping_sha256']!=candidate['effective_mapping_sha256']:
                raise ValueError('Requested effective mapping differs')
            prepared.append(dict(task=task,account=account,profile=profile,candidate=candidate,parent=parent,
                spec=payload,design=deepcopy(identity_design),identity_sha256=data['identity_sha256']))
    forecasts=sum(x['spec']['payload_bytes']+256*1024 for x in prepared)
    output_bytes=sum((33 if x['task']=='3class' else 42)+8 for x in prepared)*4*1024**2
    storage=dict(six_complete_thin_archives_upper_bound=forecasts,portable_fallback_upper_bound=forecasts,
        all_future_outputs_forecast_bytes=output_bytes,save_reserve_bytes=SAVE_RESERVE,metadata_allowance_bytes=8*1024**2)
    storage['required_bytes']=sum(storage.values())
    if shutil.disk_usage(WORK).free<storage['required_bytes']:raise OSError('Full outputs, complete source copies and reserve must fit')
    if check_only:return dict(status='thin_native_preparation_preflight_only',storage=storage,new_jobs_prepared=0)
    run='goal33-coupling-native-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=WORK/'kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Fresh immutable preparation required')
    intent_paths=[WORK/'goal33_coupling_preparation_intents'/(x['candidate']['evaluation_key']+'.json') for x in prepared]
    with ExitStack() as locks:
        for p in sorted(intent_paths):locks.enter_context(state_lock(p))
        if any(p.exists() for p in intent_paths):raise FileExistsError('A pending native request already has a preparation; reconcile')
        for p in intent_paths:write_json(p,dict(status='preparing_not_submitted',run_id=run,requests=bind(requests)))
    target.mkdir(parents=True);work.mkdir(parents=True);jobs=[];designs={}
    write_json(work/'preparation_started.json',dict(storage=storage,requests=bind(requests),status='preparing_not_submitted'))
    for item in prepared:
        task=item['task'];request=item['candidate'];name=f"wang-g33c-{task[0]}c-t{request['trial_index']}"
        directory=target/name;directory.mkdir();portable=work/'source_portable'/name;bundle=target/(name+'-source.zip')
        b=materialize(item['parent'],item['spec'],portable,bundle)
        capfile=portable/'class_shared_evidence/manifest.json';cap=load_capsule(capfile.parent,bind(capfile)['sha256'],task,item['parent']['expected_checkpoint_sha256'][task])
        spec=item['design'];spec.update(parameters=request['parameters'],parameter_key=request['parameter_key'],method=request['method'])
        plan=make_plan(cap,task,spec)
        if len(plan['batches'])!=(33 if task=='3class' else 42):
            raise ValueError('Actual batch count exceeds the registered storage forecast')
        job=deepcopy(item['parent'])
        for n in list(job):
            if n.startswith(('current_','GP_')) or n in ('notebook_sha256','joint_intrinsic_design'):job.pop(n,None)
        job.update(job=name,account=item['account'],profile=item['profile'],directory=str(directory),run_id=run,
            kernel_slug=item['account']+'/'+name+'-'+stamp,stage='research_goal33_class_shared_coupling_actual_native',
            family='Human-TRAIN class-shared input transfer; frozen SNN/head and best intrinsic Wang',
            operation='actual_native_measurement_for_three_dimensional_Ax_request',bundle_path=b['path'],bundle_sha256=b['sha256'],
            bundle_input=dict(ref=item['account']+'/g33-cpl-src-'+b['sha256'][:12],file_name='goal33_coupling_source.bin',sha256=b['sha256'],is_private=True,version=1),
            class_shared_coupling_v33=True,coupling_fitting=True,recurrent_fitting=False,
            circuit_variant='class_shared_transfer_fixed_intrinsic_v33',changed_parameters=[],
            input_transfer_parameters=request['parameters'],snn_training=False,human_fitting=False,human_data_uploaded=False,
            human_supervised_connector=True,connector_weights_changed=True,native_execution=BACKEND,native_plan=plan,
            native_seed=2026110201,class_shared_coupling_design=spec,parent_anchor=reg['families'][task]['parent_anchor'],
            native_control_paths=80,native_anchor_paths=40,new_native_image_paths=180*int(task[0]),
            objective_registration_sha256=bind(output_registration)['sha256'],evidence_origin_manifest=str(capfile),
            evidence_capsule=dict(relative_directory='class_shared_evidence',manifest_sha256=bind(capfile)['sha256']),
            Ax_trial_index=request['trial_index'],Ax_evaluation_key=request['evaluation_key'],Ax_identity_sha256=item['identity_sha256'],
            Ax_requests=bind(requests),gpu_required=True,required_GPU_workers=2,requested_machine_shape='NvidiaTeslaT4',
            wall_seconds=43200,software_notebook_cap_seconds=None,no_automatic_retry=False,no_automatic_next_stage=True,expected_version_number=1)
        job['expected_input_versions']={job['bundle_input']['ref'].split('/')[1]:dict(owner=item['account'],version=1)}
        encoded=base64.b64encode(lzma.compress(json.dumps(job,sort_keys=True,separators=(',',':')).encode())).decode()
        body=BOOT.replace('JOB_LITERAL',repr(encoded));ast.parse(body)
        nb=directory/'native_images.ipynb';write_json(nb,dict(nbformat=4,nbformat_minor=5,
            metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),
            cells=[dict(cell_type='markdown',metadata={},source='# Full native Wang shared-input transfer\nPrivate, human-TRAIN learned class-shared weights. Frozen SNN/head and intrinsic circuit. R1 pilot, not accepted human fit.'),dict(cell_type='code',metadata={},source=body,execution_count=None,outputs=[])]))
        job['notebook_sha256']=bind(nb)['sha256']
        meta=read(Path(item['parent']['directory'])/'kernel-metadata.json')
        meta.update(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=nb.name,is_private=True,
            enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[job['bundle_input']['ref']],
            kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4')
        write_json(directory/'kernel-metadata.json',meta);write_json(directory/'job-spec.json',job)
        jobs.append(job);designs[name]=spec
    design_path=work/'native_measurement_design.json'
    design=dict(schema='registered_class_shared_coupling_native_measurements_v33',status='prepared_not_submitted',run_id=run,
        jobs=designs,bindings=dict(objective_registration=bind(output_registration),Ax_analysis_registration=bind(output_registration),
            optimizer_registration=bind(optimizer_registration),Ax_requests=bind(requests),Ax_request_review=bind(request_review),quota=bind(quota)),
        Ax_requests=bind(requests),reference_bank=reg['reference_bank'],planned_new_native_paths=3780,
        source_sha256=reg['source_sha256'],raw_human_upload=False,new_SNN_training=False,human_fit_accepted=False,goal_complete=False)
    write_json(design_path,design);manifest=target/'jobs_manifest.json'
    write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id='20261031t201300z',
        stage=jobs[0]['stage'],native_measurement_design=bind(design_path),jobs=jobs))
    state=work/'deployment.json';write_json(state,dict(schema='parallel_vision_deployment_v1',run_id=run,jobs_manifest=str(manifest),
        status='prepared_not_submitted',jobs={j['job']:dict(ref=j['kernel_slug'],account=j['account'],profile=j['profile'],status='PREPARED_NOT_SUBMITTED',version_number=None) for j in jobs}))
    result=dict(status='prepared_not_submitted',run_id=run,jobs_manifest=bind(manifest),state=str(state),native_design=bind(design_path),
        storage=storage,input_weight_backup_root=prep['input_weight_backup_root'],reference_bank=reg['reference_bank'],
        requests=bind(requests),new_native_jobs=0,prepared_jobs=6,all_old_source_archives_preserved=True,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,human_fit_accepted=False,goal_complete=False)
    write_json(work/'preparation.json',result)
    for p in intent_paths:write_json(p,dict(status='prepared_not_submitted',run_id=run,requests=bind(requests),jobs_manifest=bind(manifest),new_native_jobs=0))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True)
    for n in ('initial-jobs','requests','request-review','optimizer-registration','objective-registration','quota'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--check-only',action='store_true');a=p.parse_args()
    r=build(a.stamp,a.initial_jobs,a.requests,a.request_review,a.optimizer_registration,a.objective_registration,a.quota,a.check_only)
    print(json.dumps({n:r[n] for n in ('status','storage')}))
