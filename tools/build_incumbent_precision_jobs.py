"""Prepare four narrow same-incumbent variance pilots; never submit here."""
from pathlib import Path
from copy import deepcopy
from datetime import datetime,timezone
import argparse,ast,base64,hashlib,json,lzma,os,shutil,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.score_goal33_native_point import read,bind,bound
from tools.kaggle_parallel_vision import write_json
from tools.build_nmda_charge_image_jobs import BOOT as ORIGINAL_BOOT
from tools.incumbent_precision_sources import verify
from bridge.class_shared_coupling_capsule import ClassSharedEvidenceCapsule,mapping_identity
from behavioral.research.class_shared_coupling_plan import key as coupling_key
from behavioral.research.incumbent_precision_plan import make_plan,BACKEND
from behavioral.research.incumbent_precision_contract import SOURCE_CONTRACT
from decision.protected_kinetic_validation import load_index
WORK=ROOT.parent/'work';BASE=WORK/'pooled_human_fit_20261105_v34'
BOOT=ORIGINAL_BOOT.replace('behavioral.research.nmda_charge_image_gpu','behavioral.research.incumbent_precision_gpu').replace(
    'validation_evidence/nmda_charge','validation_evidence/protected_kinetics')


def current_anchor(reg,oldjob,task):
    score=bound(reg['tasks'][task]['parent_measurement']);bank=bound(score['native_bank'])
    manifest=bound(bank['jobs_manifest'])
    # The qualified measured candidate determines the source notebook; never
    # choose an image or head using an unreviewed held behavioral score.
    candidate=next(c for c in bank['candidates'] if c['parameter_key']==score['parameter_key'])
    origin=next(j for j in manifest['jobs'] if j['job']==candidate['job'])
    entry=next(e for e in bank['jobs'] if e['job']==origin['job']);inv=bound(entry['inventory'])
    if not inv['backup_complete']:raise ValueError('Current effective-input anchor must be preserved')
    batch=next(b for b in origin['native_plan']['batches'] if b['phase'].endswith('actual_native_R1') or
               b['phase'] in ('six_intrinsic_full_noisy_actual_R1','six_intrinsic_actual_native_R1')) if task=='4class' else origin['native_plan']['batches'][6]
    if any('control' in i for i in batch['items'] if i is not None):raise ValueError('Actual image anchor required')
    name=f"human_outputs/batches/batch_{batch['index']:04d}/activity.npz"
    item=next(f for f in inv['files'] if f['name']==name)
    spec=dict(relative_path='validation_evidence/incumbent_precision/'+task+'_current.npz',
        sha256=item['sha256'],ref=origin['kernel_slug'],version=1,batch=batch['index'])
    if bind(item['local_path'])['sha256']!=spec['sha256']:raise ValueError('Current image anchor bytes changed')
    return spec,deepcopy(batch),Path(item['local_path'])


def build(registration,physics,quota,stamp,check_only=False):
    cpu,tick=time.process_time(),time.monotonic();reg=read(registration);q=read(quota);verify(ROOT)
    for n,h in reg['source_sha256'].items():
        if bind(ROOT/n)['sha256']!=h:raise ValueError('Registered source differs')
    phys=read(Path(physics)/'report.json');index=read(Path(physics)/'index.json')
    if not phys['passed'] or phys['registration']!=bind(registration):raise ValueError('Exact new physical CPU proof required')
    for k in (3,4):load_index(physics,k)
    old=bound(reg['source_templates']);prepared=[]
    for task,spec in reg['tasks'].items():
        parent=next(j for j in old['jobs'] if j['tasks']==[task] and j['Ax_trial_index']==5)
        if bind(parent['bundle_path'])['sha256']!=parent['bundle_sha256']:raise ValueError('Parent source changed')
        with zipfile.ZipFile(parent['bundle_path']) as z:
            sm=json.loads(z.read('source_manifest.json'))
            if set(z.namelist())!=set(sm['files'])|{'source_manifest.json'}:raise ValueError('Foreign source member')
            if any(sm.get(n) for n in ('contains_human_data','human_outcomes_included','contains_vision_weights','human_response_targets_included','raw_human_records_included')):
                raise ValueError('Forbidden raw data in parent source')
            cap=json.loads(z.read('class_shared_evidence/manifest.json'));cap['parameters']=spec['frozen_input_parameters']
            cap['mapping_sha256']=mapping_identity(cap);literal=(json.dumps(cap,indent=2)+'\n').encode()
            anchor,anchor_batch,path=current_anchor(reg,parent,task)
            overrides={n:ROOT/n for n in SOURCE_CONTRACT}
            overrides['tools/incumbent_precision_sources.py']=ROOT/'tools/incumbent_precision_sources.py'
            overrides[anchor['relative_path']]=path
            for p in Path(physics).rglob('*'):
                if p.is_file():overrides['validation_evidence/protected_kinetics/'+p.relative_to(physics).as_posix()]=p
            files={n:h for n,h in sm['files'].items() if not n.startswith(('wheelhouse/','validation_evidence/protected_kinetics/'))}
            files.update({n:bind(p)['sha256'] for n,p in overrides.items()})
            files['class_shared_evidence/manifest.json']=hashlib.sha256(literal).hexdigest()
            for n in files:
                if n.startswith('/') or any(t in ('..','.') for t in n.split('/')):raise ValueError('Unsafe source member')
            size=sum(len(literal) if n=='class_shared_evidence/manifest.json' else overrides[n].stat().st_size if n in overrides else z.getinfo(n).file_size for n in files)
        for account in spec['accounts']:
            v=q[account];age=(datetime.now(timezone.utc)-datetime.fromisoformat(v['checked_at'])).total_seconds()
            if v['status']!='available' or not 0<=age<600 or v['remaining_hours']<=1.:raise ValueError('Fresh real quota/ready account required')
        prepared.append(dict(task=task,parent=parent,files=files,overrides=overrides,literal=literal,
            cap=cap,anchor=anchor,anchor_batch=anchor_batch,payload_bytes=size))
    storage=dict(source_archives_and_portable_upper_bound=2*sum(x['payload_bytes'] for x in prepared),
        output_upper_bound=(2*34+2*43)*4*1024**2,save_reserve_bytes=512*1024**2,metadata_allowance=8*1024**2)
    storage['required_bytes']=sum(storage.values());storage['free_bytes']=shutil.disk_usage(WORK).free
    if storage['free_bytes']<storage['required_bytes']:raise OSError('Complete outputs/sources and512MiB reserve do not fit')
    if check_only:return dict(status='storage_and_source_preflight_only',storage=storage)
    run='goal34-incumbent-precision-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=WORK/'kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Fresh immutable source preparation required')
    target.mkdir(parents=True);work.mkdir();jobs=[];designs={}
    write_json(work/'preparation_started.json',dict(registration=bind(registration),storage=storage,status='preparing_not_submitted'))
    for x in prepared:
        task=x['task'];parent=x['parent'];portable=work/'source_portable'/task;portable.mkdir(parents=True)
        bundle=target/(task+'-source.zip')
        with zipfile.ZipFile(parent['bundle_path']) as oldzip,zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as out:
            for n,h in sorted(x['files'].items()):
                dest=portable/n;dest.parent.mkdir(parents=True,exist_ok=True)
                if n=='class_shared_evidence/manifest.json':dest.write_bytes(x['literal'])
                elif n in x['overrides']:shutil.copyfile(x['overrides'][n],dest)
                else:
                    with oldzip.open(n) as src,dest.open('xb') as dst:shutil.copyfileobj(src,dst,1024**2)
                if bind(dest)['sha256']!=h:raise ValueError('Full source member differs')
                out.write(dest,n)
            sm=dict(schema='explicit_frozen_incumbent_precision_capsule_v34',files=x['files'],
                contains_human_data=False,human_outcomes_included=False,contains_vision_weights=False,
                human_response_targets_included=False,raw_human_records_included=False,
                contains_human_TRAIN_learned_class_transfer=True,connector_weights_frozen=True,
                sensory_shot_variance_intervention=True,retained_parent_bundle_sha256=parent['bundle_sha256'])
            literal=json.dumps(sm,sort_keys=True,separators=(',',':')).encode();out.writestr('source_manifest.json',literal)
            (portable/'source_manifest.json').write_bytes(literal)
        capfile=portable/'class_shared_evidence/manifest.json'
        capsule=ClassSharedEvidenceCapsule(capfile.parent,bind(capfile)['sha256'],task,parent['expected_checkpoint_sha256'][task])
        base_design=deepcopy(parent['class_shared_coupling_design']);base_design.update(
            parameters=capsule.settings,parameter_key=coupling_key(capsule),method='frozen_prior_qualified_incumbent')
        base_design['parent_anchor_batch']['setting']['circuit']=x['cap']['parent']['circuit']
        for account,a in zip(reg['tasks'][task]['accounts'],reg['amplitudes']):
            name=f"wang-g34p-{task[0]}c-a{str(a).replace('.','p')}";directory=target/name;directory.mkdir()
            anchor=dict(x['anchor']);anchor_spec=dict(batch=x['anchor_batch'],mapping_sha256=x['cap']['mapping_sha256'])
            spec=dict(base_design=base_design,amplitude=a,current_anchor=anchor_spec);plan=make_plan(capsule,task,spec)
            job=deepcopy(parent)
            for n in list(job):
                if n.startswith('Ax_') or n in ('notebook_sha256','Ax_requests'):job.pop(n,None)
            digest=bind(bundle)['sha256'];profile='personal' if account=='yasharrshahir' else account
            job.update(job=name,account=account,profile=profile,directory=str(directory),run_id=run,
                kernel_slug=account+'/'+name+'-'+stamp,bundle_path=str(bundle),bundle_sha256=digest,
                bundle_input=dict(ref=account+'/g34-prec-src-'+digest[:12],file_name='goal34_precision_source.bin',sha256=digest,is_private=True,version=1),
                stage='research_goal34_incumbent_sensory_precision',family='Frozen incumbent connector, mean-matched native sensory event variance',
                circuit_variant='fixed_incumbent_mean_matched_precision_v34',native_execution=BACKEND,
                class_shared_coupling_v33=False,incumbent_precision_v34=True,connector_weights_changed=False,
                recurrent_fitting=False,coupling_fitting=True,snn_training=False,human_data_uploaded=False,
                changed_parameters=['sensory_event_scale','compensating_sensory_rate_gain'],native_plan=plan,
                incumbent_precision_design=spec,precision_input_anchor=anchor,
                evidence_origin_manifest=str(capfile),evidence_origin_manifest_sha256=bind(capfile)['sha256'],
                evidence_capsule=dict(relative_directory='class_shared_evidence',manifest_sha256=bind(capfile)['sha256']),
                synaptic_CPU_reference=dict(relative_directory='validation_evidence/protected_kinetics',manifest_sha256=bind(Path(physics)/'report.json')['sha256']),
                CPU_portable_index_sha256=bind(Path(physics)/'index.json')['sha256'],
                required_GPU_workers=2,gpu_required=True,requested_machine_shape='NvidiaTeslaT4',
                expected_version_number=1,wall_seconds=43200,software_notebook_cap_seconds=None,
                software_gpu_account_cap_seconds=None,no_automatic_retry=False,no_automatic_next_stage=True,
                human_supervised_connector=True,human_fitting=False,new_native_image_paths=180*int(task[0]))
            job['expected_input_versions']={job['bundle_input']['ref'].split('/')[1]:dict(owner=account,version=1)}
            literal=base64.b64encode(lzma.compress(json.dumps(job,sort_keys=True,separators=(',',':')).encode())).decode()
            body=BOOT.replace('JOB_LITERAL',repr(literal));ast.parse(body)
            nb=directory/'native_images.ipynb';write_json(nb,dict(nbformat=4,nbformat_minor=5,
                metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),
                cells=[dict(cell_type='markdown',metadata={},source='# Fixed-incumbent native sensory-variance control\nPrivate, full2000-neuron Wang; raw nonnegative frozen class evidence. R1 pilot, no human-fit acceptance.'),dict(cell_type='code',metadata={},source=body,execution_count=None,outputs=[])]))
            job['notebook_sha256']=bind(nb)['sha256']
            meta=read(Path(parent['directory'])/'kernel-metadata.json');meta.update(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],
                code_file=nb.name,is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
                dataset_sources=[job['bundle_input']['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4')
            write_json(directory/'kernel-metadata.json',meta);write_json(directory/'job-spec.json',job)
            jobs.append(job);designs[name]=spec
    designpath=work/'native_measurement_design.json'
    write_json(designpath,dict(schema='registered_incumbent_precision_native_measurements_v34',registration=bind(registration),jobs=designs,
        original_costs=bound(reg['trigger'])['original_costs'],raw_human_upload=False,human_fit_accepted=False,goal_complete=False))
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id='20261031t201300z',
        stage=jobs[0]['stage'],native_measurement_design=bind(designpath),jobs=jobs))
    state=work/'deployment.json';write_json(state,dict(schema='parallel_vision_deployment_v1',run_id=run,jobs_manifest=str(manifest),jobs={}))
    result=dict(status='prepared_not_submitted',run_id=run,jobs_manifest=bind(manifest),state=str(state),native_design=bind(designpath),
        registration=bind(registration),storage=storage,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        input_weight_backup_root=WORK/'kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights',
        new_native_paths=sum(j['new_native_image_paths'] for j in jobs),new_native_jobs=0,human_fit_accepted=False,goal_complete=False)
    result['input_weight_backup_root']=str(result['input_weight_backup_root']);write_json(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('registration','physics','quota'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--stamp',required=True);p.add_argument('--check-only',action='store_true');a=p.parse_args()
    print(json.dumps(build(a.registration,a.physics,a.quota,a.stamp,a.check_only)))
