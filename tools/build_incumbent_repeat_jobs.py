"""Storage-gated immutable K4t5 repeat1/2 preparation; never upload or submit.

The forecast uses every canonical member's UNCOMPRESSED bytes, a second copy
for the portable tree, both future output banks, and the still-live precision
wave's entire output reserve. Check-only creates no directories or capsules.
"""
from pathlib import Path
from copy import deepcopy
from datetime import datetime,timezone
import argparse,ast,base64,hashlib,json,lzma,shutil,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json
from tools.preflight_incumbent_repeat_jobs import read,bind,bound,require
from tools.build_nmda_charge_image_jobs import BOOT as ORIGINAL_BOOT
from tools.incumbent_repeat_sources import verify
from behavioral.research.incumbent_repeat_contract import SOURCE_CONTRACT
from behavioral.research.incumbent_repeat_plan import load_capsule,make_plan,BACKEND
from decision.protected_kinetic_validation import load_index
WORK=ROOT.parent/'work'
LIVE_PRECISION_OUTPUT_BYTES=645922816
NEW_REPEAT_OUTPUT_BYTES=2*43*4*1024**2
SAVE_RESERVE_BYTES=512*1024**2
REQUIRED_SOURCES=tuple(dict.fromkeys((*SOURCE_CONTRACT,'tools/build_incumbent_repeat_jobs.py',
    'tools/preflight_incumbent_repeat_jobs.py','tools/preflight_incumbent_precision_jobs.py',
    'tools/review_K4_reference_repeat_equivalence.py','tools/collect_current_noisy_r10.py',
    'behavioral/research/current_repeat_validation.py','bridge/frozen_case_capsule.py')))
BOOT=ORIGINAL_BOOT.replace('behavioral.research.nmda_charge_image_gpu','behavioral.research.incumbent_repeat_gpu').replace(
    'validation_evidence/nmda_charge','validation_evidence/protected_kinetics')


def remaining_precision_reservation(spec):
    manifest=bound(spec['jobs_manifest']);state=read(spec['state_path']);controller=read(spec['controller_path'])
    require(len(manifest['jobs'])==4 and all(j.get('incumbent_precision_v34') is True for j in manifest['jobs'])
        and manifest['run_id']==state['run_id'],'Exact four-job live precision reservation required')
    if controller.get('status')!='native_bank_verified':return LIVE_PRECISION_OUTPUT_BYTES
    bank_spec=controller.get('verified_bank',controller.get('native_bank'))
    if not isinstance(bank_spec,dict):return LIVE_PRECISION_OUTPUT_BYTES
    bank=bound(bank_spec)
    if bank.get('status')!='verified' or bank.get('jobs_manifest')!=spec['jobs_manifest']:return LIVE_PRECISION_OUTPUT_BYTES
    for job in manifest['jobs']:
        saved=state['jobs'].get(job['job'],{})
        if (saved.get('status')!='COMPLETE' or saved.get('ref')!=job['kernel_slug'] or saved.get('version_number')!=1):
            return LIVE_PRECISION_OUTPUT_BYTES
        inv=read(Path(spec['state_path']).parent/'artifact_inventory'/(job['job']+'.json'))
        if (inv.get('backup_complete') is not True or inv.get('ref')!=job['kernel_slug']
                or inv.get('version_number')!=1 or any(f.get('backup_status') not in ('downloaded','verified') for f in inv['files'])):
            return LIVE_PRECISION_OUTPUT_BYTES
    return 0


def forecast(payload_bytes,free_bytes,live_bytes):
    require(type(payload_bytes) is int and payload_bytes>0 and type(free_bytes) is int and free_bytes>=0
        and live_bytes in (0,LIVE_PRECISION_OUTPUT_BYTES),'Explicit complete canonical payload/free/live bytes required')
    items=dict(canonical_uncompressed_payload_bytes=payload_bytes,
        archive_and_portable_upper_bound=2*payload_bytes,
        new_repeat_output_upper_bound=NEW_REPEAT_OUTPUT_BYTES,
        still_live_precision_output_reserve=live_bytes,metadata_allowance=8*1024**2,
        save_reserve_bytes=SAVE_RESERVE_BYTES)
    items['required_bytes']=sum(items[n] for n in ('archive_and_portable_upper_bound',
        'new_repeat_output_upper_bound','still_live_precision_output_reserve','metadata_allowance','save_reserve_bytes'))
    items.update(free_bytes=free_bytes,deficit_bytes=max(0,items['required_bytes']-free_bytes),
        fits=free_bytes>=items['required_bytes'],compression_ratio_assumed=False)
    return items


def checked_parent(reg):
    score=bound(reg['parent_measurement']);require(score['status']=='valid' and score['task']=='4class'
        and score['context']=='source_0' and score['held_human_outcomes_read'] is False,
        'Exact qualified ownTRAIN K4t5 parent required')
    bank=bound(score['native_bank']);require(bank['status']=='verified','Independently verified parent required')
    entry=next(e for e in bank['candidates'] if e['task']=='4class' and e['parameter_key']==score['parameter_key'])
    manifest=bound(bank['jobs_manifest']);job=next(j for j in manifest['jobs'] if j['job']==entry['job'])
    proof=next(p for p in bank['jobs'] if p['job']==job['job']);inv=bound(proof['inventory'])
    require(proof['status']=='verified' and inv['backup_complete'] and inv['version_number']==1
        and inv['ref']==job['kernel_slug'],'Exact parent output preservation required')
    batch=next(b for b in job['native_plan']['batches'] if b['phase']=='class_shared_coupling_actual_native_R1')
    name=f"human_outputs/batches/batch_{batch['index']:04d}/activity.npz"
    artifact=next(f for f in inv['files'] if f['name']==name)
    require(bind(artifact['local_path'])['sha256']==artifact['sha256'],'Actual retained t5 R0 raw fixture changed')
    anchor=dict(relative_path='validation_evidence/incumbent_repeat/4class_current_R0.npz',sha256=artifact['sha256'],
        ref=job['kernel_slug'],version=1,batch=batch['index'])
    return job,entry,batch,anchor,Path(artifact['local_path'])


def build(registration,quota,stamp,check_only=False):
    cpu,tick=time.process_time(),time.monotonic();reg=read(registration);q=read(quota);verify(ROOT)
    require(reg['schema']=='goal34_registered_K4_t5_repeat_confirmation' and reg['task']=='4class'
        and reg['context']=='source_0' and reg['repeats']==[1,2]
        and reg['accounts']=={'1':'yasharrshahir','2':'yshahir'} and reg['observer_fitting'] is False
        and reg['held_human_outcomes_used'] is False,'Exact two-account frozen K4t5 repeat registration required')
    require(set(REQUIRED_SOURCES).issubset(reg['source_sha256']) and reg['prior_costs'],
        'Complete new preparation/native source bindings and retained prior costs required')
    for n,h in reg['source_sha256'].items():require(bind(ROOT/n)['sha256']==h,'Registered source changed: '+n)
    for old in reg['prior_costs']:bound(old)
    parent,entry,anchor_batch,anchor,anchor_path=checked_parent(reg)
    require(bind(parent['bundle_path'])['sha256']==parent['bundle_sha256'],'Parent source changed')
    for account in reg['accounts'].values():
        value=q[account];age=(datetime.now(timezone.utc)-datetime.fromisoformat(value['checked_at'])).total_seconds()
        profile='personal' if account=='yasharrshahir' else account
        require(value['status']=='available' and value['profile']==profile and 0<=age<600 and value['remaining_hours']>1.,
            'Fresh actual isolated-profile quota required before source preparation')
    overrides={n:ROOT/n for n in SOURCE_CONTRACT};overrides[anchor['relative_path']]=anchor_path
    with zipfile.ZipFile(parent['bundle_path']) as oldzip:
        sm=json.loads(oldzip.read('source_manifest.json'))
        require(set(oldzip.namelist())==set(sm['files'])|{'source_manifest.json'}
            and len(oldzip.namelist())==len(set(oldzip.namelist())),'Original canonical source membership differs')
        require(not any(sm.get(n) for n in ('contains_human_data','human_outcomes_included','contains_vision_weights',
            'human_response_targets_included','raw_human_records_included')),'Forbidden parent payload')
        files={n:h for n,h in sm['files'].items() if not n.startswith('wheelhouse/')}
        for n,h in files.items():
            require(not n.startswith('/') and all(t not in ('..','.') for t in n.split('/')),'Unsafe canonical source path')
            with oldzip.open(n) as stream:require(hashlib.file_digest(stream,'sha256').hexdigest()==h,'Canonical parent member changed')
        files.update({n:bind(p)['sha256'] for n,p in overrides.items()})
        size=sum(overrides[n].stat().st_size if n in overrides else oldzip.getinfo(n).file_size for n in files)
    storage=forecast(size,shutil.disk_usage(WORK).free,remaining_precision_reservation(reg['live_precision_reservation']))
    if check_only:return dict(status='storage_and_source_preflight_only' if storage['fits'] else 'waiting_for_joint_storage',
        execution_ready=storage['fits'],storage=storage,new_capsules_created=0,new_native_paths=0,new_remote_submissions=0,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    require(storage['fits'],'Complete joint sources/outputs and512MiB reserve do not fit; no materialization performed')
    run='goal34-incumbent-repeat-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=WORK/'kaggle_parallel_vision'/run
    require(not target.exists() and not work.exists(),'Preserve/reconcile prior immutable preparation')
    target.mkdir(parents=True);work.mkdir();portable=work/'source_portable/4class';portable.mkdir(parents=True)
    write_json(work/'preparation_started.json',dict(status='preparing_not_submitted',registration=bind(registration),storage=storage))
    bundle=target/'4class-source.zip'
    with zipfile.ZipFile(parent['bundle_path']) as oldzip,zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as out:
        for n,h in sorted(files.items()):
            destination=portable/n;destination.parent.mkdir(parents=True,exist_ok=True)
            if n in overrides:shutil.copyfile(overrides[n],destination)
            else:
                with oldzip.open(n) as src,destination.open('xb') as dest:shutil.copyfileobj(src,dest,1024**2)
            require(bind(destination)['sha256']==h,'Assembled source member differs');out.write(destination,n)
        final=dict(schema='explicit_fixed_K4t5_missing_repeat_capsule_v34',files=files,contains_human_data=False,
            human_outcomes_included=False,contains_vision_weights=False,human_response_targets_included=False,
            raw_human_records_included=False,contains_human_TRAIN_learned_class_transfer=True,connector_weights_frozen=True,
            additional_native_repetitions_only=True,retained_parent_bundle_sha256=parent['bundle_sha256'])
        literal=json.dumps(final,sort_keys=True,separators=(',',':')).encode()
        out.writestr('source_manifest.json',literal);(portable/'source_manifest.json').write_bytes(literal)
    capfile=portable/'class_shared_evidence/manifest.json';digest=bind(bundle)['sha256']
    cap=load_capsule(capfile.parent,bind(capfile)['sha256'],'4class',parent['expected_checkpoint_sha256']['4class'])
    load_index(portable/parent['synaptic_CPU_reference']['relative_directory'],4)
    jobs=[];designs={}
    for repeat in (1,2):
        account=reg['accounts'][str(repeat)];profile='personal' if account=='yasharrshahir' else account
        name=f'wang-g34r-4c-r{repeat}';directory=target/name;directory.mkdir()
        spec=dict(base_design=deepcopy(parent['class_shared_coupling_design']),repeat=repeat,
            current_anchor=dict(batch=deepcopy(anchor_batch),mapping_sha256=cap.manifest['mapping_sha256']))
        plan=make_plan(cap,'4class',spec);require(plan['candidates']==[entry['candidate']],'Selected fixed model changed')
        job=deepcopy(parent)
        for n in list(job):
            if n.startswith('Ax_') or n in ('notebook_sha256','objective_registration_sha256','class_shared_coupling_design'):job.pop(n,None)
        job.update(job=name,run_id=run,account=account,profile=profile,directory=str(directory),kernel_slug=account+'/'+name+'-'+stamp,
            bundle_path=str(bundle),bundle_sha256=digest,bundle_input=dict(ref=account+'/g34-repeat-src-'+digest[:12],
                file_name='goal34_repeat_source.bin',version=1,sha256=digest,is_private=True),
            stage='research_goal34_fixed_incumbent_R3_confirmation',family='Frozen K4t5 missing native repetitions1/2',
            class_shared_coupling_v33=False,incumbent_repeat_v34=True,incumbent_repeat_design=spec,
            native_execution=BACKEND,native_plan=plan,required_GPU_workers=2,repeat_input_anchor=anchor,
            circuit_variant='fixed_incumbent_additional_repeat_v34',connector_weights_changed=False,
            coupling_fitting=False,recurrent_fitting=False,snn_training=False,human_fitting=False,human_data_uploaded=False,
            changed_parameters=[],gpu_required=True,requested_machine_shape='NvidiaTeslaT4',
            evidence_origin_manifest=str(capfile),evidence_origin_manifest_sha256=bind(capfile)['sha256'],
            evidence_capsule=dict(relative_directory='class_shared_evidence',manifest_sha256=bind(capfile)['sha256']),
            expected_version_number=1,wall_seconds=43200,software_notebook_cap_seconds=None,software_gpu_account_cap_seconds=None,
            no_automatic_retry=False,no_automatic_next_stage=True,new_native_image_paths=720)
        job['source_manifest_sha256']=hashlib.sha256(literal).hexdigest()
        job['expected_input_versions']={job['bundle_input']['ref'].split('/')[1]:dict(owner=account,version=1)}
        encoded=base64.b64encode(lzma.compress(json.dumps(job,sort_keys=True,separators=(',',':')).encode())).decode()
        code=BOOT.replace('JOB_LITERAL',repr(encoded));ast.parse(code);nb=directory/'native_repeats.ipynb'
        write_json(nb,dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),
            cells=[dict(cell_type='markdown',metadata={},source='# Frozen K4t5 actual additional repetitions\nPrivate full2000-neuron circuit, choice-only R3 sampling confirmation; no observer fitting.'),
                dict(cell_type='code',metadata={},source=code,execution_count=None,outputs=[])]))
        job['notebook_sha256']=bind(nb)['sha256'];write_json(directory/'job-spec.json',job)
        meta=read(Path(parent['directory'])/'kernel-metadata.json');meta.update(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],
            code_file=nb.name,is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
            dataset_sources=[job['bundle_input']['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4')
        write_json(directory/'kernel-metadata.json',meta);jobs.append(job);designs[name]=spec
    designpath=work/'native_measurement_design.json'
    write_json(designpath,dict(schema='registered_fixed_K4t5_missing_repeat_measurements_v34',registration=bind(registration),jobs=designs,
        retained_prior_costs=reg['prior_costs'],new_neural_paths_planned=1440,raw_human_upload=False,new_fits=0,human_fit_accepted=False,goal_complete=False))
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id='20261031t201300z',
        stage=jobs[0]['stage'],native_measurement_design=bind(designpath),jobs=jobs))
    state=work/'deployment.json';write_json(state,dict(schema='parallel_vision_deployment_v1',run_id=run,jobs_manifest=str(manifest),jobs={}))
    result=dict(status='prepared_not_submitted',run_id=run,jobs_manifest=bind(manifest),state=str(state),native_design=bind(designpath),
        registration=bind(registration),storage=storage,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        input_weight_backup_root=str(WORK/'kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights'),
        new_native_jobs=0,new_native_paths_planned=1440,new_fits=0,human_fit_accepted=False,goal_complete=False)
    write_json(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('registration','quota'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--stamp',required=True);p.add_argument('--check-only',action='store_true')
    a=p.parse_args();print(json.dumps(build(a.registration,a.quota,a.stamp,a.check_only)))
