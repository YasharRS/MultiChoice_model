"""Prepare four native precision measurements plus two matched true-OFF controls.

No authentication, submission or behavioral fitting here. Share exact sources
per task, preserve task-specific heads/data and never include raw human rows.
"""
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import argparse
import ast
import base64
import hashlib
import json
import lzma
import os
import shutil
import subprocess
import sys
import time
import zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.prepare_recurrence_image_inputs import read,sha,bind
from tools.build_nmda_charge_image_jobs import BOOT as OLD_BOOT,GPU_IMAGE
from tools.kaggle_parallel_vision import write_json
from tools import recurrence_image_sources,synaptic_image_sources

BASE=ROOT.parent/'work/pooled_human_fit_20261104_v30'
DESIGN=ROOT/'research/NATIVE_IMAGE_PARAMETER_AND_RECURRENCE_STUDY_20261104_v30_r02.json'
PHYSICS=ROOT.parent/'work/kaggle_parallel_vision/goal30-synapse-path-20261104t103100z/verified_01/comparison.json'
RECUR_JOBS=ROOT/'dist/kaggle_parallel_vision/20261031t201300z-recurrence-iofix-20261103t191024z/jobs_manifest.json'
WEIGHTS=ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/input_weights'


def pack_source(spec,destination,portable):
    parent=spec['parent_job']
    if sha(parent['bundle_path'])!=parent['bundle_sha256']:raise ValueError('Canonical parent bundle changed')
    current={p.relative_to(ROOT).as_posix():p for folder in ('decision','bridge','behavioral') for p in (ROOT/folder).rglob('*.py')}
    cpu=BASE/'synaptic_cpu_validation_01'
    current.update({'validation_evidence/synaptic_precision/'+p.relative_to(cpu).as_posix():p
        for p in cpu.rglob('*') if p.is_file() and (p.suffix=='.npz' or p.name=='report.json')})
    task=parent['tasks'][0]
    if task=='3class':
        anchor=deepcopy(parent['baseline_anchor']);path=Path(spec['capsule_root']).parent/anchor['relative_path']
    else:
        invpath=ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/artifact_inventory/wang-r10-4c-s0.json'
        item=next(i for i in read(invpath)['files'] if i['name']=='human_outputs/batches/batch_0002/activity.npz')
        path=Path(item['local_path']);anchor=dict(ref=parent['kernel_slug'],version=1,batch=2,
            sha256=item['sha256'],source_inventory_sha256=sha(invpath))
    if sha(path)!=anchor['sha256']:raise ValueError('Original actual-image replay anchor changed')
    anchor['relative_path']='input_anchor/activity.npz';current[anchor['relative_path']]=path
    recur_job=read(RECUR_JOBS)['jobs'][0]
    if sha(recur_job['bundle_path'])!=recur_job['bundle_sha256']:raise ValueError('Exact reviewed recurrence capsule changed')
    extra={}
    with zipfile.ZipFile(recur_job['bundle_path']) as z:
        manifest=read_from_zip(z,'source_manifest.json')
        recur_reference=read_from_zip(z,'validation_evidence/recurrence/report.json')
        for name,digest in manifest['files'].items():
            if name.startswith('validation_evidence/recurrence/') or name in recur_reference['source_hashes']:
                data=z.read(name)
                if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Recurrence CPU fixture changed')
                extra[name]=data
    with zipfile.ZipFile(parent['bundle_path']) as old:
        manifest=read_from_zip(old,'source_manifest.json')
        if any(manifest.get(n,False) for n in ('contains_human_data','human_outcomes_included','contains_vision_weights','human_response_targets_included')):
            raise ValueError('Forbidden parent payload')
        if set(old.namelist())!=set(manifest['files'])|{'source_manifest.json'}:raise ValueError('Original capsule inventory changed')
        hashes={n:h for n,h in manifest['files'].items() if not n.startswith('wheelhouse/')}
        hashes.update({n:sha(p) for n,p in current.items()});hashes.update({n:hashlib.sha256(b).hexdigest() for n,b in extra.items()})
        for name,digest in recur_reference['source_hashes'].items():
            if hashes.get(name)!=digest or (name in current and sha(current[name])!=digest):
                raise ValueError('Full recurrence gate source closure differs')
        for name,digest in read(cpu/'report.json')['source_hashes'].items():
            if hashes.get('decision/'+name)!=digest:raise ValueError('Full synaptic gate source closure differs')
        for name in hashes:
            if not name or name.startswith('/') or any(p in ('..','.') for p in name.split('/')):
                raise ValueError('Unsafe source path')
            if Path(name).suffix.lower() not in ('.py','.json','.npy','.npz'):
                raise ValueError('Only code, simulated-neural fixtures and guarded model-evidence payloads')
        metadata=dict(schema='private_registered_native_image_study_v30',files=hashes,
            retained_parent_bundle_sha256=parent['bundle_sha256'],parent_source_files=manifest['files'],
            contains_human_data=False,human_outcomes_included=False,human_response_targets_included=False,
            raw_human_records_included=False,contains_vision_weights=False,
            contains_frozen_human_trained_heads=task=='3class',fixed_SNN_and_connector=True,
            actual_training_scope_declared_per_job_and_input=True,
            explicit_circuit_extension='registered sensory event amplitude/compensating rate OR true recurrent transmission ablation',
            dependency_strategy='Same pinned Brian2/Brian2CUDA internet installation; unused historical wheelhouse retained in original local ZIP only.')
        portable.mkdir(parents=True)
        with zipfile.ZipFile(destination,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as out:
            for name,digest in sorted(hashes.items()):
                target=(portable/name).resolve()
                if not target.is_relative_to(portable.resolve()):raise ValueError('Portable path escaped root')
                target.parent.mkdir(parents=True,exist_ok=True)
                if name in current:stream=current[name].open('rb')
                elif name in extra:
                    import io
                    stream=io.BytesIO(extra[name])
                else:stream=old.open(name)
                state=hashlib.sha256()
                with stream,target.open('xb') as local,out.open(name,'w') as remote:
                    for block in iter(lambda:stream.read(1024**2),b''):
                        state.update(block);local.write(block);remote.write(block)
                if state.hexdigest()!=digest:raise ValueError('Source member bytes differ')
            literal=json.dumps(metadata,sort_keys=True,separators=(',',':')).encode()
            out.writestr('source_manifest.json',literal);(portable/'source_manifest.json').write_bytes(literal)
    return dict(bundle=destination,portable=portable,source_manifest=metadata,anchor=anchor)


def read_from_zip(z,name):return json.loads(z.read(name))


def build(stamp,quota_path):
    started,cpu=time.monotonic(),time.process_time()
    if DESIGN.exists():raise FileExistsError('Never overwrite a scientific preregistration')
    recur=read(BASE/'recurrence_image_inputs_02/preparation.json');syn=read(BASE/'synaptic_image_inputs_01/preparation.json')
    if recur['status']!='verified_inputs_not_submitted' or syn['status']!='verified_inputs_not_submitted':
        raise ValueError('Completed actual input-program checks required')
    for record in (recur,syn):
        for name,h in record['source_sha256'].items():
            if sha(ROOT/name)!=h:raise ValueError('Frozen input preparation source changed')
    for module in (recurrence_image_sources,synaptic_image_sources):module.materialize(ROOT)
    physics=read(PHYSICS)
    if physics['status']!='verified' or len(physics['jobs'])!=2:raise ValueError('Independent full native both-task physics required')
    run='goal30-native-images-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Preserve every scientific preparation or ambiguous submission')
    roles=[('yasharrs','yasharrs','3class','precision',1.5),('yshahir','yshahir','3class','precision',2.5),
        ('yasharrshahir','personal','4class','precision',1.5),('ibrainbytes','ibrainbytes','4class','precision',2.5),
        ('aahm18766','aahm18766','3class','recurrence',None),('barekati77','barekati77','4class','recurrence',None)]
    quota_path=Path(quota_path).resolve();quotas=read(quota_path)
    for account,profile,task,kind,amp in roles:
        q=quotas[account];age=(datetime.now(timezone.utc)-datetime.fromisoformat(q['checked_at'])).total_seconds()
        if q['status']!='available' or q['profile']!=profile or q['remaining_hours']<1.5 or not 0<=age<600:
            raise ValueError('Fresh exact-account quota and conservative90minute completion allowance required')
    selected=[]
    for account,profile,task,kind,amp in roles:
        inp=recur['tasks'][task];point=syn['tasks'][task]['points'][f'{amp:g}'] if kind=='precision' else None
        plan_spec=point['plan'] if point else inp['plan'];plan=read(plan_spec['path'])
        if bind(plan_spec['path'])!=plan_spec:raise ValueError('Prepared immutable plan changed')
        selected.append(dict(account=account,profile=profile,task=task,kind=kind,amplitude=amp,input=inp,plan=plan))
    batches=sum(len(r['plan']['batches']) for r in selected)
    # Conservative upper bound even though the new ZIPs omit unused wheelhouse.
    source_upper=sum(Path(recur['tasks'][t]['parent_job']['bundle_path']).stat().st_size for t in ('3class','4class'))
    required=source_upper*5+batches*3*1024**2+512*1024**2+150*1024**2
    free=shutil.disk_usage(ROOT.anchor).free
    if free<required:raise OSError('Shared source/all published output/collector/frozen weight/save forecast exceeds free storage')
    target.mkdir(parents=True);work.mkdir(parents=True);packs={}
    for task in ('3class','4class'):
        packs[task]=pack_source(recur['tasks'][task],target/('source_'+task+'.zip'),work/(task+'_portable'))
    probe="from pathlib import Path;import importlib,sys;root=Path(sys.argv[1]).resolve();mods=['behavioral.research.synaptic_image_gpu','behavioral.research.recurrence_image_gpu','behavioral.research.synaptic_image_validation','behavioral.research.recurrence_image_validation'];assert all(Path(importlib.import_module(m).__file__).resolve().is_relative_to(root) for m in mods);print('COLD_CHILD_CURRENT_NATIVE_IMPORTS_PASS')"
    foreign=work/'cold_child_working';foreign.mkdir()
    for task,pack in packs.items():
        env=dict(os.environ,PYTHONPATH=str(pack['portable']))
        answer=subprocess.run([str(ROOT.parent/'work/vision_runtime/Scripts/python.exe'),'-c',probe,str(pack['portable'])],
            env=env,cwd=foreign,capture_output=True,text=True,timeout=90)
        (work/(task+'_cold_child_import.log')).write_text(answer.stdout+answer.stderr,encoding='utf-8')
        if answer.returncode or 'COLD_CHILD_CURRENT_NATIVE_IMPORTS_PASS' not in answer.stdout:
            raise ValueError('Actual cold child imports failed; no remote upload/submission')
    design=dict(schema='prospective_native_precision_and_recurrence_image_study_v30',recorded_at=datetime.now(timezone.utc).isoformat(),
        status='registered_before_actual_image_measurements',goal=bind(ROOT/'research/HUMAN_FIT_GOAL_20261104_v30.json'),
        input_preparations=[bind(BASE/'recurrence_image_inputs_02/preparation.json'),bind(BASE/'synaptic_image_inputs_01/preparation.json')],
        native_physics=bind(PHYSICS),protocol=recur['protocol'],jobs={},same_method_independent_task_histories=True,
        primary='Actual mean-matched sensory event amplitudes1.5/2.5 versus matching cached a1 on the nearest protected task input; all other physical parameters/readout fixed.',
        controls='Same-input trueOFF with independently label-free35Hz; compare cached ON protected20Hz and label-free15/10Hz using equal observer freedom. Fixed ablation pilot is not fully optimized-model superiority.',
        rejected_joint_tauI16_GABA8_point='20/20background crossings in both tasks; not promoted or retried as a technical error.',
        GP_policy='These are initial physical measurements. Register each task/context/input/support/objective history separately; fit noisy constrained GP only to actually measured native scores. Surrogate/fantasy predictions are not results.',
        objective='Original mean-based J and five separate choice guards, original200ownTRAIN human-human scales. Same-support reference/candidate reporters; no joint score for invalid/missing fits.',
        future_selection='OwnTRAIN only, then locked original source/subject folds. This pilot does not replace either protected incumbent or finalR10.',
        cached_K3_ON_bank=read(ROOT/'research/NMDA_FULL_TRAIN_RESULT_20261103_v29.json')['native_bank'],
        cached_K4_ON_R10_bank=bind(ROOT.parent/'work/kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/verified_01/comparison.json'),
        new_SNN_training=False,new_connector_training=False,raw_human_records_uploaded=False,human_targets_uploaded=False,
        planned_new_native_paths=sum(r['plan']['coverage']['native_data_paths'] for r in selected),
        prior_GPU_costs=bind(BASE/'account_costs_after_synaptic_nominal_01.json'),
        no_best_promotion=True,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    jobs=[]
    for row in selected:
        task,kind,account=row['task'],row['kind'],row['account'];pack=packs[task];parent=row['input']['parent_job']
        name=f"wang-{'prec'+str(row['amplitude']).replace('.','p') if kind=='precision' else 'off'}-{task[0]}c"
        directory=target/name;directory.mkdir();job=deepcopy(parent)
        for field in list(job):
            if field.startswith('current_') or field in ('notebook_sha256','private_patch_input','private_patch_path','bundle_assembly','pilot_base_bundle_path','pilot_base_bundle_sha256','prior_gpu_attempts'):
                job.pop(field,None)
        spec=dict(task=task,kind=kind,account=account,profile=row['profile'],reference=row['input']['reference'],
            base=row['input']['base'],owner=row['input']['owner'],image_indices=row['input']['image_indices'])
        if kind=='precision':spec['amplitude']=row['amplitude']
        design['jobs'][name]=spec;digest=sha(pack['bundle'])
        job.update(job=name,account=account,profile=row['profile'],directory=str(directory),kernel_slug=account+'/'+name+'-'+stamp,
            run_id=run,round_id='20261031t201300z',stage='research_Goal30_native_image_study',
            family=f"{task} {'mean-matched sensory precision a'+str(row['amplitude']) if kind=='precision' else 'same-input true recurrence OFF'}; actual full2000-neuron R3 ownTRAIN pilot",
            operation='native_precision_initial_measurement' if kind=='precision' else 'same_input_true_recurrence_control',
            bundle_path=str(pack['bundle']),bundle_sha256=digest,bundle_input=dict(ref=account+'/wang-g30-source-'+task[0]+'c-'+digest[:12],
                file_name='wang_g30_native.bin',version=1,sha256=digest,is_private=True),
            source_manifest_sha256=sha(pack['portable']/'source_manifest.json'),
            source_publication_policy=dict(canonical_complete_source_retained_locally=True,no_unused_wheelhouse_uploaded=True),
            evidence_origin_manifest=str(pack['portable']/parent['evidence_capsule']['relative_directory']/'manifest.json'),
            native_plan=row['plan'],native_execution=row['plan']['native_execution'],required_GPU_workers=2,
            recurrent_fitting=True,human_supervised_connector=task=='3class',snn_training=False,human_data_uploaded=False,human_fitting=False,
            baseline_anchor=pack['anchor'],changed_parameters=['sensory_event_scale','compensating_sensory_rate_gain'] if kind=='precision' else ['recurrent_E_switch','recurrent_I_switch'],
            current_synaptic_image_v30=kind=='precision',current_recurrence_image_v30=kind=='recurrence',
            circuit_variant='mean_matched_sensory_precision_runtime_v30' if kind=='precision' else 'true_recurrence_transmission_runtime_v30',
            decision_readout=deepcopy(row['input']['policy_ON_protected'] if kind=='precision' else row['input']['policy_OFF']),
            native_seed=2026110201,stimulus_envelope_ms=1050.,wall_seconds=43200,software_notebook_cap_seconds=None,
            no_automatic_retry=False,no_automatic_next_stage=True,expected_version_number=1)
        key='synaptic' if kind=='precision' else 'recurrence'
        job[key+'_image_design']=spec
        job[key+'_CPU_reference']=dict(relative_directory='validation_evidence/synaptic_precision' if kind=='precision' else 'validation_evidence/recurrence',
            manifest_sha256=sha(pack['portable']/('validation_evidence/synaptic_precision' if kind=='precision' else 'validation_evidence/recurrence')/'report.json'))
        job['expected_input_versions']={job['bundle_input']['ref'].split('/')[1]:dict(owner=account,version=1)}
        boot=OLD_BOOT.replace('behavioral.research.nmda_charge_image_gpu','behavioral.research.'+('synaptic_image_gpu' if kind=='precision' else 'recurrence_image_gpu')).replace(
            'validation_evidence/nmda_charge','validation_evidence/'+('synaptic_precision' if kind=='precision' else 'recurrence'))
        encoded=base64.b64encode(lzma.compress(json.dumps(job,sort_keys=True,separators=(',',':')).encode())).decode()
        code=boot.replace('JOB_LITERAL',repr(encoded));ast.parse(code)
        import nbformat
        nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Registered full-Wang TRAIN pilot\nActual2000neurons/20replicas/device, pairedR3, frozen vision/input head; no raw human upload, no final fit claim.'),nbformat.v4.new_code_cell(code)],
            metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
        path=directory/'native_images.ipynb';nbformat.write(nb,path);job['notebook_sha256']=sha(path)
        write_json(directory/'job-spec.json',job)
        write_json(directory/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=path.name,
            language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
            dataset_sources=[job['bundle_input']['ref']],kernel_sources=[],competition_sources=[],machine_shape='NvidiaTeslaT4',
            docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
        jobs.append(job)
    source_files=['bridge/recurrence_image_capsule.py','bridge/synaptic_image_capsule.py','behavioral/research/recurrence_image_plan.py',
        'behavioral/research/synaptic_image_plan.py','behavioral/research/recurrence_image_gpu.py','behavioral/research/synaptic_image_gpu.py',
        'tools/recurrence_image_sources.py','tools/synaptic_image_sources.py','tools/build_v30_native_image_jobs.py']
    design['source_sha256']={n:sha(ROOT/n) for n in source_files};write_json(DESIGN,design)
    base_manifest=dict(schema='parallel_vision_jobs_v1',run_id=run,round_id='20261031t201300z',stage='research_Goal30_native_image_study')
    manifest=target/'jobs_manifest.json';write_json(manifest,dict(base_manifest,jobs=jobs))
    subsets={}
    for kind,flag in [('precision','current_synaptic_image_v30'),('recurrence','current_recurrence_image_v30')]:
        path=target/(kind+'_jobs_manifest.json');write_json(path,dict(base_manifest,jobs=[j for j in jobs if j[flag]]));subsets[kind]=bind(path)
    result=dict(status='prepared_not_submitted',run_id=run,jobs_manifest=bind(manifest),subset_manifests=subsets,
        state=str(work/'deployment.json'),registration=bind(DESIGN),source_bundles={t:bind(p['bundle']) for t,p in packs.items()},
        input_weight_backup_root=str(WEIGHTS),planned_new_native_paths=design['planned_new_native_paths'],
        canonical_batches={j['job']:len(j['native_plan']['batches']) for j in jobs},storage_required_bytes=required,
        free_before_bytes=free,save_reserve_bytes=512*1024**2,prior_costs_retained=True,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-started,
        raw_humans_uploaded=False,new_human_fits=0,human_fit_accepted=False,goal_complete=False)
    write_json(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True);p.add_argument('--quota',type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.stamp,a.quota)))
