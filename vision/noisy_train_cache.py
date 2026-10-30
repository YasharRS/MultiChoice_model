"""Original-weight TRAIN augmentation caches; separate GPU processes per task.

K4 uses existing v32 noisy TRAIN images. K3 generates masked gray-pixel TRAIN
augmentations with a recorded protocol. Original images/weights are untouched.
"""
from __future__ import annotations
from pathlib import Path
import argparse,hashlib,io,json,os,subprocess,sys,time,traceback
import numpy as np
from .threshold_sweep import save,sample_identity,threshold_summaries


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def extraction_settings(job,task):
    profile=job.get('preprocessing','v31_reference');activation=job.get('activation_settings',{}).get(task,dict(conv1_t=10,conv2_t=60))
    thresholds=job.get('thresholds_by_task',{}).get(task,job['thresholds']);kind=job.get('reference_kind','original_clean_reference')
    if profile not in ('v31_reference','gray_background') or kind not in ('original_clean_reference','selected_train_activation_audit'):raise ValueError('Unknown explicit frozen activation profile/reference')
    if len(set(thresholds))!=len(thresholds) or any(not np.isfinite(t) or t<=0 for t in thresholds):raise ValueError('Positive distinct Conv3 thresholds required')
    if any(not np.isfinite(activation[key]) or activation[key]<=0 for key in ('conv1_t','conv2_t')):raise ValueError('Positive early-layer firing thresholds required')
    if kind=='original_clean_reference' and (profile!='v31_reference' or activation['conv1_t']!=10 or activation['conv2_t']!=60 or 2 not in thresholds):raise ValueError('Changed preprocessing/activation cannot claim original-clean reproduction')
    if kind=='selected_train_activation_audit' and (profile!='gray_background' or len(thresholds)!=1 or not job.get('reference_source_ids',{}).get(task)):raise ValueError('A changed frozen activation needs its own selected-TRAIN proof')
    return profile,activation,list(thresholds),kind


def noise_spec(level,settings):
    from .gray_noise import GrayNoise
    return GrayNoise(level,mode=settings['mode'],seed=settings['seed'],gray=settings['gray'],jpeg_quality=settings['jpeg_quality'])


def existing_noisy_lookup(root,spec,audit):
    from .data import source_image_id,parse_noise_level,IMAGE_EXTENSIONS
    folder=Path(root)/spec.data_subdir/'train_noisy';entries=[];lookup={}
    allowed=set(audit['source_ids']);forbidden=set(audit['forbidden_source_ids'])
    for path in sorted(folder.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:continue
        cls=path.parent.name;source=source_image_id(path,cls);level=parse_noise_level(path)
        if source not in allowed or source in forbidden or cls not in spec.classes:raise ValueError('Noisy TRAIN source leakage/class mismatch')
        key=(source,level)
        if key in lookup:raise ValueError('Duplicate TRAIN noise derivative')
        lookup[key]=path;entries.append([path.relative_to(root).as_posix(),path.stat().st_size])
    entries.sort()
    if len(entries)!=audit['existing_file_count'] or digest(entries)!=audit['existing_files_digest']:raise ValueError('Pinned noisy TRAIN listing differs')
    if any((source,n) not in lookup for source in allowed for n in (0.,*audit['noise_levels'])):raise ValueError('Missing TRAIN noisy derivative')
    return lookup


def run_task(job,task,device,output,deadline):
    import torch
    from PIL import Image
    from .config import TASKS,resolve_roots
    from .data import task_manifests
    from .checkpoints import file_sha256,load_evaluation_checkpoint,state_sha256
    from .model import VisionModel
    from .preprocessing import S1Transform
    from .research_training import training_sources
    from .gray_noise import GrayNoise,corrupt,encode_jpeg
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise FileExistsError('Fresh TRAIN cache folder required')
    if not torch.cuda.is_available():raise RuntimeError('Actual CUDA required; no CPU fallback')
    torch.cuda.set_device(torch.device(device));torch.set_num_threads(1)
    data_root,weights=resolve_roots();spec=TASKS[task];audit=job['training_audit']['tasks'][task];reference=job['reference_arrays'][task]
    profile,activation,thresholds,reference_kind=extraction_settings(job,task)
    report=dict(schema='noisy_visual_train_task_cache_v1',task=task,status='starting',classes=list(spec.classes),device=device,
        thresholds=thresholds,activation_settings=activation,reference_kind=reference_kind,expected_rows=audit['training_rows'],snn_training=False,human_data_used=False,profile=profile,chunks=[])
    processed=0;pending=[];buffers={f'{t:g}':[] for t in thresholds};hashes={name:hashlib.sha256() for name in ('global_sum','regional_sum')}
    def flush():
        if not pending:return
        start=processed-len(pending);stem=f'chunk_{start:05d}_{processed:05d}';arrays={}
        for key,values in buffers.items():
            for name in ('global_sum','regional_sum'):arrays['t'+key.replace('.','p')+'_'+name]=np.stack([v[name] for v in values])
        path=root/(stem+'.npz');metadata=root/(stem+'.json')
        np.savez_compressed(path,**arrays);save(metadata,pending)
        report['chunks'].append(dict(array=path.name,rows=metadata.name,start=start,stop=processed,bytes=path.stat().st_size,
            sha256=file_sha256(path),rows_sha256=file_sha256(metadata)))
        pending.clear()
        for values in buffers.values():values.clear()
        report['completed_rows']=processed;save(root/'cache_manifest.json',report)
    try:
        manifests=task_manifests(spec,data_root);clean=manifests['train_clean'];canonical=training_sources(data_root,spec)
        if sample_identity(clean)!=audit['clean_sample_order_sha256']:raise ValueError('Clean TRAIN source order differs')
        if [r['source_id'] for r in canonical]!=audit['source_ids']:raise ValueError('Canonical TRAIN source groups differ')
        source_records=[dict(r,source_sha256=file_sha256(r['path']),mask_sha256=file_sha256(r['mask'])) for r in canonical]
        if digest([[r['source_id'],r['label'],r['source_sha256'],r['mask_sha256']] for r in source_records])!=audit['canonical_source_digest']:
            raise ValueError('Canonical TRAIN source/mask pixels changed')
        save(root/'source_groups.json',source_records)
        existing=existing_noisy_lookup(data_root,spec,audit) if task=='4class' else None
        model=VisionModel();checkpoint=load_evaluation_checkpoint(model,spec,weights,device);before=state_sha256(model)
        if checkpoint['checkpoint_sha256']!=audit['checkpoint_sha256'] or before!=audit['parameter_sha256']:raise ValueError('Original saved SNN differs')
        model.conv1_t=activation['conv1_t'];model.conv2_t=activation['conv2_t']
        report['checkpoint']=checkpoint;transform=S1Transform(profile)
        if profile=='gray_background':
            with torch.no_grad():blank=model.extract_conv3(transform(Image.new('L',(256,256),127)).to(device)).potentials
            if any(v['global_sum'].any() for v in threshold_summaries(blank,thresholds).values()):raise ValueError('Corrected blank image generates activity')
            report['gray_blank_events']=0
        for source_index,(row,canonical_row) in enumerate(zip(clean,source_records)):
            for level in (0.,*audit['noise_levels']):
                if time.monotonic()>=deadline:raise TimeoutError('TRAIN extraction save reserve reached')
                if level==0:
                    with Image.open(row.path) as image:spikes=transform(image)
                    input_audit=dict(kind='original_clean_TRAIN',path=row.relative_path,sha256=file_sha256(row.path))
                elif existing is not None:
                    path=existing[row.source_id,level]
                    with Image.open(path) as image:spikes=transform(image)
                    input_audit=dict(kind='existing_noisy_TRAIN',path=path.relative_to(data_root).as_posix(),sha256=file_sha256(path))
                else:
                    with Image.open(canonical_row['path']) as image,Image.open(canonical_row['mask']) as mask:
                        pixels,_,input_audit=corrupt(image,np.asarray(mask.convert('L')),row.source_id,noise_spec(level,audit['generator']))
                    raw=encode_jpeg(pixels,audit['generator']['jpeg_quality'])
                    with Image.open(io.BytesIO(raw)) as image:spikes=transform(image)
                    input_audit=dict(input_audit,kind='generated_noisy_TRAIN',encoded_sha256=hashlib.sha256(raw).hexdigest())
                with torch.no_grad():raw=model.extract_conv3(spikes.to(device)).potentials
                summary=threshold_summaries(raw,thresholds)
                check=level==0 if reference_kind=='original_clean_reference' else row.source_id in job['reference_source_ids'][task]
                if check:
                    baseline=summary['2' if reference_kind=='original_clean_reference' else f'{thresholds[0]:g}']
                    for name in hashes:hashes[name].update(np.ascontiguousarray(baseline[name]).tobytes())
                for key,value in summary.items():buffers[key].append(value)
                pending.append(dict(source_id=row.source_id,label=row.label,source_index=source_index,noise_level=level,
                    training_data=True,split='train_augmented',input=input_audit));processed+=1
                if len(pending)>=120:flush()
                if processed%60==0 or processed==audit['training_rows']:
                    save(root/'progress.json',dict(phase='noisy_train_extraction',task=task,done=processed,total=audit['training_rows'],remaining_seconds=max(0,deadline-time.monotonic())))
        flush()
        if processed!=audit['training_rows']:raise ValueError('TRAIN augmented coverage differs')
        if any(hashes[name].hexdigest()!=reference[name+'_sha256'] for name in hashes):raise ValueError('Frozen activation arrays do not reproduce their declared reference')
        if state_sha256(model)!=before:raise ValueError('Frozen convolution weights changed')
        report.update(status='complete',weights_unchanged=True,parameter_sha256=before,clean_reference_exact=reference_kind=='original_clean_reference',reference_audit_exact=True)
    except Exception as exc:
        flush();report.update(status='partial' if isinstance(exc,TimeoutError) else 'failed',error=type(exc).__name__+': '+str(exc))
        (root/'failure.txt').write_text(traceback.format_exc())
    finally:report['completed_rows']=processed;save(root/'cache_manifest.json',report)
    return report


def run(job,output,started,worker_module='vision.noisy_train_cache'):
    import torch
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise FileExistsError('Fresh augmented TRAIN output required')
    count=torch.cuda.device_count()
    if count<1:raise RuntimeError('No actual GPU; no CPU fallback')
    deadline=started+job['wall_seconds']-300;save(root/'job.json',job);active=[];pending=list(job['tasks']);finished={};streams=[]
    try:
        while pending or active:
            while pending and len(active)<min(count,2):
                task=pending.pop(0);device='cuda:'+str(len(active));folder=root/task;log=(root/(task+'.log')).open('w');streams.append(log)
                process=subprocess.Popen([sys.executable,'-u','-m',worker_module,'--job',str(root/'job.json'),'--task',task,
                    '--device',device,'--output',str(folder),'--deadline',str(deadline)],stdout=log,stderr=subprocess.STDOUT)
                active.append((task,process))
            done=[]
            for task,process in active:
                if process.poll() is not None:
                    p=root/task/'cache_manifest.json';finished[task]=json.loads(p.read_text()) if p.is_file() else dict(status='failed',error='Child exited before manifest')
                    done.append((task,process))
            for item in done:active.remove(item)
            if time.monotonic()>=deadline:
                for _,process in active:process.terminate()
                break
            progress={}
            for task in job['tasks']:
                path=root/task/'progress.json'
                if path.exists():progress[task]=json.loads(path.read_text())
            expected=job.get('cache_expected_rows',{task:t['training_rows'] for task,t in job['training_audit']['tasks'].items()})
            save(root/'progress.json',dict(phase=job.get('cache_progress_phase','noisy_train_extraction'),done=sum(p['done'] for p in progress.values()),
                total=sum(expected.values()),remaining_seconds=max(0,deadline-time.monotonic()),
                condition=' | '.join(t+' '+str(p['done'])+'/'+str(p['total']) for t,p in progress.items()),snn_training=False))
            time.sleep(2)
    finally:
        for _,process in active:
            if process.poll() is None:process.terminate()
        for stream in streams:stream.close()
    result=dict(schema=job.get('cache_kind','noisy_visual_train_cache_v1'),status='complete' if len(finished)==2 and all(r['status']=='complete' for r in finished.values()) else 'partial',
        tasks=finished,snn_training=False,human_data_uploaded=False,job=job)
    save(root/'manifest.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--task',required=True);p.add_argument('--device',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args()
    r=run_task(json.loads(a.job.read_text()),a.task,a.device,a.output,a.deadline);raise SystemExit(0 if r['status']=='complete' else 2)
