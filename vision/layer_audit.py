"""Frozen TRAIN-only layer diagnostics; no plasticity or behavioral data."""
from __future__ import annotations
from pathlib import Path
import argparse,hashlib,io,json,subprocess,sys,time,traceback
import numpy as np
from .threshold_sweep import save,threshold_summaries


def region_edges(size):
    if size<3:raise ValueError('At least three spatial cells required')
    return np.linspace(0,size,4,dtype=int).tolist()


def summarize_wave(wave):
    import torch
    from .model import first_crossing_events
    e=first_crossing_events(wave);h,w=e.shape[-2:];ys,xs=region_edges(h),region_edges(w)
    regions=torch.stack([e[:,:,ys[y]:ys[y+1],xs[x]:xs[x+1]].sum((-2,-1),dtype=torch.int32) for y in range(3) for x in range(3)],dim=-1).reshape(e.shape[0],e.shape[1],3,3)
    global_sum=e.sum((-2,-1),dtype=torch.int32)
    if not torch.equal(regions.sum((-2,-1)),global_sum):raise ValueError('Layer regions do not partition event counts')
    full=e.cpu().numpy()
    return dict(regional_sum=regions.cpu().numpy().astype(np.uint16),global_sum=global_sum.cpu().numpy().astype(np.uint32)),dict(
        shape=list(e.shape),y_edges=ys,x_edges=xs,full_first_event_sha256=hashlib.sha256(np.ascontiguousarray(full).tobytes()).hexdigest(),
        total_events=int(global_sum.sum()),active_channels=int(torch.count_nonzero(global_sum.sum(0))))


def run_task(job,task,device,output,deadline):
    import torch
    from PIL import Image
    from .config import TASKS,resolve_roots
    from .data import task_manifests
    from .research_training import training_sources
    from .noisy_train_cache import existing_noisy_lookup,noise_spec
    from .gray_noise import corrupt,encode_jpeg
    from .model import VisionModel
    from .checkpoints import load_evaluation_checkpoint,state_sha256,file_sha256
    from .preprocessing import S1Transform
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise FileExistsError('Fresh layer diagnostic directory required')
    if not torch.cuda.is_available():raise RuntimeError('Actual CUDA required; no CPU fallback')
    torch.cuda.set_device(torch.device(device));torch.set_num_threads(1)
    data,weights=resolve_roots();spec=TASKS[task];audit=job['training_audit']['tasks'][task];clean=task_manifests(spec,data)['train_clean']
    canonical=training_sources(data,spec);selected=job['selected_sources'][task]
    for item in selected:
        r=clean[item['source_index']];c=canonical[item['source_index']]
        if (r.source_id,r.label)!=(item['source_id'],item['label']) or c['source_id']!=r.source_id:raise ValueError('TRAIN sample order differs')
        if file_sha256(c['path'])!=item['source_sha256'] or file_sha256(c['mask'])!=item['mask_sha256']:raise ValueError('Canonical TRAIN pixels/mask changed')
        if r.source_id in audit['forbidden_source_ids']:raise ValueError('TEST source in layer diagnostic')
    existing=existing_noisy_lookup(data,spec,audit) if task=='4class' else None
    model=VisionModel();checkpoint=load_evaluation_checkpoint(model,spec,weights,device);before=state_sha256(model)
    if checkpoint['checkpoint_sha256']!=audit['checkpoint_sha256'] or before!=audit['parameter_sha256']:raise ValueError('Frozen checkpoint differs')
    total=len(selected)*6*len(job['profiles']);done=0;report=dict(schema='frozen_layer_train_audit_v1',status='starting',task=task,classes=list(spec.classes),
        checkpoint=checkpoint,parameter_sha256=before,snn_training=False,human_data_used=False,test_images_used=False,profiles={},planned_rows=total)
    try:
        for profile in job['profiles']:
            transform=S1Transform(profile);buffers={};rows=[];chunks=[];folder=root/profile;folder.mkdir()
            def flush():
                if not rows:return
                start=sum(c['n'] for c in chunks);p=folder/f'chunk_{start:04d}.npz';metadata=p.with_suffix('.json')
                np.savez_compressed(p,**{key:np.stack(value) for key,value in buffers.items()});save(metadata,rows)
                chunks.append(dict(array=p.name,sha256=file_sha256(p),rows=metadata.name,rows_sha256=file_sha256(metadata),n=len(rows),start=start))
                rows.clear();buffers.clear();save(folder/'chunks.json',chunks)
            with torch.no_grad():
                blank=transform(Image.new('L',(256,256),127)).to(device);trace=model.intermediate(blank)
                blank_result={str(layer):summarize_wave(trace[layer][1])[1] for layer in (1,2,3)}
            digest={key:hashlib.sha256() for key in ('t0.5_global_sum','t0.5_regional_sum','t2_global_sum','t2_regional_sum')}
            for item in selected:
                r=clean[item['source_index']];canonical_row=canonical[item['source_index']]
                for level in (0.,*audit['noise_levels']):
                    if time.monotonic()>=deadline:flush();raise TimeoutError('Layer diagnostic save reserve reached')
                    if level==0:
                        with Image.open(r.path) as image:spikes=transform(image)
                        provenance=dict(kind='original_clean_TRAIN',sha256=file_sha256(r.path))
                    elif existing is not None:
                        p=existing[r.source_id,level]
                        with Image.open(p) as image:spikes=transform(image)
                        provenance=dict(kind='existing_noisy_TRAIN',sha256=file_sha256(p))
                    else:
                        with Image.open(canonical_row['path']) as image,Image.open(canonical_row['mask']) as mask:
                            pixels,_,provenance=corrupt(image,np.asarray(mask.convert('L')),r.source_id,noise_spec(level,audit['generator']))
                        raw=encode_jpeg(pixels,95)
                        with Image.open(io.BytesIO(raw)) as image:spikes=transform(image)
                        provenance=dict(provenance,kind='generated_noisy_TRAIN',encoded_sha256=hashlib.sha256(raw).hexdigest())
                    with torch.no_grad():
                        trace=model.intermediate(spikes.to(device));stats={}
                        for layer in (1,2,3):
                            arrays,stats[str(layer)]=summarize_wave(trace[layer][1])
                            for name,value in arrays.items():buffers.setdefault(f'l{layer}_{name}',[]).append(value)
                        low=threshold_summaries(trace[3][0],[.5,2.])
                        for name,value in low['0.5'].items():buffers.setdefault('l3low_'+name,[]).append(value)
                        if level==0 and profile=='v31_reference':
                            for t in (.5,2.):
                                for name,dtype in (('global_sum',np.uint16),('regional_sum',np.uint8)):
                                    digest[f't{t:g}_'+name].update(np.ascontiguousarray(low[f'{t:g}'][name],dtype=dtype).tobytes())
                    rows.append(dict(source_id=r.source_id,label=r.label,source_index=item['source_index'],noise_level=level,
                        split='train_augmented',input=provenance,layers=stats));done+=1
                    if len(rows)>=60:flush()
                    if done%12==0 or done==total:save(root/'progress.json',dict(phase='layerwise_train_diagnostic',done=done,total=total,
                        condition=task+'/'+profile,remaining_seconds=max(0,deadline-time.monotonic()),snn_training=False))
            flush()
            if profile=='v31_reference' and any(d.hexdigest()!=job['reference_selected_arrays'][task][key] for key,d in digest.items()):raise ValueError('Selected clean TRAIN no longer reproduces frozen cache')
            report['profiles'][profile]=dict(chunks=chunks,n=sum(c['n'] for c in chunks),synthetic_gray_frame_control=blank_result,
                preprocessing=transform.metadata(),reference_cache_exact=profile=='v31_reference')
            save(root/'report.json',report)
        if state_sha256(model)!=before:raise ValueError('SNN weights changed in a diagnostic')
        report.update(status='complete',weights_unchanged=True,completed_rows=done)
    except Exception as exc:
        report.update(status='partial' if isinstance(exc,TimeoutError) else 'failed',error=type(exc).__name__+': '+str(exc),completed_rows=done)
        (root/'failure.txt').write_text(traceback.format_exc())
    finally:save(root/'report.json',report)
    return report


def run(job,output,started):
    import torch
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise FileExistsError('Fresh layer audit output required')
    devices=torch.cuda.device_count()
    if not devices:raise RuntimeError('No actual GPU; no CPU fallback')
    deadline=started+job['wall_seconds']-300;save(root/'job.json',job);pending=list(job['tasks']);active=[];finished={};streams=[]
    try:
        while pending or active:
            while pending and len(active)<min(devices,2):
                task=pending.pop(0);device='cuda:'+str(len(active));stream=(root/(task+'.log')).open('w');streams.append(stream)
                process=subprocess.Popen([sys.executable,'-u','-m','vision.layer_audit','--job',str(root/'job.json'),'--task',task,'--device',device,
                    '--output',str(root/task),'--deadline',str(deadline)],stdout=stream,stderr=subprocess.STDOUT);active.append((task,process))
            ended=[]
            for task,process in active:
                if process.poll() is not None:
                    p=root/task/'report.json';finished[task]=json.loads(p.read_text()) if p.is_file() else dict(status='failed',error='Child exited before report')
                    ended.append((task,process))
            for item in ended:active.remove(item)
            if time.monotonic()>=deadline:break
            progress={}
            for task in job['tasks']:
                p=root/task/'progress.json'
                if p.exists():progress[task]=json.loads(p.read_text())
            save(root/'progress.json',dict(phase='layerwise_train_diagnostic',done=sum(p['done'] for p in progress.values()),
                total=sum(len(v)*6*len(job['profiles']) for v in job['selected_sources'].values()),remaining_seconds=max(0,deadline-time.monotonic()),
                condition=' | '.join(t+' '+str(p['done'])+'/'+str(p['total']) for t,p in progress.items()),snn_training=False));time.sleep(2)
    finally:
        for _,process in active:
            if process.poll() is None:process.terminate();process.wait()
        for stream in streams:stream.close()
    result=dict(schema='frozen_layer_train_audit_batch_v1',status='complete' if len(finished)==len(job['tasks']) and all(v['status']=='complete' for v in finished.values()) else 'partial',
        tasks=finished,snn_training=False,human_data_uploaded=False,job=job);save(root/'manifest.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--task',required=True);p.add_argument('--device',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args()
    r=run_task(json.loads(a.job.read_text()),a.task,a.device,a.output,a.deadline);raise SystemExit(0 if r['status']=='complete' else 2)
