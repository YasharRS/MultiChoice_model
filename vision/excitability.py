"""Frozen-weight threshold variants with the same three convolution/pooling stages."""
from __future__ import annotations
from pathlib import Path
import argparse,hashlib,io,json,subprocess,sys,time,traceback
import numpy as np
from .threshold_sweep import save,threshold_summaries


def raw_variants(model,spikes,thresholds1,thresholds2):
    """Reuse preceding convolutions, never alter weights or initial spike padding."""
    from SpykeTorch import functional as sf
    from .model import first_crossing_events
    inputs=sf.pad(spikes.float(),(2,2,2,2),0);raw1=model.conv1(inputs)
    for t1 in thresholds1:
        wave1=sf.fire(raw1,t1);input2=sf.pad(sf.pooling(wave1,7,6),(1,1,1,1));raw2=model.conv2(input2)
        count1=int(first_crossing_events(wave1).sum())
        for t2 in thresholds2:
            wave2=sf.fire(raw2,t2);input3=sf.pad(sf.pooling(wave2,2,2),(2,2,2,2));raw3=model.conv3(input3)
            yield t1,t2,raw3,dict(layer1_events=count1,layer2_events=int(first_crossing_events(wave2).sum()))


def case_id(t1,t2,t3):return f'c1-{t1:g}-c2-{t2:g}-c3-{t3:g}'.replace('.','p')


def train_images(job,task):
    from PIL import Image
    from .config import TASKS,resolve_roots
    from .data import task_manifests
    from .research_training import training_sources
    from .noisy_train_cache import existing_noisy_lookup,noise_spec
    from .gray_noise import corrupt,encode_jpeg
    from .checkpoints import file_sha256
    data,_=resolve_roots();spec=TASKS[task];audit=job['training_audit']['tasks'][task]
    clean=task_manifests(spec,data)['train_clean'];canonical=training_sources(data,spec)
    existing=existing_noisy_lookup(data,spec,audit) if task=='4class' else None
    for item in job['selected_sources'][task]:
        row=clean[item['source_index']];source=canonical[item['source_index']]
        if (row.source_id,row.label)!=(item['source_id'],item['label']) or row.source_id in audit['forbidden_source_ids']:raise ValueError('TRAIN source order/leakage differs')
        if file_sha256(source['path'])!=item['source_sha256'] or file_sha256(source['mask'])!=item['mask_sha256']:raise ValueError('TRAIN source/mask changed')
        for level in (0.,*audit['noise_levels']):
            if level==0:
                with Image.open(row.path) as im:image=im.copy()
                provenance=dict(kind='original_clean_TRAIN',sha256=file_sha256(row.path))
            elif existing is not None:
                path=existing[row.source_id,level]
                with Image.open(path) as im:image=im.copy()
                provenance=dict(kind='existing_noisy_TRAIN',sha256=file_sha256(path))
            else:
                with Image.open(source['path']) as im,Image.open(source['mask']) as mask:
                    gray,_,provenance=corrupt(im,np.asarray(mask.convert('L')),row.source_id,noise_spec(level,audit['generator']))
                encoded=encode_jpeg(gray,95)
                with Image.open(io.BytesIO(encoded)) as im:image=im.copy()
                provenance=dict(provenance,kind='generated_noisy_TRAIN',encoded_sha256=hashlib.sha256(encoded).hexdigest())
            yield image,dict(source_id=row.source_id,label=row.label,source_index=item['source_index'],noise_level=level,split='train_augmented',input=provenance)


def run_task(job,task,device,output,deadline):
    import torch
    from PIL import Image
    from .config import TASKS,resolve_roots
    from .model import VisionModel
    from .preprocessing import S1Transform
    from .checkpoints import load_evaluation_checkpoint,state_sha256,file_sha256
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise FileExistsError('Fresh excitability output required')
    if not torch.cuda.is_available():raise RuntimeError('Actual CUDA required; no CPU fallback')
    torch.cuda.set_device(torch.device(device));torch.set_num_threads(1)
    _,weights=resolve_roots();model=VisionModel();checkpoint=load_evaluation_checkpoint(model,TASKS[task],weights,device);before=state_sha256(model)
    audit=job['training_audit']['tasks'][task]
    if checkpoint['checkpoint_sha256']!=audit['checkpoint_sha256'] or before!=audit['parameter_sha256']:raise ValueError('Original weights changed')
    transform=S1Transform('gray_background');grid=job['threshold_grid'];cases={case_id(a,b,c):dict(conv1_t=a,conv2_t=b,conv3_t=c) for a in grid['conv1'] for b in grid['conv2'] for c in grid['conv3']}
    report=dict(schema='frozen_excitability_train_v1',status='starting',task=task,classes=list(TASKS[task].classes),checkpoint=checkpoint,
        parameter_sha256=before,profile='gray_background',cases=cases,chunks=[],snn_training=False,human_data_used=False,planned_rows=len(job['selected_sources'][task])*6)
    buffers={};rows=[];done=0;digest={key:hashlib.sha256() for key in job['default_gray_arrays'][task]}
    def flush():
        if not rows:return
        start=done-len(rows);p=root/f'chunk_{start:04d}.npz';metadata=p.with_suffix('.json')
        np.savez_compressed(p,**{name:np.stack(values) for name,values in buffers.items()});save(metadata,rows)
        report['chunks'].append(dict(array=p.name,sha256=file_sha256(p),rows=metadata.name,rows_sha256=file_sha256(metadata),start=start,n=len(rows)))
        rows.clear();buffers.clear();report['completed_rows']=done;save(root/'report.json',report)
    try:
        with torch.no_grad():
            blank=transform(Image.new('L',(256,256),127)).to(device);blank_counts={}
            for a,b,raw,_ in raw_variants(model,blank,grid['conv1'],grid['conv2']):
                for c,arrays in threshold_summaries(raw,grid['conv3']).items():blank_counts[case_id(a,b,float(c))]=int(arrays['global_sum'].sum())
        if any(blank_counts.values()):raise ValueError('A positive-threshold variant creates blank-image spikes')
        report['synthetic_gray_blank_events']=blank_counts
        for image,row in train_images(job,task):
            if time.monotonic()>=deadline:raise TimeoutError('Excitability sweep save reserve reached')
            row['upstream_activity']={}
            with torch.no_grad():
                spikes=transform(image).to(device)
                for a,b,raw,stats in raw_variants(model,spikes,grid['conv1'],grid['conv2']):
                    row['upstream_activity'][f'{a:g}/{b:g}']=stats
                    for c,arrays in threshold_summaries(raw,grid['conv3']).items():
                        name=case_id(a,b,float(c))
                        for kind,value in arrays.items():buffers.setdefault(name+'_'+kind,[]).append(value)
                        if a==10 and b==60 and float(c) in (.5,2.):
                            for kind,value in arrays.items():digest[f't{float(c):g}_'+kind].update(np.ascontiguousarray(value).tobytes())
            done+=1;rows.append(row)
            if len(rows)>=20:flush()
            if done%6==0 or done==report['planned_rows']:save(root/'progress.json',dict(phase='frozen_excitability_train',done=done,total=report['planned_rows'],
                condition=task,remaining_seconds=max(0,deadline-time.monotonic()),snn_training=False))
        flush()
        if any(d.hexdigest()!=job['default_gray_arrays'][task][key] for key,d in digest.items()):raise ValueError('Default thresholds do not reproduce archived gray profile')
        if state_sha256(model)!=before:raise ValueError('Convolution weights changed')
        report.update(status='complete',weights_unchanged=True,default_forward_exact=True,completed_rows=done)
    except Exception as exc:
        flush();report.update(status='partial' if isinstance(exc,TimeoutError) else 'failed',error=type(exc).__name__+': '+str(exc),completed_rows=done)
        (root/'failure.txt').write_text(traceback.format_exc())
    finally:save(root/'report.json',report)
    return report


def run(job,output,started):
    import torch
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise FileExistsError('Fresh excitability batch required')
    count=torch.cuda.device_count()
    if not count:raise RuntimeError('No actual GPU; no CPU fallback')
    save(root/'job.json',job);deadline=started+job['wall_seconds']-300;pending=list(job['tasks']);active=[];finished={};streams=[]
    try:
        while pending or active:
            while pending and len(active)<min(count,2):
                task=pending.pop(0);stream=(root/(task+'.log')).open('w');streams.append(stream);device='cuda:'+str(len(active))
                process=subprocess.Popen([sys.executable,'-u','-m','vision.excitability','--job',str(root/'job.json'),'--task',task,'--device',device,
                    '--output',str(root/task),'--deadline',str(deadline)],stdout=stream,stderr=subprocess.STDOUT);active.append((task,process))
            ended=[]
            for task,process in active:
                if process.poll() is not None:
                    p=root/task/'report.json';finished[task]=json.loads(p.read_text()) if p.is_file() else dict(status='failed',error='Worker exited before report');ended.append((task,process))
            for item in ended:active.remove(item)
            if time.monotonic()>=deadline:break
            progress={}
            for task in job['tasks']:
                p=root/task/'progress.json'
                if p.exists():progress[task]=json.loads(p.read_text())
            save(root/'progress.json',dict(phase='frozen_excitability_train',done=sum(p['done'] for p in progress.values()),
                total=sum(len(v)*6 for v in job['selected_sources'].values()),condition=' | '.join(t+' '+str(p['done'])+'/'+str(p['total']) for t,p in progress.items()),
                remaining_seconds=max(0,deadline-time.monotonic()),snn_training=False));time.sleep(2)
    finally:
        for _,p in active:
            if p.poll() is None:p.terminate();p.wait()
        for stream in streams:stream.close()
    result=dict(schema='frozen_excitability_train_batch_v1',status='complete' if len(finished)==len(job['tasks']) and all(r['status']=='complete' for r in finished.values()) else 'partial',
        tasks=finished,snn_training=False,human_data_uploaded=False,job=job);save(root/'manifest.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--task',required=True);p.add_argument('--device',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args()
    r=run_task(json.loads(a.job.read_text()),a.task,a.device,a.output,a.deadline);raise SystemExit(0 if r['status']=='complete' else 2)
