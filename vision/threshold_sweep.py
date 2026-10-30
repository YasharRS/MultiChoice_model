"""Frozen Conv3 firing-threshold caches; no new noise, fitting or SNN updates."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import hashlib,json,time
import numpy as np


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');temporary.replace(path)


def sample_identity(rows):
    values=[[r.relative_path,r.label,r.source_id,r.noise_level] if hasattr(r,'relative_path') else
            [r['relative_path'],r['label'],r['source_id'],r['noise_level']] for r in rows]
    return hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()


def threshold_summaries(raw,thresholds=(.5,1.,2.,4.)):
    import torch
    from SpykeTorch import functional as sf
    from .model import first_crossing_events
    if tuple(raw.shape)!=(30,400,15,15):raise ValueError('Expected reference Conv3 geometry')
    if len(set(thresholds))!=len(thresholds) or any(not np.isfinite(t) or t<=0 for t in thresholds):raise ValueError('Distinct positive thresholds required')
    result={}
    with torch.no_grad():
        for threshold in thresholds:
            wave=sf.fire(raw,threshold)
            events=first_crossing_events(wave)
            # Reduce on the GPU before transferring summaries. No full spatial
            # cube crosses to CPU or is saved for each additional threshold.
            regions=events.reshape(30,400,3,5,3,5).sum(dim=(3,5))
            if bool((events.sum(dim=0)>1).any()) or bool((regions>25).any()):raise ValueError('A spatial neuron fired more than once')
            totals=regions.sum(dim=(-2,-1))
            if bool((totals>225).any()):raise ValueError('Global first-event counts exceed spatial population')
            result[f'{threshold:g}']=dict(regional_sum=regions.to(torch.uint8).cpu().numpy(),global_sum=totals.cpu().numpy().astype(np.uint16))
    return result


def run(job,output,started):
    import torch
    from PIL import Image
    from .checkpoints import file_sha256,load_evaluation_checkpoint,state_sha256
    from .config import TASKS,resolve_roots
    from .data import task_manifests
    from .model import VisionModel,first_crossing_events
    from .preprocessing import S1Transform
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise FileExistsError('Fresh threshold-cache output required')
    if not torch.cuda.is_available():raise RuntimeError('No CUDA; no silent CPU fallback')
    torch.set_num_threads(2)
    report=dict(schema='frozen_threshold_cache_v1',status='starting',tasks={},job=job,snn_training=False,human_data_used=False,
        geometry=[30,400,15,15],thresholds=job['thresholds'],profile='v31_reference',full_spatial_tensors_saved=False,
        global_presence_available_as='global_sum > 0')
    data_root,weights=resolve_roots();transform=S1Transform('v31_reference');report['preprocessing']=transform.metadata()
    try:
        for task in job['tasks']:
            spec=TASKS[task];model=VisionModel();checkpoint=load_evaluation_checkpoint(model,spec,weights,'cuda')
            expected=job['reference_arrays'][task]
            if checkpoint['checkpoint_sha256']!=job['expected_checkpoint_sha256'][task] or checkpoint['parameter_sha256']!=expected['parameter_sha256']:
                raise ValueError('Original SNN checkpoint/parameter hash differs')
            before=state_sha256(model);record=dict(checkpoint=checkpoint,classes=list(spec.classes),splits={})
            report['tasks'][task]=record
            for split,rows in task_manifests(spec,data_root).items():
                if len(rows)!=spec.expected_counts[split] or sample_identity(rows)!=expected['splits'][split]['sample_order_sha256']:
                    raise ValueError('Image/class/noise ordering differs from original cache')
                folder=root/task/split;folder.mkdir(parents=True);save(folder/'samples.json',[asdict(r) for r in rows])
                hashes=[];global_hash=hashlib.sha256();regional_hash=hashlib.sha256();chunks=[];layer_totals=[]
                activity={f'{t:g}':dict(zero_images=0,events=0) for t in job['thresholds']}
                buffers={key:[] for key in activity}
                def flush(stop):
                    if not any(buffers.values()):return
                    n=len(next(iter(buffers.values())));arrays={}
                    for key,values in buffers.items():
                        for representation in ('regional_sum','global_sum'):
                            arrays['t'+key.replace('.','p')+'_'+representation]=np.stack([v[representation] for v in values])
                    path=folder/f'chunk_{stop-n:04d}_{stop:04d}.npz';np.savez_compressed(path,**arrays)
                    chunks.append(dict(path=path.relative_to(root).as_posix(),start=stop-n,stop=stop,sha256=file_sha256(path),bytes=path.stat().st_size))
                    for values in buffers.values():values.clear()
                for i,row in enumerate(rows):
                    if time.monotonic()>=started+job['wall_seconds']-300:raise TimeoutError('Five-minute save reserve reached')
                    with Image.open(row.path) as image:
                        if image.size!=(256,256):raise ValueError('Original image size differs')
                        with torch.no_grad():trace=model.intermediate(transform(image).to('cuda'))
                    summaries=threshold_summaries(trace[3][0],job['thresholds'])
                    # The reference threshold must reproduce the archived arrays
                    # exactly before any new threshold may supply model evidence.
                    baseline=summaries['2'];global_hash.update(np.ascontiguousarray(baseline['global_sum']).tobytes())
                    regional_hash.update(np.ascontiguousarray(baseline['regional_sum']).tobytes())
                    layer_totals.append([int(first_crossing_events(trace[layer][1]).sum().item()) for layer in (1,2)])
                    for key,value in summaries.items():
                        buffers[key].append(value);events=int(value['global_sum'].sum())
                        activity[key]['zero_images']+=int(events==0);activity[key]['events']+=events
                    hashes.append(file_sha256(row.path))
                    if (i+1)%100==0 or i+1==len(rows):
                        flush(i+1);p=dict(phase='threshold_extraction',task=task,condition=split,done=i+1,total=len(rows),
                            remaining_seconds=max(0,started+job['wall_seconds']-300-time.monotonic()),snn_training=False)
                        save(root/'progress.json',p);print('VISION_THRESHOLD '+json.dumps(p,separators=(',',':')),flush=True)
                baseline_checks={name:digest.hexdigest()==expected['splits'][split][name+'_sha256'] for name,digest in (('global_sum',global_hash),('regional_sum',regional_hash))}
                if not all(baseline_checks.values()):raise ValueError('Threshold 2 does not exactly reproduce archived reference arrays')
                save(folder/'input_diagnostics.json',dict(image_sha256=hashes,early_layer_events=layer_totals))
                record['splits'][split]=dict(n=len(rows),chunks=chunks,activity=activity,baseline_checks=baseline_checks,sample_order_sha256=sample_identity(rows))
                save(root/'threshold_manifest.json',report)
            if before!=state_sha256(model):raise ValueError('Frozen SNN parameters changed')
            record.update(parameter_sha256=before,weights_unchanged=True)
            del model;torch.cuda.empty_cache()
        report['status']='complete'
    except Exception as exc:
        import traceback
        report.update(status='partial' if isinstance(exc,TimeoutError) else 'failed',error=type(exc).__name__+': '+str(exc))
        (root/'failure.txt').write_text(traceback.format_exc())
    finally:
        report['elapsed_seconds']=time.monotonic()-started
        report['files']={p.relative_to(root).as_posix():dict(bytes=p.stat().st_size,sha256=file_sha256(p)) for p in root.rglob('*') if p.is_file() and p.name!='threshold_manifest.json'}
        save(root/'threshold_manifest.json',report)
    return report
