"""Evaluation-only frozen activation features from the original clean/noisy TEST."""
from __future__ import annotations
import argparse,time,traceback
from pathlib import Path
from dataclasses import asdict
import numpy as np
from .threshold_sweep import save,sample_identity,threshold_summaries


def run_task(job,task,device,output,deadline):
    import torch
    from PIL import Image
    from .config import TASKS,resolve_roots
    from .model import VisionModel
    from .preprocessing import S1Transform
    from .data import task_manifests
    from .checkpoints import load_evaluation_checkpoint,state_sha256,file_sha256
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise FileExistsError('Fresh TEST cache required')
    if not torch.cuda.is_available():raise RuntimeError('Actual CUDA required; no CPU fallback')
    torch.cuda.set_device(torch.device(device));torch.set_num_threads(1);data,weights=resolve_roots();spec=TASKS[task]
    model=VisionModel();checkpoint=load_evaluation_checkpoint(model,spec,weights,device);before=state_sha256(model);activation=job['activation_settings'][task];threshold=job['thresholds_by_task'][task][0]
    if checkpoint['checkpoint_sha256']!=job['expected_checkpoint_sha256'][task] or before!=job['training_audit']['tasks'][task]['parameter_sha256']:raise ValueError('Original SNN checkpoint differs')
    model.conv1_t=activation['conv1_t'];model.conv2_t=activation['conv2_t'];model.conv3_t=threshold;transform=S1Transform('gray_background')
    report=dict(schema='frozen_activation_test_task_v1',status='starting',task=task,classes=list(spec.classes),checkpoint=checkpoint,parameter_sha256=before,
        profile='gray_background',activation_settings=activation,thresholds=[threshold],splits={},snn_training=False,human_data_used=False,test_used_for_selection=False)
    completed=0
    try:
        with torch.no_grad():blank=model.extract_conv3(transform(Image.new('L',(256,256),127)).to(device)).potentials
        if threshold_summaries(blank,[threshold])[f'{threshold:g}']['global_sum'].any():raise ValueError('Gray blank produces activity')
        report['gray_blank_events']=0
        manifests=task_manifests(spec,data)
        for split in ('test_clean','test_noisy'):
            rows=manifests[split];expected=job['expected_test'][task][split]
            if len(rows)!=expected['n'] or sample_identity(rows)!=expected['sample_order_sha256']:raise ValueError('Original TEST identity/order differs')
            folder=root/split;folder.mkdir();save(folder/'samples.json',[asdict(r) for r in rows]);record=dict(n=len(rows),chunks=[],image_sha256=[]);report['splits'][split]=record
            buffers=[]
            def flush(stop):
                if not buffers:return
                p=folder/f'chunk_{stop-len(buffers):04d}_{stop:04d}.npz'
                np.savez_compressed(p,**{name:np.stack([r[name] for r in buffers]) for name in ('global_sum','regional_sum')})
                record['chunks'].append(dict(path=p.relative_to(root).as_posix(),start=stop-len(buffers),stop=stop,bytes=p.stat().st_size,sha256=file_sha256(p)));buffers.clear();save(root/'cache_manifest.json',report)
            for index,row in enumerate(rows):
                if time.monotonic()>=deadline:raise TimeoutError('Five-minute save reserve reached')
                digest=file_sha256(row.path)
                if digest!=expected['image_sha256'][index]:raise ValueError('TEST pixel file differs from original reference extraction')
                with Image.open(row.path) as image,torch.no_grad():raw=model.extract_conv3(transform(image).to(device)).potentials
                buffers.append(threshold_summaries(raw,[threshold])[f'{threshold:g}']);record['image_sha256'].append(digest);completed+=1
                if len(buffers)>=100 or index+1==len(rows):flush(index+1)
                if completed%60==0 or index+1==len(rows):save(root/'progress.json',dict(phase='activation_test_extraction',done=completed,total=job['cache_expected_rows'][task],condition=split,remaining_seconds=max(0,deadline-time.monotonic())))
            if record['image_sha256']!=expected['image_sha256']:raise ValueError('TEST image order/hash differs')
        if state_sha256(model)!=before:raise ValueError('Convolution weights changed')
        report.update(status='complete',weights_unchanged=True,completed_rows=completed)
    except Exception as exc:
        report.update(status='partial' if isinstance(exc,TimeoutError) else 'failed',error=type(exc).__name__+': '+str(exc),completed_rows=completed);(root/'failure.txt').write_text(traceback.format_exc())
    finally:save(root/'cache_manifest.json',report)
    return report


def run(job,output,started):
    from .noisy_train_cache import run as parallel
    return parallel(job,output,started,worker_module='vision.activation_test_cache')


if __name__=='__main__':
    from .threshold_sweep import save
    import json
    p=argparse.ArgumentParser()
    for name in ('job','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',required=True);p.add_argument('--device',required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args()
    r=run_task(json.loads(a.job.read_text()),a.task,a.device,a.output,a.deadline);raise SystemExit(0 if r['status']=='complete' else 2)
