"""Four separately identified frozen SNN cases after paired Conv3 learning.

Original/physical-initial/SG/class-STDP share only their unchanged Conv1/2.
The established pixel recipe, spatial summaries and full-route checks remain.
No training, classifier probability or human observations enter extraction.
Preserved parent vision/frozen_case_cache.py SHA256 eedb84360b0f1e70f072bc4d35be2f8496d7d227f2267c341ad6a1d8224fcd0f.
"""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import argparse
import copy
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import traceback
import numpy as np

from .threshold_sweep import save, sample_identity

LEVELS=(0.,.68,.74,.8,.86,.92)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def source_shard(source, count):
    if not source or not 1<=count<=2:raise ValueError('Canonical source and one/two workers required')
    return int.from_bytes(hashlib.sha256(source.encode()).digest()[:8],'little')%count


def bind_input(root, name, digest):
    from .checkpoints import file_sha256
    paths=sorted(p for p in Path(root).rglob(name) if p.is_file() and file_sha256(p)==digest)
    if not paths:raise ValueError('Required pinned input is absent: '+name)
    # Identical published copies are harmless; identity is the complete SHA.
    return paths[0]


def tasks_rows(canonical, manifests):
    result=[]
    for i,row in enumerate(canonical):
        for j,noise in enumerate(LEVELS):
            result.append(dict(split='train_augmented',row_index=i*len(LEVELS)+j,
                source_id=row['source_id'],label=row['label'],noise_level=noise,canonical_index=i))
    for split in ('test_clean','test_noisy'):
        for i,row in enumerate(manifests[split]):
            result.append(dict(split=split,row_index=i,source_id=row.source_id,label=row.label,
                               noise_level=row.noise_level,canonical_index=i))
    if len({(r['split'],r['row_index']) for r in result})!=len(result):raise ValueError('Duplicated cache row')
    return result


def training_input(row, noise, transform):
    from PIL import Image
    from .gray_noise import GrayNoise,corrupt,encode_jpeg
    with Image.open(row['path']) as image,Image.open(row['mask']) as mask:
        pixels,_,audit=corrupt(image.convert('RGB'),np.asarray(mask.convert('L')),
                             row['source_id'],GrayNoise(float(noise),'cumulative',42))
    encoded=encode_jpeg(pixels,95)
    with Image.open(io.BytesIO(encoded)) as image:spikes=transform(image)
    return spikes,dict(audit,kind='generated_visual_TRAIN',encoded_sha256=hashlib.sha256(encoded).hexdigest())


def run_shard(job,device,shard,count,output,deadline):
    import torch
    from PIL import Image
    from .config import get_task,resolve_roots
    from .data import task_manifests
    from .checkpoints import load_evaluation_checkpoint,state_sha256,file_sha256
    from .model import VisionModel
    from .homeostatic_controls import IncomingMassVisionModel
    from .frozen_cases import SharedFrozenExtractor,restore_learned_case
    from .training_settings import configure_training_thresholds
    from .preprocessing import S1Transform
    from .research_training import training_sources
    if not torch.cuda.is_available():raise RuntimeError('Actual CUDA required; no CPU extraction fallback')
    torch.cuda.set_device(torch.device(device));torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    task=job['tasks'][0];spec=get_task(task);data,weights=resolve_roots()
    trained_models={};trained_identities={};metadata_by_case={}
    if set(job['trained_cases'])!={'sg','class_stdp'}:raise ValueError('Both separately pinned paired learning arms required')
    for case in ('sg','class_stdp'):
        trained_spec=job['trained_cases'][case]
        net=bind_input('/kaggle/input','best.net',trained_spec['weight_sha256'])
        meta=bind_input('/kaggle/input','best.json',trained_spec['metadata_sha256'])
        trained,identity=restore_learned_case(net,meta,task,device,expected_metadata_sha256=trained_spec['metadata_sha256'])
        metadata=json.loads(meta.read_text())
        if (metadata['parameter_sha256']!=trained_spec['parameter_sha256'] or metadata['family']!=trained_spec['family']
                or metadata['channel_thresholds']!=job['fixed_channel_thresholds']
                or metadata['model_settings']!=job['model_settings'] or metadata['trained'] is not True):
            raise ValueError('Pinned trained arm/physical threshold identity differs')
        trained_models[case]=trained;metadata_by_case[case]=metadata
        trained_identities[case]=dict(identity,learning_arm=trained_spec['learning_arm'],learning_family=metadata['family'])
    metadata=metadata_by_case['sg']
    original=VisionModel();origin=load_evaluation_checkpoint(original,spec,weights,device)
    if (origin['checkpoint_sha256']!=job['expected_checkpoint_sha256'][task]
            or state_sha256(original)!=job['expected_initial_parameter_sha256']):
        raise ValueError('Original checkpoint/parameter identity differs')
    if metadata['model_settings']!=job['model_settings']:raise ValueError('Pinned physical activation changed')
    configure_training_thresholds(original,metadata['model_settings']);original.eval()
    physical=IncomingMassVisionModel().to(device);physical.load_state_dict(original.state_dict(),strict=True)
    configure_training_thresholds(physical,metadata['model_settings']);physical.eval()
    actual_thresholds=physical.configure_channel_thresholds(fraction=.5)
    if actual_thresholds!=metadata['channel_thresholds']:raise ValueError('Saved thresholds do not match frozen INITIAL weights')
    models=dict(original=original,physical_initial=physical,**trained_models)
    extractor=SharedFrozenExtractor(models)
    identities={name:dict(task=task,classes=list(spec.classes),parameter_sha256=state_sha256(model),
        checkpoint_sha256=origin['checkpoint_sha256'],profile='gray_background',
        model_settings=metadata['model_settings'],channel_threshold_sha256=None if name=='original' else actual_thresholds['sha256'])
        for name,model in models.items()}
    identities.update(trained_identities)
    manifests=task_manifests(spec,data);canonical=training_sources(data,spec)
    sources=[[r['source_id'],r['label'],file_sha256(r['path']),file_sha256(r['mask'])] for r in canonical]
    if fingerprint(sorted(sources))!=job['train_sources_digest'] or len(canonical)!=job['expected_train_sources']:
        raise ValueError('Canonical TRAIN source/mask pixels changed')
    for split in ('test_clean','test_noisy'):
        expected=job['reference_test'][split]
        if len(manifests[split])!=expected['n'] or sample_identity(manifests[split])!=expected['sample_order_sha256']:
            raise ValueError('Original TEST ordering changed')
    all_rows=tasks_rows(canonical,manifests)
    rows=[r for r in all_rows if source_shard(r['source_id'],count)==shard]
    transform=S1Transform('gray_background')
    report=dict(schema='paired_learning_feature_shard_v1',status='running',task=task,shard=shard,shard_count=count,
        device=device,gpu_name=torch.cuda.get_device_name(torch.device(device)),classes=list(spec.classes),models=identities,profile='gray_background',
        input_recipe='TRAIN: canonical PNG/mask,cumulative gray127,seed42,epoch0,JPEG95; TEST: unchanged original files',
        train_sources_digest=fingerprint(sorted(sources)),expected_rows=len(rows),completed_rows=0,
        geometry=[30,400,15,15],temporal_bins=30,representations=['global_sum','global_presence','regional_sum'],
        source_sharding='SHA256(canonical source ID) modulo worker count; every noise variant stays together',
        chunks=[],full_path_equality_checks=0,reference_test_rows_checked=0,snn_training=False,human_data_used=False,
        full_spatial_tensors_saved=False,preprocess_seconds=0.,forward_seconds=0.)
    pending=[];buffers={name:[] for name in models};processed=0
    def flush():
        if not pending:return
        stem=f'chunk_{processed-len(pending):05d}_{processed:05d}'
        arrays={name+'__'+kind:np.stack([v[kind] for v in values])
                for name,values in buffers.items() for kind in ('global_sum','regional_sum')}
        path=root/(stem+'.npz');metadata_path=root/(stem+'.json')
        np.savez_compressed(path,**arrays);save(metadata_path,pending)
        report['chunks'].append(dict(array=path.name,rows=metadata_path.name,n=len(pending),
            sha256=file_sha256(path),rows_sha256=file_sha256(metadata_path),bytes=path.stat().st_size))
        pending.clear()
        for values in buffers.values():values.clear()
        report['completed_rows']=processed;save(root/'cache_manifest.json',report)
    try:
        blank=transform(Image.new('L',(256,256),127)).to(device)
        values=extractor(blank,verify_full_paths=True)
        if any(v['global_sum'].any() for v in values.values()):raise ValueError('Gray blank produced sensory events')
        report['blank_events']=0
        # Each class/noise path is checked against full inference, rather than
        # trusting agreement on one blank or using labels during extraction.
        checked=set()
        for row in rows:
            if time.monotonic()>=deadline-10:raise TimeoutError('Five-minute save reserve reached')
            tick=time.monotonic()
            if row['split']=='train_augmented':
                item=canonical[row['canonical_index']]
                spikes,input_audit=training_input(item,row['noise_level'],transform)
                if item['label']!=row['label']:raise ValueError('TRAIN label/input order changed')
            else:
                item=manifests[row['split']][row['row_index']]
                digest=file_sha256(item.path)
                expected=job['reference_test'][row['split']]
                if digest!=expected['image_sha256'][row['row_index']]:raise ValueError('TEST image bytes changed')
                with Image.open(item.path) as image:spikes=transform(image)
                input_audit=dict(kind='original_TEST_file',image_sha256=digest,relative_path=item.relative_path)
            report['preprocess_seconds']+=time.monotonic()-tick
            key=(row['split'],row['label'],row['noise_level'])
            verify=key not in checked and (row['noise_level'] in (0.,.92))
            tick=time.monotonic();values=extractor(spikes.to(device),verify_full_paths=verify)
            report['forward_seconds']+=time.monotonic()-tick
            if verify:checked.add(key);report['full_path_equality_checks']+=1
            if row['split']!='train_augmented':
                expected=job['reference_test'][row['split']]['feature_sha256'][row['row_index']]
                for kind in ('global_sum','regional_sum'):
                    actual=hashlib.sha256(values['original'][kind].tobytes()).hexdigest()
                    if actual!=expected[kind]:raise ValueError('Original-weight TEST features do not reproduce: '+kind)
                report['reference_test_rows_checked']+=1
            for name in models:buffers[name].append(values[name])
            pending.append(dict(row,input=input_audit));processed+=1
            if len(pending)>=40:flush()
            if processed%40==0 or processed==len(rows):
                save(root/'progress.json',dict(status='running',task=task,phase='frozen_case_extraction',
                    done=processed,total=len(rows),condition=f'shard{shard}/{count} '+row['split'],
                    remaining_seconds=max(0,deadline-time.monotonic()),snn_training=False))
        flush();extractor.verify_weights_unchanged()
        report.update(status='complete',weights_unchanged=True,source_hashes_verified_at_read=True)
    except Exception as exc:
        flush();report.update(status='partial' if isinstance(exc,TimeoutError) else 'failed',error=type(exc).__name__+': '+str(exc))
        (root/'failure.txt').write_text(traceback.format_exc())
    finally:
        report['completed_rows']=processed;save(root/'cache_manifest.json',report)
    return report


def run(job,output,started):
    import torch
    if not torch.cuda.is_available():raise RuntimeError('No CUDA; no CPU fallback')
    if (job['operation']!='extract' or job['snn_training'] or job['human_data_uploaded']
            or job['tasks']!=['3class'] or job['cases']!=['original','physical_initial','sg','class_stdp'] or job.get('family')!='paired_learning_cache'
            or job.get('required_GPU_workers')!=2 or job.get('expected_rows')!=7380
            or job['preprocessing']!='gray_background'):
        raise ValueError('Only frozen, non-human feature extraction is allowed')
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    count=2;deadline=started+job['wall_seconds']-300
    if torch.cuda.device_count()<2:raise RuntimeError('Two real GPUs required for registered source-sharded extraction; no fallback')
    if count<1:raise RuntimeError('At least one actual GPU worker is required')
    save(root/'job.json',job);processes=[];logs=[];finished={}
    try:
        for shard in range(count):
            log=(root/f'shard{shard}.log').open('w');logs.append(log)
            command=[sys.executable,'-u','-m','vision.paired_learning_cache','--job',str(root/'job.json'),
                '--device',f'cuda:{shard}','--shard',str(shard),'--count',str(count),
                '--output',str(root/f'shard{shard}'),'--deadline',str(deadline)]
            processes.append((shard,subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)))
        while processes:
            for shard,process in list(processes):
                if process.poll() is not None:
                    path=root/f'shard{shard}/cache_manifest.json'
                    finished[str(shard)]=json.loads(path.read_text()) if path.is_file() else dict(status='failed',reason='worker ended before manifest')
                    processes.remove((shard,process))
            progress=[]
            for shard in range(count):
                path=root/f'shard{shard}/progress.json'
                if path.is_file():progress.append(json.loads(path.read_text()))
            save(root/'progress.json',dict(status='running',task=job['tasks'][0],phase='frozen_case_extraction',
                done=sum(p['done'] for p in progress),total=job['expected_rows'],remaining_seconds=max(0,deadline-time.monotonic()),
                condition=' | '.join(p['condition'] for p in progress),workers=count,snn_training=False))
            if time.monotonic()>=deadline:break
            if processes:time.sleep(2)
    finally:
        for _,process in processes:
            if process.poll() is None:process.terminate();process.wait(timeout=10)
        for log in logs:log.close()
    complete=len(finished)==count and all(v['status']=='complete' for v in finished.values())
    status='complete' if complete else 'failed' if any(v['status']=='failed' for v in finished.values()) else 'partial'
    result=dict(schema='paired_learning_feature_bank_v1',status=status,
        task=job['tasks'][0],job=job,shards=finished,worker_count=count,
        completed_rows=sum(v.get('completed_rows',0) for v in finished.values()),
        snn_training=False,human_data_uploaded=False,global_presence_available_as='global_sum>0')
    if complete and result['completed_rows']!=job['expected_rows']:raise ValueError('Full fixed-weight cache coverage differs')
    save(root/'manifest.json',result)
    save(root/'progress.json',dict(status=status,task=job['tasks'][0],phase='frozen_case_extraction_finished',
        done=result['completed_rows'],total=job['expected_rows'],workers=count,cases=4,snn_training=False))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('job','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',required=True);p.add_argument('--shard',type=int,required=True)
    p.add_argument('--count',type=int,required=True);p.add_argument('--deadline',type=float,required=True)
    a=p.parse_args();value=run_shard(json.loads(a.job.read_text()),a.device,a.shard,a.count,a.output,a.deadline)
    raise SystemExit(0 if value['status']=='complete' else 2)
