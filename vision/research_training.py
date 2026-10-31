"""Budgeted, TRAIN-only masked-noise learning with frozen Conv1/2.

Both learning rules see identical folds, pixel masks, source order and noise
schedule. Checkpoint selection uses a clean-TRAIN diagnostic readout evaluated
on a disjoint TRAIN-source validation subset, never behavioral/visual TEST.
"""
from __future__ import annotations
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib,io,json,random,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .config import get_task,resolve_roots,EVAL_NOISE_LEVELS
from .data import task_manifests
from .checkpoints import load_evaluation_checkpoint,state_sha256,file_sha256
from .model import VisionModel
from .preprocessing import S1Transform
from .gray_noise import GrayNoise,corrupt,encode_jpeg
from .reward import RewardLearning,assign_channels
from .training_settings import configure_training_thresholds

def save_json(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(value,indent=2,allow_nan=False));temporary.replace(path)

def rank(value,seed):return hashlib.sha256(f'{seed}|{value}'.encode()).hexdigest()

def training_sources(data,spec):
    manifest=task_manifests(spec,data);lookup={}
    for path in (Path(data)/'maps').rglob('*-map.png'):lookup.setdefault(path.name,[]).append(path)
    result=[]
    for item in manifest['train_clean']:
        stem=item.source_id.split('/',1)[1];masks=lookup.get(stem+'-map.png',[])
        if not masks:raise ValueError('Missing foreground mask for '+item.source_id)
        if len(masks)>1 and len({file_sha256(p) for p in masks})>1:raise ValueError('Ambiguous masks for '+item.source_id)
        source=Path(item.path)
        # Pear TRAIN contains JPEG -0.00 derivatives. Prefer the matching clean
        # PNG from the TRAIN-noisy source collection when it is available.
        if source.suffix.lower()!='.png' or source.stem!=stem:
            original=Path(data)/spec.data_subdir/'train_noisy'/item.class_name/(stem+'.png')
            if original.is_file():source=original
        result.append(dict(source_id=item.source_id,label=item.label,path=str(source),mask=str(masks[0]),original_manifest_path=item.path))
    return result

def split_sources(rows,k,seed):
    fit=[];validation=[]
    for c in range(k):
        group=sorted([r for r in rows if r['label']==c],key=lambda r:rank(r['source_id'],seed))
        cut=int(np.ceil(.2*len(group)));validation.extend(group[:cut]);fit.extend(group[cut:])
    return fit,validation

def audit_sources(job,output,started):
    data,_=resolve_roots();output=Path(output);output.mkdir(parents=True,exist_ok=True);report=dict(status='complete',tasks={},snn_training=False,human_data_uploaded=False)
    deadline=started+job['wall_seconds']-300
    for task in job['tasks']:
        rows=training_sources(data,get_task(task));entries=[];formats=Counter();original_formats=Counter()
        for i,row in enumerate(rows):
            if time.monotonic()>=deadline:raise TimeoutError('CPU source-audit budget')
            with Image.open(row['path']) as image,Image.open(row['mask']) as mask,Image.open(row['original_manifest_path']) as original:
                if image.size!=mask.size or np.asarray(mask).max()==0:raise ValueError('Invalid canonical source/mask '+row['source_id'])
                formats[f"{row['label']}:{image.format}"]+=1;original_formats[f"{row['label']}:{original.format}"]+=1
            entries.append(dict(row,source_sha256=file_sha256(row['path']),mask_sha256=file_sha256(row['mask'])))
            if i%100==0:print('RESEARCH_AUDIT '+json.dumps(dict(task=task,done=i,total=len(rows))),flush=True)
        save_json(output/(task+'_sources.json'),entries)
        report['tasks'][task]=dict(count=len(entries),canonical_formats=dict(formats),original_formats=dict(original_formats),
            canonical_png_aliases=sum(r['path']!=r['original_manifest_path'] for r in rows))
    save_json(output/'source_audit.json',report);return report

def balanced_subset(rows,k,n,seed):
    return [r for c in range(k) for r in sorted((r for r in rows if r['label']==c),key=lambda r:rank(r['source_id'],seed))[:n]]

class Inputs:
    def __init__(self,profile,seed):self.transform=S1Transform(profile);self.seed=seed;self.hashes={}
    def __call__(self,row,level,epoch=0):
        with Image.open(row['path']) as image,Image.open(row['mask']) as mask:
            source_format=image.format
            rgb=image.convert('RGB');m=np.asarray(mask.convert('L'))
            pixels,selected,audit=corrupt(rgb,m,row['source_id'],GrayNoise(float(level),'cumulative',self.seed+epoch))
        encoded=encode_jpeg(pixels,95)
        with Image.open(io.BytesIO(encoded)) as image:spikes=self.transform(image)
        if row['source_id'] not in self.hashes:
            self.hashes[row['source_id']]=dict(source_sha256=file_sha256(row['path']),mask_sha256=file_sha256(row['mask']),source_path=row['path'],mask_path=row['mask'],source_format=source_format,
                canonical_png_alias=row['path']!=row['original_manifest_path'])
        return spikes,row['label'],audit

@torch.no_grad()
def features(model,loader,rows,level,deadline,progress):
    values=[];labels=[]
    for i,row in enumerate(rows):
        if time.monotonic()>deadline:raise TimeoutError('Feature/validation work budget')
        spikes,label,_=loader(row,level);activity=model.extract_conv3(spikes.to('cuda'))
        values.append(activity.events.sum(dim=(0,2,3)).cpu().numpy());labels.append(label)
        if i%20==0:progress(phase='training_diagnostic',done=i,total=len(rows),noise=level)
    return np.asarray(values,dtype=np.float64),np.asarray(labels)

def diagnostic(model,loader,probe,validation,deadline,progress):
    from sklearn.linear_model import RidgeClassifier
    x,y=features(model,loader,probe,0.,deadline,progress)
    classifier=RidgeClassifier(alpha=10.,fit_intercept=False,solver='lsqr',tol=1e-5)
    classifier.fit(x,y);records=[]
    for level in (0.,*EVAL_NOISE_LEVELS):
        z,truth=features(model,loader,validation,level,deadline,progress);score=classifier.decision_function(z)
        unique=(score==score.max(axis=1,keepdims=True)).sum(axis=1)==1
        predicted=score.argmax(axis=1);recall=[float(np.mean((predicted[truth==c]==c)&unique[truth==c])) for c in range(len(classifier.classes_))]
        records.append(dict(noise=level,balanced_accuracy=float(np.mean(recall)),recall=recall,zero_activity=int(np.sum(z.sum(axis=1)==0)),n=len(truth)))
    return dict(score=float(np.mean([r['balanced_accuracy'] for r in records])),records=records,
                scope='TRAIN-source validation; diagnostic sum-event Ridge, not the Wang connector; no TEST selection')

def run(job,output,started=None):
    if not torch.cuda.is_available():raise RuntimeError('GPU training requires an actual CUDA device')
    started=time.monotonic() if started is None else started;deadline=started+job['wall_seconds']-300
    output=Path(output);output.mkdir(parents=True,exist_ok=True);seed=int(job['seed']);k=int(job['tasks'][0][0])
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    data,weights=resolve_roots();spec=get_task(job['tasks'][0]);all_rows=training_sources(data,spec)
    fit,validation=split_sources(all_rows,k,seed=0);probe=balanced_subset(fit,k,20,0);check=balanced_subset(validation,k,10,0)
    loader=Inputs(job['preprocessing'],42);model=VisionModel();origin=load_evaluation_checkpoint(model,spec,weights,'cuda')
    initial_settings=configure_training_thresholds(model,job.get('training_initial_model_settings'))
    frozen_settings={name:initial_settings[name] for name in ('conv1_t','conv2_t')}
    frozen={str(i):hashlib.sha256(getattr(model,f'conv{i}').weight.detach().cpu().numpy().tobytes()).hexdigest() for i in (1,2)}
    report=dict(schema='noise_learning_v1',status='starting',job=job,checkpoint_origin=origin,frozen_layers=frozen,training_count=len(fit),validation_count=len(validation),
        source_split_sha256=rank('|'.join(sorted(r['source_id'] for r in fit)),0),validation_sources=[r['source_id'] for r in check],
        human_data_used=False,test_selection=False,epochs=[],snn_training=True,geometry=[30,400,15,15],seed=seed,
        initial_model_settings=initial_settings,frozen_lower_layer_thresholds=frozen_settings,
        initial_activation_explicit=job.get('training_initial_model_settings') is not None)
    def progress(**detail):
        p=dict(task=spec.task_id,family=job['family'],elapsed_seconds=time.monotonic()-started,remaining_seconds=max(0,deadline-time.monotonic()),**detail)
        save_json(output/'progress.json',p);print('VISION_TRAIN '+json.dumps(p,separators=(',',':')),flush=True)
    def snapshot(name,extra):
        memo={};state={}
        for key,value in model.state_dict().items():
            identity=(value.data_ptr(),tuple(value.shape),tuple(value.stride()),value.dtype)
            if identity not in memo:memo[identity]=value.detach().cpu()
            state[key]=memo[identity]
        path=output/(name+'.net');temp=path.with_suffix('.net.tmp');torch.save(state,temp);temp.replace(path)
        metadata=output/(name+'.json');value=dict(task=spec.task_id,classes=list(spec.classes),family=job['family'],preprocessing=job['preprocessing'],geometry=[30,400,15,15],
            seed=seed,weight_sha256=file_sha256(path),parameter_sha256=state_sha256(model),frozen_layers=frozen,**extra)
        value['model_settings']={f'conv{i}_t':getattr(model,f'conv{i}_t') for i in (1,2,3)}
        value['cursor']=dict(cursor);value['noise_protocol']=dict(gray=127,jpeg_quality=95,mask_mode='cumulative',mask_seed=42,
            curriculum='epoch0: 0,0,0,.68,.74,.80; epoch1: 0,0,.68,.74,.80,.86; later: 0,.68,.74,.80,.86,.92')
        save_json(metadata,value)
    policy=None;best=-float('inf');stale=0;cursor=dict(epoch=0,next_position=0)
    snapshot('initial',dict(training_updates=0))
    try:
        x,y=features(model,loader,probe,0.,deadline,progress)
        means=np.stack([x[y==c].mean(axis=0) for c in range(k)])
        mapping=assign_channels(means,seed);ap=job.get('learning_rate',.004)
        policy=RewardLearning(model,mapping,family=job['family'],ap=ap,an=-.75*ap)
        baseline=diagnostic(model,loader,probe,check,deadline,progress);report['initial_diagnostic']=baseline;best=baseline['score']
        snapshot('best',dict(epoch=-1,training_updates=0,diagnostic=baseline,policy=policy.metadata()))
        for epoch in range(job.get('max_epochs',30)):
            if time.monotonic()>deadline-30:raise TimeoutError('No time for a new complete training epoch')
            from .training import BalancedInterleavedSampler
            sampler=BalancedInterleavedSampler([r['label'] for r in fit],seed);sampler.set_epoch(epoch);order=list(sampler)
            schedule=(0.,0.,0.,.68,.74,.8) if epoch==0 else (0.,0.,.68,.74,.8,.86) if epoch==1 else (0.,*EVAL_NOISE_LEVELS)
            positions=Counter();levels=[]
            for index in order:
                label=fit[index]['label'];levels.append(schedule[(positions[label]+epoch)%6]);positions[label]+=1
            before=Counter(policy.totals);waiting=0.;tick=time.monotonic();last=0
            def prepared(position):
                row=fit[order[position]];level=levels[position]
                return loader(row,level,epoch)
            with ThreadPoolExecutor(max_workers=2) as pool:
                pending={i:pool.submit(prepared,i) for i in range(min(3,len(order)))}
                for position in range(len(order)):
                    if time.monotonic()>deadline-20:raise TimeoutError('Training work budget; last weights preserved')
                    wait=time.monotonic();spikes,label,audit=pending.pop(position).result();waiting+=time.monotonic()-wait
                    nxt=position+3
                    if nxt<len(order):pending[nxt]=pool.submit(prepared,nxt)
                    policy.step(spikes.to('cuda'),label)
                    cursor.update(epoch=epoch,next_position=position+1)
                    if time.monotonic()-last>=10:
                        progress(phase='training',epoch=epoch,done=position+1,total=len(order),policy_counts=dict(policy.totals));last=time.monotonic()
                    if (position+1)%100==0:
                        snapshot('last',dict(epoch=epoch,next_position=position+1,policy=policy.metadata(),incomplete_epoch=True))
            stats=dict(policy.totals-before);policy.adapt(stats)
            for i in (1,2):
                digest=hashlib.sha256(getattr(model,f'conv{i}').weight.detach().cpu().numpy().tobytes()).hexdigest()
                if digest!=frozen[str(i)]:raise ValueError('Frozen lower-layer weights changed')
                if getattr(model,f'conv{i}_t')!=frozen_settings[f'conv{i}_t']:raise ValueError('Frozen lower-layer firing threshold changed')
            measure=diagnostic(model,loader,probe,check,deadline,progress)
            entry=dict(epoch=epoch,policy_counts=stats,diagnostic=measure,wall_seconds=time.monotonic()-tick,data_wait_seconds=waiting,conv3_threshold=model.conv3_t)
            report['epochs'].append(entry);save_json(output/'report.json',report)
            snapshot('last',dict(epoch=epoch,next_position=0,policy=policy.metadata(),incomplete_epoch=False,diagnostic=measure))
            if measure['score']>best+1e-6:
                best=measure['score'];stale=0;snapshot('best',dict(epoch=epoch,policy=policy.metadata(),diagnostic=measure,training_updates=int(policy.winners.sum())))
            else:stale+=1
            if stats.get('silence',0)/len(order)>.2 and model.conv3_t>.5:
                model.conv3_t=max(.5,model.conv3_t*.75);entry['next_epoch_threshold']=model.conv3_t
            cursor.update(epoch=epoch+1,next_position=0)
            if stale>=5:report['early_stop']='five validation epochs without improvement';break
        report['status']='complete'
    except TimeoutError as exc:report.update(status='partial',reason=str(exc))
    finally:
        if policy is not None:
            snapshot('last',dict(epoch=len(report['epochs']),policy=policy.metadata(),partial=report['status']!='complete'))
            report['policy']=policy.metadata()
        save_json(output/'consumed_sources.json',loader.hashes)
        report.update(best_diagnostic_score=best if np.isfinite(best) else None,wall_seconds=time.monotonic()-started)
        save_json(output/'report.json',report)
    return report
