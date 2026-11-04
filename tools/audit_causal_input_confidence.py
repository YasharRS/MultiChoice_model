"""TRAIN-only source-CV information screen, not a new confidence-model fit.

One proposed covariate: strictly past mean sensory AMPA drive at the native
decision clock. Its utility is screened against gap+latency with equal Ridge
diagnostic freedom. No held-human outcomes, neural reruns or sensory changes.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.synaptic_fulltrain_api import read,bind,sha
from tools.v30_native_behavior_inputs import inputs,bound
from tools.kaggle_parallel_vision import write_json


def causal_strength(evidence,latency_s,reference_gain):
    e=np.asarray(evidence,dtype=np.float64)
    if e.ndim!=2 or e.shape[0]!=30 or e.shape[1] not in (3,4) or not np.isfinite(e).all() or np.any(e<0):
        raise ValueError('Ordered30-bin nonnegative sensory evidence required')
    if not np.isfinite(latency_s) or latency_s<0 or not np.isfinite(reference_gain) or reference_gain<0:
        raise ValueError('Actual unique neural latency and fixed sensory gain required')
    # Use only ticks strictly before the decision time; no future input or
    # prespecified noise label enters the feature. Tick at decision is excluded.
    stop=min(10000,int(np.floor(latency_s*10000+1e-8)))
    if stop<=0:return 0.
    edges=np.rint(np.arange(31)*10000/30).astype(int)
    lengths=np.maximum(0,np.minimum(edges[1:],stop)-edges[:-1])
    value=float(np.sum(lengths[:,None]*e)*reference_gain/stop)
    return float(np.log1p(value))


def verify_mean_metadata(evidence,physical_gain,saved):
    """Replay two preserved serializer definitions without loosening accuracy.

    Original R10/current-head rows time-weight the333/334-tick bins. Later
    parameter collectors store the uniform30-bin summary. Actual Hz programs
    are independently verified in both banks and are unchanged by this audit.
    """
    e=np.asarray(evidence);saved=np.asarray(saved)
    edges=np.rint(np.linspace(50.,1050.,31)/.1).astype(int)
    alternatives={'uniform30bin_summary':e.mean(axis=0)*physical_gain,
        'physical10000tick_summary':np.average(e,axis=0,weights=np.diff(edges))*physical_gain}
    matches=[name for name,value in alternatives.items() if np.all(np.abs(value-saved)<=1e-9)]
    if not matches:raise ValueError('Neither independently documented exact input-mean serializer matches')
    return matches[0]


def source_folds(records):
    byclass=defaultdict(set)
    for r in records:byclass[r['label']].add(r['source_id'])
    result={}
    for label,sources in byclass.items():
        ordered=sorted(sources,key=lambda s:hashlib.sha256(('goal30-causal-strength-source0-seed0|'+s).encode()).hexdigest())
        if len(ordered)%5:raise ValueError('Class-balanced five-source folds required')
        result.update({s:i%5 for i,s in enumerate(ordered)})
    return result


def weights(records):
    counts=Counter((r['label'],r['noise_level']) for r in records)
    return np.array([1/(len(counts)*counts[r['label'],r['noise_level']]) for r in records])


def screen_records(records):
    splits=source_folds(records);x=np.array([r['x'] for r in records]);y=np.array([r['human_C'] for r in records])
    oof=np.full((2,len(records)),np.nan);folds=[]
    for f in range(5):
        train=np.array([splits[r['source_id']]!=f for r in records]);test=~train
        ww=weights([r for r,t in zip(records,train) if t]);mean=np.average(x[train],axis=0,weights=ww)
        rms=np.sqrt(np.average((x[train]-mean)**2,axis=0,weights=ww));rms=np.maximum(rms,1e-12)
        zz=(x-mean)/rms;proofs=[]
        for m,columns in enumerate((2,3)):
            a=np.column_stack((np.ones(len(x)),zz[:,:columns]));penalty=np.diag([0.]+[.01]*columns)
            theta=np.linalg.solve(a[train].T@(ww[:,None]*a[train])+penalty,a[train].T@(ww*y[train]))
            if not np.isfinite(theta).all():raise ValueError('Invalid diagnostic normal equations')
            gradient=a[train].T@(ww*(a[train]@theta-y[train]))+penalty@theta
            if np.max(np.abs(gradient))>1e-8:raise ValueError('Diagnostic normal equations failed')
            oof[m,test]=a[test]@theta
            proofs.append(dict(columns=columns,theta=theta.tolist(),gradient_inf=float(np.max(np.abs(gradient))),
                train_source_ids=sorted({r['source_id'] for r,t in zip(records,train) if t})))
        wtest=weights([r for r,t in zip(records,test) if t]);mse=[float(np.sum(wtest*(pred[test]-y[test])**2)) for pred in oof]
        folds.append(dict(fold=f,held_sources=sorted({r['source_id'] for r,t in zip(records,test) if t}),MSE=mse,models=proofs,
            scales=dict(mean=mean.tolist(),rms=rms.tolist(),own_inner_TRAIN_only=True)))
    w=weights(records);mse=[float(np.sum(w*(pred-y)**2)) for pred in oof];mae=[]
    for pred in oof:
        groups=defaultdict(list)
        for i,r in enumerate(records):groups[r['label'],r['noise_level']].append(i)
        mae.append(float(np.mean([abs(float(np.mean(pred[ii]-y[ii]))) for ii in groups.values()])))
    positive=sum(f['models'][1]['theta'][-1]>0 for f in folds)
    gain=1-mse[1]/mse[0] if mse[0]>0 else 0.
    eligible=bool(gain>=.05 and mae[1]<=mae[0]+1e-12 and sum(f['MSE'][1]<f['MSE'][0] for f in folds)>=3 and positive>=3)
    return dict(baseline_MSE=mse[0],additional_strength_MSE=mse[1],relative_MSE_gain=gain,
        baseline_macro_class_noise_MAE=mae[0],additional_macro_class_noise_MAE=mae[1],
        positive_strength_coefficient_folds=positive,eligible_for_future_registered_confidence_model=eligible,
        folds=folds,oof_predictions=oof.tolist(),predictions_outside_0_100=[int(np.count_nonzero((p<0)|(p>100))) for p in oof],
        predictions_not_clipped=True,diagnostic_linear_probe_not_final_calibration=True)


def audit(registration,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every TRAIN diagnostic')
    cpu,tick=time.process_time(),time.monotonic();reg=read(registration)
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered diagnostic source changed')
    policy,banks,cells,native,contexts=inputs(reg['original_policy']['path'],reg['closed_native_bank_root'])
    if bind(reg['original_policy']['path'])!=reg['original_policy']:raise ValueError('Original source0 policy changed')
    manifest=bound(reg['original_jobs']);curves={};records={}
    from behavioral.research.synaptic_image_plan import load_capsule,reconstruct_plan,DATA_PHASE
    from bridge.synaptic_image_capsule import batch_input
    from decision.config import WangConfig
    for task in ('3class','4class'):
        job=next(j for j in manifest['jobs'] if j['tasks']==[task] and j['synaptic_image_design']['amplitude']==2.5)
        capsule=load_capsule(Path(job['evidence_origin_manifest']).parent,job['evidence_capsule']['manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
        cfg=WangConfig(int(task[0]),batch_size=20,seed=2026110201,stim_on_ms=50,stim_off_ms=1050);evidence={};reference_gain=None
        for batch in reconstruct_plan(job,capsule)['batches']:
            if batch['phase']!=DATA_PHASE:continue
            e,gain,slots,p,schedule,proof=batch_input(capsule,batch,cfg)
            actual_reference_gain=gain*p.sensory_event_scale*p.ampa_decay_ms/2.
            if reference_gain is not None and actual_reference_gain!=reference_gain:raise ValueError('Static cleanTRAIN reference scale changed')
            reference_gain=actual_reference_gain
            for slot in slots:
                i=batch['items'][slot]['index'];value=e[slot].copy()
                if i in evidence and not np.array_equal(value,evidence[i]):raise ValueError('Sensory evidence changed across repetitions')
                evidence[i]=value
        for cell in reg['cells']:
            if cells[cell]['task']!=task:continue
            if cell in reg.get('preserved_invalid_cells',{}):
                failure=bound(reg['preserved_invalid_cells'][cell])
                missing=failure['missing_images'][cell]
                actual=[i for i in sorted({r['index'] for r in native[cell]}) if not any(r['choice']>=0 for r in native[cell] if r['index']==i)]
                if actual!=sorted(r['index'] for r in missing):raise ValueError('Preserved missing-support proof changed')
                curves[cell]=dict(status='invalid_missing_native_confidence_support',missing_images=missing,
                    eligible_for_future_registered_confidence_model=False,no_invalid_cell_refit=True)
                records[cell]=[];continue
            rr=native[cell];grouped=defaultdict(list)
            for r in rr:grouped[r['index']].append(r)
            out=[];missing=[];mean_formats=Counter()
            for i,values in sorted(grouped.items()):
                r=values[0];source=r['source_id'];noise=r['noise_level'];label=r['label']
                human=[h for h in contexts[task]['train'] if h['source_id']==source and h['noise_level']==noise and h['valid_C']]
                if len(human)!=20:raise ValueError('Diagnostic cannot silently discard a human confidence observation')
                x=[];amplitude=2.5 if cell.endswith('a2p5') else 1.
                for row in values:
                    mean_formats[verify_mean_metadata(evidence[i],reference_gain/amplitude,row['input_mean_hz'])]+=1
                    if row['choice']<0:continue
                    x.append([np.log1p(row['gap_hz']),np.log(max(.0001,row['L_s'])),causal_strength(evidence[i],row['L_s'],reference_gain)])
                if not x:missing.append(i);continue
                out.append(dict(index=i,source_id=source,noise_level=noise,label=label,x=np.mean(x,axis=0).tolist(),
                    human_C=float(np.mean([h['confidence_0_100'] for h in human])),actual_unique_native_paths=len(x)))
            if missing:
                records[cell]=out;curves[cell]=dict(status='invalid_missing_native_confidence_support',missing_image_indices=missing,
                    eligible_for_future_registered_confidence_model=False,no_valid_diagnostic_score=True)
                continue
            records[cell]=out;curves[cell]=screen_records(out);curves[cell]['preserved_input_mean_serializers']=dict(mean_formats)
    output.mkdir(parents=True);data=output/'diagnostic_rows.json';write_json(data,records)
    result=dict(schema='causal_input_strength_incremental_confidence_TRAIN_information_v30',status='TRAIN_information_screen_complete',
        registration=bind(registration),native_banks=banks,diagnostic_rows=bind(data),cells=curves,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        no_original_held_human_outcomes_read=True,new_neural_paths=0,new_final_observers=0,
        changes_to_native_inputs_or_choices=False,best_replaced=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'report.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=audit(a.registration,a.output)
    print(json.dumps(dict(status=r['status'],cells={n:dict(status=v.get('status','complete_diagnostic'),relative_MSE_gain=v.get('relative_MSE_gain'),qualified=v['eligible_for_future_registered_confidence_model']) for n,v in r['cells'].items()})))
