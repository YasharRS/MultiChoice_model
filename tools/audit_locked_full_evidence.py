"""Diagnose the verified full R1 sensory-to-choice transfer; never fit a model."""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.stats import spearmanr
from behavioral.pilot.common import read,sha,write
from behavioral.research.pooled_protocol import read_rows
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule


def decisions(values):
    values=np.asarray(values,float)
    if values.ndim!=2 or not np.isfinite(values).all() or np.any(values<0):
        raise ValueError('Finite nonnegative class evidence required')
    peaks=values.max(axis=1);result=values.argmax(axis=1)
    result[np.sum(values==peaks[:,None],axis=1)>1]=-2
    result[peaks==0]=-1
    return result


def tally(labels,choices,k):
    labels,choices=np.asarray(labels),np.asarray(choices)
    matrix=np.zeros((k,k+2),int)
    if labels.ndim!=1 or choices.shape!=labels.shape or not len(labels) or np.any((labels<0)|(labels>=k)) or np.any((choices< -2)|(choices>=k)):
        raise ValueError('Wrong class or decision identity')
    column=np.where(choices==-2,k,np.where(choices==-1,k+1,choices))
    np.add.at(matrix,(labels,column),1)
    return dict(n=len(labels),accuracy=float(np.mean(labels==choices)),
        unique_fraction=float(np.mean(choices>=0)),confusion_counts=matrix.tolist(),
        response_fractions=(matrix.sum(axis=0)/len(labels)).tolist(),
        recall=[float(matrix[c,c]/matrix[c].sum()) if matrix[c].sum() else None for c in range(k)])


def correlation(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    valid=np.isfinite(x)&np.isfinite(y);x,y=x[valid],y[valid]
    value=float(spearmanr(x,y).statistic) if len(x)>2 and np.ptp(x)>0 and np.ptp(y)>0 else None
    return dict(n=len(x),spearman=value)


def run(jobs_path,bank_path,protocol_path,output):
    if Path(output).exists():raise FileExistsError('Preserve diagnostics without replacing prior results')
    manifest,bank,protocol=map(read,(jobs_path,bank_path,protocol_path))
    if bank['status']!='verified' or bank['schema']!='locked_trained_full_noisy_pilot_bank_v1':
        raise ValueError('Full verified current R1 bank required')
    if bank['jobs_manifest_sha256']!=sha(jobs_path) or bank['cohort_sha256']!=protocol['dataset']['cohort_sha256']:
        raise ValueError('Model or human cohort differs')
    if sha(protocol['dataset']['trials_path'])!=protocol['dataset']['trials_sha256']:
        raise ValueError('Human rows changed')
    humans=read_rows(protocol['dataset']['trials_path']);tasks={}
    for job in manifest['jobs']:
        task=job['tasks'][0];k=int(task[0]);entry=next(j for j in bank['jobs'] if j['task']==task)
        if entry['status']!='verified' or sha(entry['endpoint_path'])!=entry['endpoint_sha256']:
            raise ValueError('Native paths changed')
        cap=FrozenCaseEvidenceCapsule(Path(job['evidence_origin_manifest']).parent,
            job['evidence_origin_manifest_sha256'],task,job['expected_checkpoint_sha256'][task])
        e=cap.arrays['causal-kernel']['test_noisy'];samples=cap.samples['test_noisy']
        records=[json.loads(line) for line in Path(entry['endpoint_path']).read_text().splitlines()]
        native={(r['source_id'],float(r['noise_level'])):r for r in records if r['noise_level']>0}
        keys=[(r['source_id'],r['noise_level']) for r in samples]
        if set(native)!=set(keys) or len(native)!=len(keys):raise ValueError('Sensory/native identities differ')
        aligned=[native[key] for key in keys];labels=np.array([r['label'] for r in samples])
        if any(r['label']!=label for r,label in zip(aligned,labels)):raise ValueError('Sensory/native labels differ')
        choice=np.array([-2 if r['tie'] else -1 if r['timeout'] else r['choice'] for r in aligned])
        integrated=e.sum(axis=1);prediction=decisions(integrated)
        bynoise=[]
        for noise in sorted({r['noise_level'] for r in samples}):
            keep=np.array([r['noise_level']==noise for r in samples])
            bynoise.append(dict(noise_level=noise,evidence=tally(labels[keep],prediction[keep],k),
                wang=tally(labels[keep],choice[keep],k)))
        groups={}
        for row in humans:
            if row['task']==task:groups.setdefault((row['source_id'],row['noise_level']),[]).append(row)
        hconf=[];hdt=[];latency=[];gap=[]
        for key,r in zip(keys,aligned):
            rows=groups[key]
            hconf.append(np.mean([h['confidence_0_100'] for h in rows if h['valid_C']]))
            hdt.append(np.mean([h['decision_time_s'] for h in rows if h['valid_DT']]))
            latency.append(r['L_s'] if r['L_s'] is not None else np.nan)
            gap.append(r['gap_hz'] if r['gap_hz'] is not None else np.nan)
        margin=np.sort(integrated,axis=1)[:,-1]-np.sort(integrated,axis=1)[:,-2]
        tasks[task]=dict(classes=list(cap.classes),native_R=1,zero_evidence_images=int(np.sum(e.sum(axis=(1,2))==0)),
            identical_full_evidence_vectors=len(e)-len(np.unique(e.reshape(len(e),-1),axis=0)),
            evidence=tally(labels,prediction,k),wang=tally(labels,choice,k),by_noise=bynoise,
            temporal_prefixes=[dict(bins=p,**tally(labels,decisions(e[:,:p].sum(axis=1)),k)) for p in (5,10,15,20,25,30)],
            evidence_correct_wang_wrong=int(np.sum((prediction==labels)&(choice!=labels))),
            evidence_wrong_wang_correct=int(np.sum((prediction!=labels)&(choice==labels))),
            evidence_wang_agreement=float(np.mean(prediction==choice)),
            image_mean_correlations=dict(human_C_neural_gap=correlation(hconf,gap),
                human_C_sensory_margin=correlation(hconf,margin),human_DT_neural_latency=correlation(hdt,latency)),
            note='Argmax of integrated rectified evidence is a diagnostic, not a causal decision rule or a proof of missing Conv3 information.')
    result=dict(schema='locked_full_R1_evidence_transfer_diagnostic_v1',tasks=tasks,
        binding={name:dict(path=str(Path(path).resolve()),sha256=sha(path)) for name,path in
                 (('jobs',jobs_path),('bank',bank_path),('protocol',protocol_path))},
        fitting_performed=False,parameters_changed=False,goal_complete=False,
        scope='Descriptive diagnosis on previously inspected human stimuli; no model selection, no independent final test; one stochastic path/image.')
    write(output,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','bank','protocol','output'):parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args();r=run(a.jobs,a.bank,a.protocol,a.output)
    print(json.dumps({t:{'evidence_accuracy':v['evidence']['accuracy'],'wang_accuracy':v['wang']['accuracy'],
                       'evidence_responses':v['evidence']['response_fractions'],'wang_responses':v['wang']['response_fractions']}
                      for t,v in r['tasks'].items()}))
