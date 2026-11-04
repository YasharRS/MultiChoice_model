"""OwnTRAIN source-split participant consistency; preserve every trial.

Permute participant assignment separately within each stimulus, preserving
the exact image/noise response histogram. This is a new diagnostic question,
not a repeat of the original human-human acceptance-margin bootstrap.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
from pathlib import Path
from collections import defaultdict
import argparse
import hashlib
import json
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.synaptic_fulltrain_api import read,sha,bind
from tools.screen_nmda_charge_choices import own_rows
from tools.kaggle_parallel_vision import write_json


def source_halves(samples):
    classes=defaultdict(set)
    for r in samples:classes[r['label']].add(r['source_id'])
    half={}
    for label,sources in classes.items():
        order=sorted(sources,key=lambda s:hashlib.sha256(('goal30-person-consistency-seed0|'+s).encode()).hexdigest())
        if len(order)%2:raise ValueError('Equal source halves within every class required')
        half.update({s:i%2 for i,s in enumerate(order)})
    return np.array([half[r['source_id']] for r in samples],dtype=np.uint8)


def statistic(correct,halves):
    a=np.asarray(correct,float);halves=np.asarray(halves)
    if a.ndim!=2 or a.shape[1]!=20 or a.shape[0]!=len(halves) or set(halves)!={0,1} or not np.isin(a,[0.,1.]).all():
        raise ValueError('All20 original binary responses and both source halves required')
    residual=a-a.mean(axis=1,keepdims=True)
    left=residual[halves==0].mean(axis=0);right=residual[halves==1].mean(axis=0)
    covariance=float(np.mean(left*right));denom=float(np.sqrt(np.mean(left**2)*np.mean(right**2)))
    correlation=covariance/denom if denom>0 else None
    return dict(cross_source_half_covariance=covariance,split_half_correlation=correlation,
        person_accuracy_sd=float(a.mean(axis=0).std()),person_accuracy=a.mean(axis=0).tolist(),
        half_residual_means=[left.tolist(),right.tolist()])


def audit(registration,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every scientific audit')
    cpu,tick=time.process_time(),time.monotonic();reg=read(registration)
    if sha(__file__)!=reg['source_sha256'] or reg['permutations']!=200:raise ValueError('Registered source/test changed')
    spec=reg['protocol'];protocol=read(spec['path'])
    if bind(spec['path'])!=spec or sha(protocol['dataset']['trials_path'])!=protocol['dataset']['trials_sha256']:
        raise ValueError('Original protocol/25200 observations changed')
    output.mkdir(parents=True);results={};rng=np.random.default_rng(0)
    for task in ('3class','4class'):
        fold=next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold']==0)
        rows=own_rows(protocol['dataset']['trials_path'],task,fold);people=sorted({r['subject_id'] for r in rows})
        expected=8400 if task=='3class' else 11200
        if len(rows)!=expected or len(people)!=20 or any(not r['valid_choice'] for r in rows):
            raise ValueError('Incomplete original ownTRAIN choice support; no trimming/imputation')
        by_image=defaultdict(dict);labels={}
        for r in rows:
            key=r['source_id'],float(r['noise_level']);person=people.index(r['subject_id'])
            if person in by_image[key]:raise ValueError('Duplicated participant/stimulus')
            by_image[key][person]=int(r['choice_vision']==r['true_label_vision']);labels[key]=r['true_label_vision']
        keys=sorted(by_image)
        if any(set(by_image[key])!=set(range(20)) for key in keys):raise ValueError('Missing human choice is not an invented error')
        samples=[dict(source_id=s,noise_level=n,label=labels[s,n]) for s,n in keys]
        correct=np.array([[by_image[key][j] for j in range(20)] for key in keys],dtype=np.uint8)
        halves=source_halves(samples);observed=statistic(correct,halves);null=[];orders=[]
        for number in range(200):
            order=np.argsort(rng.random(correct.shape),axis=1).astype(np.uint8);orders.append(order)
            null.append(statistic(np.take_along_axis(correct,order,axis=1),halves)['cross_source_half_covariance'])
        p=(1+sum(v>=observed['cross_source_half_covariance'] for v in null))/201.
        eligible=bool(p<=.025 and observed['person_accuracy_sd']>=.03 and (observed['split_half_correlation'] or 0)>=.5)
        path=output/(task+'_private_choices_and_permutations.npz')
        np.savez_compressed(path,correct=correct,halves=halves,orders=np.stack(orders))
        source_path=output/(task+'_source_metadata.json');write_json(source_path,samples)
        results[task]=dict(status='complete',context='source_0',human_rows=len(rows),images=len(keys),people=20,
            original_TRAIN_signature=fold['train_signature'],observed=observed,within_image_permutation_covariances=null,
            Monte_Carlo_p_one_sided=p,minimum_reportable_p=1/201.,two_task_primary_alpha=.025,
            eligible_for_registered_person_heterogeneity_control=eligible,private_replay=bind(path),source_metadata=bind(source_path),
            participant_ids_not_exported=True,raw_human_values_stay_local=True)
    result=dict(schema='stable_participant_accuracy_sensitivity_ownTRAIN_audit_v30',status='diagnostic_complete_not_model_fit',
        registration=bind(registration),tasks=results,original_margins_not_recomputed=True,original_held_human_outcomes_read=False,
        no_neural_paths_or_new_final_observers=True,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        human_fit_accepted=False,goal_complete=False)
    write_json(output/'report.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('registration','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=audit(a.registration,a.output)
    print(json.dumps({task:{k:v for k,v in value.items() if k in ('Monte_Carlo_p_one_sided','eligible_for_registered_person_heterogeneity_control')} for task,value in r['tasks'].items()}))
