"""Independent arithmetic replay of the conditional TRAIN-only RFF pilot.

Reconstruct features from cumulative sparse counts (not the producer's
projection routine), replay visual normal equations, CE gradients, TRAIN scale,
input domain and all reported inner-validation scores. Never read outer held
human responses, run an optimizer or simulate Wang.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy import sparse
from behavioral.research.human_spike_likelihood import loss_gradient
from behavioral.research.human_spike_bridge import diagnostic_probabilities,choice_summary
from bridge.frozen_case_data import load_case
from tools.kaggle_parallel_vision import write_json
from tools.run_conv3_rff_ablation import read,binding,checked,visual_chunks,add_bias,summarize


def reconstruct(times,n,inverse,omega,gamma,prefixes):
    running=sparse.csr_matrix((n,len(inverse)))
    result=[]
    for t in range(30):
        running=running+times[np.arange(n)*30+t]
        if t+1 not in prefixes:continue
        if omega is None:
            phi=running.multiply(inverse).toarray()
        else:
            angle=np.asarray(running @ (inverse[:,None]*omega))*np.sqrt(2*gamma)
            phi=np.concatenate((np.cos(angle)-1,np.sin(angle)),axis=1)/np.sqrt(omega.shape[1])
        result.append(phi)
    return np.stack(result,axis=1)


def review(run,output,tasks=('3class','4class')):
    run,output=Path(run).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Independent review outputs are immutable')
    output.mkdir();start=time.perf_counter()
    registration=read(run/'registration.json')
    for spec in registration['source'].values():checked(spec)
    controller=read(run/'controller.json')
    if controller['status'] not in ('running','terminal'):raise ValueError('Unknown producer state')
    report=dict(schema='independent_RFF_pilot_arithmetic_review_v1',status='running',tasks={},
                held_outcomes_read=False,new_fits=0,native_Wang_simulated=False,
                human_fit_accepted=False,protected_best_changed=False)
    for task in tasks:
        producer=read(run/task/'result.json')
        if producer['status']!='CPU_pilot_complete':raise ValueError('Producer incomplete: '+task)
        plan=read(checked(registration['tasks'][task]['plan']))
        cache=checked(plan['features']['spike_cache_proof'])
        context=next(c for c in plan['contexts'] if c['name']=='source_0')
        with np.load(checked(context['targets']),allow_pickle=False) as a:
            train,valid=a['inner_train'],a['inner_valid']
        data=load_case(cache,'trained','test_noisy','regional_sum')
        labels=np.array([r['label'] for r in data['rows']]);noise=np.array([r['noise_level'] for r in data['rows']])
        lengths=np.array(plan['features']['lengths_s']);k=len(plan['features']['classes'])
        states={}
        for c in producer['candidates']:
            with np.load(checked(c['models']),allow_pickle=False) as a:
                states[c['name']]=dict(c=c,arrays={name:a[name].copy() for name in a.files})
        normal={name:np.zeros_like(s['arrays']['visual_prior']) for name,s in states.items()}
        rhs={name:np.zeros_like(s['arrays']['visual_prior']) for name,s in states.items()}
        clean={name:[[] for _ in range(3)] for name in states};count=0
        for number,(times,rows) in enumerate(visual_chunks(cache)):
            target=np.repeat(np.where(np.array([r['label'] for r in rows])[:,None]==np.arange(k),1.,-1/(k-1)),6,axis=0)
            for name,s in states.items():
                a=s['arrays'];omega=a.get('omega')
                phi=reconstruct(times,len(rows),a['inverse_rms'],omega,float(a['gamma']),{5,10,15,20,25,30}).reshape(-1,a['visual_prior'].shape[0])
                normal[name]+=phi.T @ (phi @ a['visual_prior']-target)
                rhs[name]+=phi.T @ target
                clean_ids=np.array([i for i,r in enumerate(rows) if r['noise_level']==0],dtype=int)
                if len(clean_ids):
                    subset=times[(clean_ids[:,None]*30+np.arange(30)).ravel()]
                    x=reconstruct(subset,len(clean_ids),a['inverse_rms'],omega,float(a['gamma']),set(range(1,31)))
                    for fold in range(3):
                        if f'inner_weights_{fold}' in a:
                            clean[name][fold].append(np.maximum(x @ a[f'inner_weights_{fold}'],0).ravel())
            count+=len(target)
            if number%20==0:print('RFF_REVIEW',task,'visual_chunks',number+1,flush=True)
        task_report=dict(candidates=[],visual_training_rows=count//6)
        for name,s in states.items():
            c,a=s['c'],s['arrays'];omega=a.get('omega');prior=a['visual_prior']
            relative=float(np.linalg.norm(normal[name]/count+.0001*prior)/max(np.linalg.norm(rhs[name]/count),1e-15))
            if relative>1e-8:raise ValueError('Independent visual normal equations: '+name)
            scores=[];proofs=[]
            for cell in c['inner']:
                fold=cell['fold']
                if cell['fit']['status']!='converged':
                    if 'score' in cell:raise ValueError('Invalid fit was scored')
                    proofs.append(dict(fold=fold,status='invalid_preserved'));continue
                w=a[f'inner_weights_{fold}'];grad=np.zeros_like(w);loss=0.;all_e=[]
                for offset in range(0,len(data['rows']),24):
                    ids=np.arange(offset,min(offset+24,len(data['rows'])))
                    times=data['matrices']['times'][(ids[:,None]*30+np.arange(30)).ravel()]
                    phi=reconstruct(times,len(ids),a['inverse_rms'],omega,float(a['gamma']),set(range(1,31)))
                    e=np.maximum(phi @ w,0);all_e.append(e)
                    if k==3:
                        part=train[fold,ids]/train[fold].sum()
                        v,g=loss_gradient(w,phi,part,prior,0.,lengths)
                        loss+=v;grad+=g
                e=np.concatenate(all_e)
                np.testing.assert_allclose(e,a[f'evidence_{fold}'],atol=1e-9,rtol=1e-9)
                if k==3:
                    loss+=.001*np.sum((w-prior)**2);grad+=.002*(w-prior)
                    norm=float(np.max(np.abs(grad)))
                    if norm>1e-4:raise ValueError('Independent CE convergence guard')
                    np.testing.assert_allclose(loss,cell['fit']['loss'],atol=1e-10,rtol=1e-10)
                else:norm=None
                values=np.concatenate(clean[name][fold]);q95=float(np.quantile(values[values>0],.95))
                np.testing.assert_allclose(q95,cell['clean_visual_TRAIN_q95'],atol=1e-9,rtol=1e-9)
                maximum=float(e.max()*40*plan['features']['native_gain']*.0001/q95)
                np.testing.assert_allclose(maximum,cell['maximum_Poisson_step_probability'],atol=1e-10,rtol=1e-10)
                summary=add_bias(choice_summary(valid[fold],diagnostic_probabilities(e,lengths),labels,noise))
                for key in ('choice_jsd','accuracy_mae','argmax_balanced_accuracy','max_response_bias'):
                    np.testing.assert_allclose(summary[key],cell['score'][key],atol=1e-10,rtol=1e-10)
                scores.append(summary);proofs.append(dict(fold=fold,status='verified',gradient_inf=norm,scale95=q95))
            task_report['candidates'].append(dict(name=name,status=c['status'],visual_relative_residual=relative,
                inner=proofs,mean_inner=summarize(scores) if len(scores)==3 else None,
                eligible_for_further_validation=c['eligible_for_further_validation']))
        report['tasks'][task]=task_report
        write_json(output/'review.json',report)
        del data,states
    report.update(status='verified_CPU_diagnostic_only',wall_seconds=time.perf_counter()-start,
                  guard_limitations='CE final objective/gradient and visual normal equations replayed. Warm-start no-worse guard remains source-bound to immutable tested producer; no warm-head refit during this review.')
    write_json(output/'review.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--output',required=True)
    p.add_argument('--task',choices=('3class','4class'))
    args=p.parse_args();review(args.run,args.output,(args.task,) if args.task else ('3class','4class'))
