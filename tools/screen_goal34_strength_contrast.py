"""Conditional ownTRAIN information gate, not a Wang/probability-input model.

Compare one constant evidence-temperature proxy with one strength-dependent
temperature. Only if grouped inner validation supports the new covariate may
a separately registered causal input transformation be tested in full Wang.
"""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[n]='1'
from pathlib import Path
import argparse, hashlib, json, sys, time
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.score_goal33_native_point import read,bind,bound,prepare as old_prepare
from tools.score_class_shared_coupling import prepare as new_prepare
from tools.kaggle_parallel_vision import write_json
from behavioral.research.pooled_observation import endpoint_valid


def objective(theta,v,h,median,family):
    beta=np.exp(theta[0]);m=v.mean(axis=1)/median
    factor=np.ones(len(v));derivative=np.zeros(len(v))
    if family=='strength':
        factor=np.divide(m,m+theta[1],out=np.zeros_like(m),where=m+theta[1]>0)
        derivative=np.divide(-m,(m+theta[1])**2,out=np.zeros_like(m),where=m+theta[1]>0)
    z=beta*factor[:,None]*v;lp=z-logsumexp(z,axis=1,keepdims=True);res=np.exp(lp)-h
    loss=float(-np.mean(np.sum(h*lp,axis=1)))
    gradient=[float(np.mean(np.sum(res*z,axis=1)))]
    if family=='strength':gradient.append(float(np.mean(np.sum(res*v,axis=1)*beta*derivative)))
    return loss,np.asarray(gradient)


def fit(v,h,family,seconds):
    positive=v.mean(axis=1);positive=positive[positive>0]
    if not len(positive):raise ValueError('No nonzero sensory evidence')
    median=float(np.median(positive));bounds=[(-8.,0.)]+([(0.,4.)] if family=='strength' else [])
    starts=[[-6.],[-4.],[-2.]] if family=='constant' else [[-6.,0.],[-4.,1.],[-2.,4.]]
    attempts=[]
    for start in starts:
        cpu,tick=time.process_time(),time.monotonic();calls=0
        initial=objective(start,v,h,median,family)[0]
        def loss(t):
            nonlocal calls
            if time.monotonic()-tick>seconds:raise TimeoutError('Proxy fit operational watchdog')
            calls+=1;return objective(t,v,h,median,family)
        try:
            solved=minimize(loss,start,jac=True,bounds=bounds,method='L-BFGS-B',
                            options=dict(ftol=1e-12,gtol=1e-7,maxiter=500))
            value,gradient=objective(solved.x,v,h,median,family)
            b=np.asarray(bounds);projected=solved.x-np.clip(solved.x-gradient,b[:,0],b[:,1])
            valid=bool(solved.success and np.isfinite(solved.x).all() and np.isfinite(value)
                       and value<=initial+1e-10 and np.max(np.abs(projected))<=1e-5)
            result=dict(status='valid' if valid else 'invalid',solver_success=bool(solved.success),
                theta=solved.x.tolist(),loss=value,projected_gradient_inf=float(np.max(np.abs(projected))),message=str(solved.message))
        except Exception as exc:result=dict(status='invalid',theta=None,loss=None,error=type(exc).__name__+': '+str(exc))
        result.update(start=start,initial_loss=initial,evaluations=calls,process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick);attempts.append(result)
    good=[r for r in attempts if r['status']=='valid'];winner=min(good,key=lambda r:r['loss']) if good else None
    return dict(status='valid' if winner else 'no_valid_fit',theta=None if winner is None else winner['theta'],
                median_TRAIN_mean_Hz=median,family=family,attempts=attempts)


def run(registration,output):
    reg=read(registration);output=Path(output)
    if output.exists():raise FileExistsError('Preserve each conditional information gate')
    if reg['schema']!='goal34_registered_strength_contrast_information_gate':raise ValueError('Prospective gate required')
    for name,digest in reg['source_sha256'].items():
        if bind(ROOT/name)['sha256']!=digest:raise ValueError('Registered probe source changed')
    shared=bound(reg['shared_objective']);review=bound(reg['current_native_review'])
    if review['status']!='verified':raise ValueError('Actual current measurements must be independently reviewed')
    cpu,tick=time.process_time(),time.monotonic();output.mkdir();records={}
    for task in ('3class','4class'):
        spec=reg['incumbents'][task];score=bound(spec)
        if score['status']!='valid' or score['held_human_outcomes_read']:raise ValueError('Only a qualified ownTRAIN incumbent')
        loader=old_prepare if task=='3class' else new_prepare
        analysis=shared['prior_Ax_objective']['path'] if task=='3class' else reg['shared_objective']['path']
        data=loader(analysis,score['native_bank']['path'],score['reference_bank']['path'],task,score['parameter_key'])
        if not data['gate']['eligible']:raise ValueError('Confidence or proxy cannot rescue failed native choices')
        byimage=defaultdict(list)
        for r in data['train']:byimage[r['source_id'],float(r['noise_level'])].append(r)
        rows=data['rows'];v=np.array([r['input_mean_hz'] for r in rows],float);k=int(task[0]);h=[]
        for row in rows:
            people=byimage[row['source_id'],float(row['noise_level'])]
            if len(people)!=20 or not all(endpoint_valid(r,'choice') for r in people):
                raise ValueError('This probe requires the verified complete20-choice/image cohort; do not trim/impute')
            h.append(np.bincount([int(r['choice_vision']) for r in people],minlength=k)/20.)
        h=np.asarray(h);folds={}
        for label in range(k):
            sources={r['source_id'] for r in rows if r['label']==label}
            order=sorted(sources,key=lambda s:hashlib.sha256(('goal34-strength-choice-seed0|'+s).encode()).hexdigest())
            if len(order)!=28:raise ValueError('Original28TRAINsources/class required')
            folds.update({s:i%5 for i,s in enumerate(order)})
        # Verify target fractions reproduce certified class/noise probabilities.
        for gi,(noise,label) in enumerate(data['target'].groups):
            ix=[i for i,r in enumerate(rows) if r['label']==label and r['noise_level']==noise]
            np.testing.assert_allclose(h[ix].mean(axis=0),data['target'].matrix[gi,:k],rtol=0,atol=1e-12)
        part=[]
        for fold in range(5):
            train=np.array([folds[r['source_id']]!=fold for r in rows]);held=~train;models={}
            for family in ('constant','strength'):
                model=fit(v[train],h[train],family,reg['attempt_seconds']);held_loss=None;classes=None
                if model['status']=='valid':
                    held_loss=objective(model['theta'],v[held],h[held],model['median_TRAIN_mean_Hz'],family)[0]
                    classes={str(label):objective(model['theta'],v[held & np.array([r['label']==label for r in rows])],
                        h[held & np.array([r['label']==label for r in rows])],model['median_TRAIN_mean_Hz'],family)[0] for label in range(k)}
                models[family]=dict(model=model,held_loss=held_loss,held_class_losses=classes)
            part.append(dict(fold=fold,TRAIN_images=int(train.sum()),held_images=int(held.sum()),models=models))
            write_json(output/(task+'_progress.json'),dict(status='conditional_TRAIN_CV',folds=part))
        complete=all(r['models'][f]['held_loss'] is not None for r in part for f in ('constant','strength'))
        summary=None;passed=False
        if complete:
            means={f:float(np.average([r['models'][f]['held_loss'] for r in part],weights=[r['held_images'] for r in part])) for f in ('constant','strength')}
            wins=sum(r['models']['strength']['held_loss']<r['models']['constant']['held_loss'] for r in part)
            class_delta={str(c):float(np.average([r['models']['strength']['held_class_losses'][str(c)]-r['models']['constant']['held_class_losses'][str(c)] for r in part],weights=[r['held_images'] for r in part])) for c in range(k)}
            gain=(means['constant']-means['strength'])/means['constant']
            passed=bool(gain>=reg['minimum_relative_CE_improvement'] and wins>=reg['minimum_inner_fold_wins'] and max(class_delta.values())<=reg['maximum_class_CE_regression'])
            summary=dict(conditional_CV_loss=means,relative_CE_gain=gain,inner_fold_wins=wins,class_CE_deltas=class_delta)
        records[task]=dict(incumbent=spec,complete=complete,information_gate_passed=passed,summary=summary,folds=part,
            human_rows=len(data['train']),native_images=len(rows),all_human_rows_preserved=True,original_TRAIN_signature=data['fold']['train_signature'])
    result=dict(schema='goal34_strength_contrast_conditional_information_gate',status='terminal',registration=bind(registration),tasks=records,
        proxy_is_not_Wang_or_a_human_fit=True,probabilities_never_fed_to_Wang=True,new_neural_paths=0,original_outer_held_used=False,
        conditional_on_frozen_head=True,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        source=bind(__file__),human_fit_accepted=False,goal_complete=False)
    write_json(output/'report.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=run(a.registration,a.output)
    print(json.dumps({t:v['summary'] for t,v in r['tasks'].items()}))
