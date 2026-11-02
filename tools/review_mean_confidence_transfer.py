"""Recount current confidence TRAIN fits independently before held scoring.

Uses raw paths and balanced counts, not the producer's support/predictor/loss.
Failed starts remain failed; this neither refits nor relaxes convergence.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from collections import Counter,defaultdict
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import expit,logit
from behavioral.pilot.common import read,sha
from behavioral.pilot.observation import quadrature
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.human_native_comparison import training_rows,native_rows
from tools.confidence_transfer_common import require,load_task,signature
from tools.fit_human_bridge_native import binding
from tools.kaggle_parallel_vision import write_json

BOUNDS={'M0':np.array([[-10.,10.],[0.,5.],[0.,3.]]),'M1':np.array([[-10.,10.],[0.,5.],[-5.,0.],[0.,3.]])}


def condition(row,human):return float(row['noise_level']),int(row['true_label_vision'] if human else row['label'])


def weights(rows,human):
    cells=defaultdict(lambda:defaultdict(Counter))
    for r in rows:cells[condition(r,human)][r['subject_id'] if human else 'native'][r['source_id']]+=1
    out=[]
    for r in rows:
        subjects=cells[condition(r,human)];sources=subjects[r['subject_id'] if human else 'native']
        out.append(1/(len(cells)*len(subjects)*len(sources)*sources[r['source_id']]))
    return np.array(out)


def valid_C(rows):
    return [r for r in rows if str(r.get('valid_C',True)).lower() in ('true','1')
        and r.get('confidence_0_100') is not None and np.isfinite(float(r['confidence_0_100'])) and 0<=float(r['confidence_0_100'])<=100]


def features(native):
    ids=[i for i,r in enumerate(native) if r['choice']>=0]
    x=np.array([[np.log1p(native[i]['gap_hz']),np.log(max(native[i]['L_s'],.0001))] for i in ids])
    return ids,x,weights(native,False)[ids]


def independent_scales(native):
    _,x,w=features(native);mean=np.average(x,axis=0,weights=w);rms=np.sqrt(np.average((x-mean)**2,axis=0,weights=w))
    return dict(mean=mean.tolist(),rms=np.maximum(rms,1e-12).tolist())


def predict_points(native,model):
    ids,x,w=features(native);t=np.array(model['theta']);s=model['scales'];x=(x-s['mean'])/s['rms']
    v=t[0]+t[1]*x[:,0]
    if model['family']=='M1':v+=t[2]*x[:,1]
    # The same registered quadrature is a report integral, never extra circuits.
    c=np.array([float(np.mean(100*expit(value+t[-1]*quadrature(0)[:,2]))) for value in v])
    return ids,c,w


def recount(human,native,model):
    human=valid_C(human);hw=weights(human,True);ids,c,nw=predict_points(native,model);groups=sorted({condition(r,True) for r in human});curves=[];errors=[];missing=0
    for g in groups:
        hi=[i for i,r in enumerate(human) if condition(r,True)==g]
        ni=[j for j,i in enumerate(ids) if condition(native[i],False)==g]
        hm=float(np.average([float(human[i]['confidence_0_100']) for i in hi],weights=hw[hi]))
        nm=float(np.average(c[ni],weights=nw[ni])) if ni else None
        if nm is None:missing+=1
        else:errors.append(abs(hm-nm))
        curves.append(dict(noise_level=g[0],label=g[1],human_C=hm,model_C=nm))
    return dict(mean_absolute_error_points=float(np.mean(errors)) if errors else None,
        selection_error_fraction=float((sum(errors)/100+missing)/len(groups)),missing_groups=missing,curves=curves)


def verify_model(spec,human,native,m0=None):
    require(spec);m=read(spec['path']);family=m['family'];bounds=BOUNDS[family];scale=independent_scales(native)
    for n in ('mean','rms'):np.testing.assert_allclose(m['scales'][n],scale[n],rtol=0,atol=1e-12)
    crows=valid_C(human);cw=weights(crows,True);c=np.array([float(r['confidence_0_100']) for r in crows]);lc=logit(np.clip(c/100,1e-6,1-1e-6))
    mean=float(np.average(lc,weights=cw));variance=float(np.average((lc-mean)**2,weights=cw))
    expected=[[mean,scale['rms'][0],np.sqrt(max(0.,variance-scale['rms'][0]**2))],
        [float(logit(np.clip(np.average(c,weights=cw)/100,1e-6,1-1e-6))),0.,0.],[0.,1.,1.]]
    if family=='M1':
        expected=[[t[0],t[1],0.,t[2]] for t in expected]
        if m0 is not None and m0['status']=='converged':expected[0]=[m0['theta'][0],m0['theta'][1],0.,m0['theta'][2]]
        expected[2][2]=-1.
    expected=[np.clip(t,bounds[:,0],bounds[:,1]) for t in expected];accepted=[];invalid=0
    if len(m['attempts'])!=3:raise ValueError('Exactly three preregistered starts required')
    for i,a in enumerate(m['attempts']):
        if a['start']!=i:raise ValueError('Start order changed')
        np.testing.assert_allclose(a['initial_theta'],expected[i],rtol=0,atol=1e-12)
        start=recount(human,native,dict(m,theta=a['initial_theta']))['selection_error_fraction']
        np.testing.assert_allclose(a['initial_objective'],start,rtol=0,atol=1e-10)
        valid=False
        if a['theta'] is not None:
            theta=np.array(a['theta']);finite=theta.shape==(len(bounds),) and np.isfinite(theta).all()
            inside=finite and np.all(theta>=bounds[:,0]-1e-12) and np.all(theta<=bounds[:,1]+1e-12)
            if inside and a['objective'] is not None and np.isfinite(a['objective']):
                value=recount(human,native,dict(m,theta=a['theta']))['selection_error_fraction']
                np.testing.assert_allclose(value,a['objective'],rtol=0,atol=1e-10)
                valid=bool(a['solver_success'] and value<=start+1e-8)
        if valid!=(a['status']=='converged'):raise ValueError('A failed or regressed start received a valid status')
        if valid:accepted.append(a)
        else:invalid+=1
    if bool(accepted)!=(m['status']=='converged'):raise ValueError('Model validity differs')
    if accepted:
        chosen=min(accepted,key=lambda a:(a['objective'],a['start']))
        if chosen['start']!=m['selected_start']:raise ValueError('Invalid best-start selection')
        np.testing.assert_array_equal(chosen['theta'],m['theta'])
        np.testing.assert_allclose(chosen['objective'],m['objective'],rtol=0,atol=1e-12)
    elif m['theta'] is not None or m['objective'] is not None:raise ValueError('Invalid model exposes valid weights/score')
    return m,invalid


def partitions(train,group,k):
    field='source_id' if group=='source' else 'subject_id';ids={r[field] for r in train};blocks=[set() for _ in range(3)]
    rank=lambda x:hashlib.sha256(('confidence-inner-seed0|'+x).encode()).hexdigest()
    chunks=[]
    if group=='source':
        label={r['source_id']:int(r['true_label_vision']) for r in train}
        chunks=[sorted((s for s,v in label.items() if v==c),key=rank) for c in range(k)]
    else:chunks=[sorted(ids,key=rank)]
    for values in chunks:
        for i,value in enumerate(values):blocks[i%3].add(value)
    return [dict(fold=i,grouping=group,train_ids=sorted(ids-b),validation_ids=sorted(b)) for i,b in enumerate(blocks)]


def review(fits,output):
    tick=time.monotonic();cpu=time.process_time();fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every TRAIN review attempt')
    plan=read(fits/'plan.json');ledger=read(fits/'outer_ledger.json');require(plan['registration']);reg=read(plan['registration']['path'])
    if ledger['plan']!=binding(fits/'plan.json') or ledger['held_evaluation_performed']:raise ValueError('Exact terminal TRAIN-only bank required')
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Frozen producer source changed')
    checked=[];models_checked=0;invalid_starts=0;selection=[]
    for task in reg['tasks']:
        protocol,human,views=load_task(reg,task);k=int(task[0]);attempt=next(a for a in ledger['attempts'] if a['task']==task)
        if attempt['returncode'] or attempt['result'] is None:raise ValueError('Incomplete worker cannot be scored')
        require(attempt['result']);tr=read(attempt['result']['path'])
        if tr['status']!='TRAIN_confidence_bank_locked' or len(tr['records'])!=20:raise ValueError('All20context-armrecords required')
        for grouping in ('source','subject'):
          for fold in protocol['tasks'][task]['folds'][grouping]:
            name=f"{grouping}_{fold['fold']}";train=training_rows(human,fold,grouping)
            for arm in ('reference','pipeline'):
                p=fits/task/name/arm/'TRAIN_result.json';spec=binding(p)
                if spec not in tr['records']:raise ValueError('Unbound context record')
                r=read(p);v=views[name,arm];nf=native_rows(v['native'],fold,grouping)
                if r['training_signature']!=fold['train_signature'] or r['native_signature']!=signature(nf) or r['old_TRAIN_result']!=v['old_TRAIN_result'] or r['held_evaluation_performed']:
                    raise ValueError('TRAIN/native/control scope differs')
                if v['reference_fallback']:
                    original=binding(fits/task/name/'reference/TRAIN_result.json')
                    if r['status']!='reused_reference_exactly' or r['reference_result']!=original:raise ValueError('Reference fallback must reuse identical map')
                    selected=read(original['path'])['selected'];selection.append(dict(task=task,context=name,arm=arm,selected=selected,reused_reference_exactly=True,result=spec));continue
                expected=partitions(train,grouping,k);cv={'M0':[],'M1':[]};field='source_id' if grouping=='source' else 'subject_id'
                if len(r['inner'])!=3:raise ValueError('Three inner folds required')
                for part,cell in zip(expected,r['inner']):
                    if cell['partition']!=part:raise ValueError('Conditional inner partition changed')
                    itr=[row for row in train if row[field] in part['train_ids']];iva=[row for row in train if row[field] in part['validation_ids']]
                    get=lambda ids:[row for row in nf if row['source_id'] in ids] if grouping=='source' else nf
                    itn,ivn=get(part['train_ids']),get(part['validation_ids'])
                    if cell['training_signature']!=training_signature(itr) or cell['validation_signature']!=training_signature(iva) or cell['native_training_signature']!=signature(itn) or cell['native_validation_signature']!=signature(ivn):
                        raise ValueError('Inner observation/native signature differs')
                    m0=None
                    for family in ('M0','M1'):
                        m,invalid=verify_model(cell['models'][family]['fit'],itr,itn,m0);models_checked+=1;invalid_starts+=invalid
                        if family=='M0':m0=m
                        actual=recount(iva,ivn,m) if m['status']=='converged' else None;saved=cell['models'][family]['validation']
                        if actual is None:
                            if saved is not None:raise ValueError('Invalid inner model was scored')
                            cv[family].append(None)
                        else:
                            for key in ('mean_absolute_error_points','selection_error_fraction','missing_groups'):
                                np.testing.assert_allclose(actual[key],saved[key],rtol=0,atol=1e-10)
                            numeric=lambda curves:np.array([[float(x[k]) if x[k] is not None else np.nan for k in ('human_C','model_C')] for x in curves])
                            np.testing.assert_allclose(numeric(actual['curves']),numeric(saved['curves']),rtol=0,atol=1e-10,equal_nan=True)
                            cv[family].append(actual['selection_error_fraction'])
                for family in ('M0','M1'):
                    for actual,saved in zip(cv[family],r['inner_scores'][family]):
                        if (actual is None)!=(saved is None):raise ValueError('Invalid inner score mask changed')
                        if actual is not None:np.testing.assert_allclose(actual,saved,rtol=0,atol=1e-10)
                eligible=all(v is not None and np.isfinite(v) for values in cv.values() for v in values)
                chosen=('M1' if np.mean(cv['M1'])<np.mean(cv['M0'])-reg['selection_tolerance_fraction'] else 'M0') if eligible else 'old_gap'
                if chosen!=r['inner_selection']:raise ValueError('A held score or invalid inner model changed selection')
                full={}
                for family in (('M0','M1') if chosen=='M1' else ('M0',) if chosen=='M0' else ()):
                    m,invalid=verify_model(r['full_models'][family],train,nf,full.get('M0'));models_checked+=1;invalid_starts+=invalid;full[family]=m
                final=chosen if full.get(chosen,{}).get('status')=='converged' else 'M0' if full.get('M0',{}).get('status')=='converged' else 'old_gap'
                if final!=r['selected'] or r['status']!='TRAIN_confidence_selection_locked':raise ValueError('Final TRAIN fallback policy differs')
                checked.append(dict(task=task,context=name,arm=arm,result=spec,inner_selected=chosen,selected=final))
                selection.append(dict(task=task,context=name,arm=arm,selected=final,reused_reference_exactly=False,result=spec))
    proof=dict(schema='independent_current_mean_confidence_TRAIN_verification_v1',status='verified',plan=binding(fits/'plan.json'),ledger=binding(fits/'outer_ledger.json'),
        registration=plan['registration'],checked=checked,selection=selection,models_independently_replayed=models_checked,invalid_starts_preserved=invalid_starts,
        all40context_arm_views_verified=len(selection)==40,source_sha256=sha(__file__),conditional_observer_validation_not_full_nested_pipeline=True,
        new_fits=0,new_native_paths=0,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,prior_ledger=binding(fits/'outer_ledger.json'),all_prior_costs_retained=True)
    if not proof['all40context_arm_views_verified']:raise ValueError('Original full task/fold coverage required')
    write_json(output,proof);return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.fits,a.output);print(json.dumps({k:r[k] for k in ('status','models_independently_replayed','invalid_starts_preserved','all40context_arm_views_verified')}))
