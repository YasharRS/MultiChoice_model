"""Nested diagnostic: can saved Wang activity predict image-level confidence?

This predicts the pooled human MEAN per image, not confidence distributions or
a new four-outcome fit. Prior nested decision selections stay fixed per outer
fold; no neural trials, fabricated responses or TEST-trained connector weights.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import expit,logit
from scipy.stats import spearmanr
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.cohort import load_rows
from behavioral.research.study import folds
from decision.readout import causal_rates
from tools.collect_kaggle_wang_results import Inventory

FEATURES=('log_gap','log_latency','relative_gap','log_winner_rate','post100_margin','post250_margin')
FAMILIES={'gap_only':(0,),'gap_and_time':(0,1),'gap_time_and_continuation':tuple(range(6))}
LAMBDAS=(.01,.1,1.,10.,100.)


def feature_vector(rates,clock,choice,latency_ms,reported_gap):
    """Confidence at choice and after choice; never modifies choice/latency.

    Continuation is available to confidence only, never to the earlier decision.
    Late unavailable samples are missing, rather than silently clipped.
    """
    if choice<0:return None
    if not np.isfinite(latency_ms) or latency_ms<0:return None
    ticks=[int(round((50.+latency_ms+delay)/.1)) for delay in (0.,100.,250.)]
    if ticks[-1]>=len(clock):return None
    if not np.isclose(clock[ticks[0]],50.+latency_ms,atol=1e-8):raise ValueError('Decision clock is not on native grid')
    def margin(tick):
        a=rates[:,tick];winner=float(a[choice]);other=float(np.delete(a,choice).max())
        return winner-other,winner,float(a.sum())
    gap,winner,total=margin(ticks[0])
    if not np.isclose(gap,reported_gap,atol=1e-8,rtol=1e-10):raise ValueError('Saved decision gap does not reproduce from native spikes')
    return [float(np.log1p(max(0,gap))),float(np.log(max(latency_ms/1000.,.0001))),
            gap/max(total,1.),float(np.log1p(winner)),
            float(np.arcsinh(margin(ticks[1])[0]/10.)),float(np.arcsinh(margin(ticks[2])[0]/10.))]


def extract(bank_path):
    bank=read(bank_path);proof=read(bank['source_proof']);jobs=read(bank['source_jobs']);task=bank['task']
    if (bank['status']!='derived' or proof['status']!='verified' or sha(bank['source_proof'])!=bank['source_proof_sha256']
            or sha(bank['source_jobs'])!=bank['source_jobs_sha256'] or sha(bank['outcomes'])!=bank['outcomes_sha256']
            or sha(bank['physical_rows'])!=bank['physical_rows_sha256'] or sha(bank['source_inventory'])!=bank['source_inventory_sha256']):
        raise ValueError('Independently verified immutable native bank required')
    job=next(j for j in jobs['jobs'] if j['tasks']==[task]);state_path=Path(bank['source_inventory']).parent.parent/'deployment_causal_frozen.json'
    if sha(state_path)!=proof['deployment_sha256']:raise ValueError('Frozen exact version changed')
    state=read(state_path);inv=Inventory(bank['source_inventory'],job,state['jobs'][job['job']],state_path.parent)
    physical=read(bank['physical_rows']);lookups={name:{(r['batch'],r['slot']):i for i,r in enumerate(rs)} for name,rs in physical.items()}
    with np.load(bank['outcomes'],allow_pickle=False) as archive:
        choices=archive['choice'].copy();latencies=archive['neural_latency_ms'].copy();gaps=archive['confidence_rate_gap_hz'].copy()
    values={v:{} for v in range(len(bank['views']))};bound=[]
    for batch in job['native_plan']['batches']:
        if batch['phase']!='intrinsic_search':continue
        name=batch['setting']['id'];prefix=f"human_outputs/batches/batch_{batch['index']:04d}/";meta=inv.json(prefix+'batch.json')
        inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz'])
        with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as archive:
            rates=causal_rates(archive['pool_counts']);clock=archive['time_ms'].copy()
        bound.append(dict(batch=batch['index'],sha256=meta['artifacts']['activity.npz']['sha256']))
        for slot,item in enumerate(batch['items']):
            if item is None:continue
            col=lookups[name][batch['index'],slot];row=physical[name][col]
            if (row['source_id'],row['noise_level'],row['label'])!=(item['source_id'],item['noise_level'],item['label']):raise ValueError('Native identities misaligned')
            for v,view in enumerate(bank['views']):
                if view['physical_candidate']!=name:continue
                x=feature_vector(rates[slot],clock,int(choices[v,col]),float(latencies[v,col]),float(gaps[v,col]))
                if x is not None:values[v][row['source_id'],float(row['noise_level'])]=x
    return bank,values,bound


def image_targets(human,features):
    grouped={}
    for r in human:
        key=r['source_id'],float(r['noise_level'])
        if key not in features:continue
        grouped.setdefault(key,[]).append(r)
    keys=sorted(grouped);x=np.array([features[key] for key in keys],float)
    y=np.array([np.mean([r['confidence_0_100'] for r in grouped[key]]) for key in keys])
    conditions=[(key[1],int(grouped[key][0]['true_label_vision'])) for key in keys]
    counts={c:conditions.count(c) for c in set(conditions)}
    w=np.array([1/(len(counts)*counts[c]) for c in conditions])
    return keys,x,y,w


def fit_regression(x,y,weights,columns,alpha):
    x=np.asarray(x)[:,columns];weights=np.asarray(weights)/sum(weights)
    mean=weights@x;sd=np.sqrt(weights@((x-mean)**2));sd=np.maximum(sd,1e-8)
    design=np.column_stack([np.ones(len(x)),(x-mean)/sd]);target=logit(np.clip(np.asarray(y)/100.,.005,.995))
    gram=design.T@(design*weights[:,None]);penalty=np.eye(design.shape[1])*alpha;penalty[0,0]=0
    coefficients=np.linalg.solve(gram+penalty,design.T@(weights*target))
    if not np.isfinite(coefficients).all():raise ValueError('Nonfinite confidence calibration')
    return dict(columns=list(columns),mean=mean.tolist(),sd=sd.tolist(),alpha=alpha,coefficients=coefficients.tolist())


def prediction(model,x):
    x=np.asarray(x)[:,model['columns']];z=(x-model['mean'])/model['sd']
    return 100*expit(np.column_stack([np.ones(len(x)),z])@model['coefficients'])


def corr(a,b):
    # Ignore sub-nanopoint solver roundoff when ranking tied/constant signals.
    a=np.round(np.asarray(a,dtype=float),10);b=np.round(np.asarray(b,dtype=float),10)
    return float(spearmanr(a,b).statistic) if len(a)>2 and np.ptp(a)>1e-9 and np.ptp(b)>1e-9 else None


def metrics(human,keys,y,prediction,weights):
    lookup={key:i for i,key in enumerate(keys)};conditions={};dt=[];rt=[];correct=[]
    for key in keys:
        rows=[r for r in human if (r['source_id'],float(r['noise_level']))==key]
        dt.append(np.mean([r['decision_time_s'] for r in rows]));rt.append(np.mean([r['reaction_time_s'] for r in rows]));correct.append(np.mean([r['correct'] for r in rows]))
        conditions.setdefault((key[1],rows[0]['true_label_vision']),[]).append(lookup[key])
    residual_y=y.copy();residual_p=prediction.copy()
    for ids in conditions.values():
        residual_y[ids]-=np.mean(y[ids]);residual_p[ids]-=np.mean(prediction[ids])
    return dict(n_images=len(keys),MAE_0_100=float(weights@abs(y-prediction)),RMSE_0_100=float(np.sqrt(weights@((y-prediction)**2))),
        image_rho=corr(y,prediction),within_class_noise_rho=corr(residual_y,residual_p),
        predicted_C_DT_rho=corr(prediction,dt),human_C_DT_rho=corr(y,dt),
        predicted_C_RT_rho=corr(prediction,rt),human_C_RT_rho=corr(y,rt),
        predicted_C_accuracy_rho=corr(prediction,correct),human_C_accuracy_rho=corr(y,correct))


def run(bank_path,fit_path,human_root,output):
    bank_path,fit_path,human_root,output=map(Path,(bank_path,fit_path,human_root,output))
    if output.exists():raise FileExistsError('Keep each confidence diagnostic immutable')
    old=read(fit_path);task=old['task'];bank=read(bank_path)
    if old['status']!='complete' or old['binding']['bank_sha256']!=sha(bank_path) or old['binding']['trials_sha256']!=sha(human_root/'trials.csv'):
        raise ValueError('Complete prior nested fit with identical native/human bindings required')
    output.mkdir(parents=True);started=time.monotonic()
    protocol=dict(schema='nested_temporal_confidence_diagnostic_v2',task=task,bank=str(bank_path.resolve()),bank_sha256=sha(bank_path),
        prior_fit=str(fit_path.resolve()),prior_fit_sha256=sha(fit_path),human_cohort_sha256=sha(human_root/'cohort.json'),human_trials_sha256=sha(human_root/'trials.csv'),
        features=list(FEATURES),families=FAMILIES,alphas=LAMBDAS,code_sha256=sha(__file__),
        target='Mean reported confidence per matched image among permitted people; bounded logit Ridge. Not a confidence-distribution fit.',
        decision_selection='Reuse each prior nested outer-fold selected policy; do not select using outer labels',
        prediction_scope='Only unique native choices with 250ms continuation available; same subset across confidence families',
        outer='5source+5subject folds from the prior fit;3inner folds choose Ridge alpha, family compared separately',
        numerical_rank_policy='Round to1e-10, treat ranges<=1e-9 as constant; sub-nanopoint numerical ranks are not signal',
        physiology='Neural latency is not human DT/RT. Postdecision activity only contributes to later confidence, never earlier choice.',
        literature=['https://pmc.ncbi.nlm.nih.gov/articles/PMC4271191/','https://pmc.ncbi.nlm.nih.gov/articles/PMC4798971/'],
        new_neural_trials=0,snn_training=False,goal_complete=False)
    write(output/'protocol.json',protocol)
    bank,features,bound=extract(bank_path);human_all=load_rows(human_root,task);records=[]
    # Extracting spike features is human-label free and precedes any target read.
    for fold in old['folds']:
        if time.monotonic()-started>=2700:raise TimeoutError('45-minute local task budget; completed locks retained')
        grouping=fold['grouping'];mapping=old['binding']['folds'][grouping];field='source_id' if grouping=='source' else 'subject_id'
        v=fold['models']['selected']['view'];xmap=features[v]
        human=[r for r in human_all if (r['source_id'],float(r['noise_level'])) in xmap]
        train=[r for r in human if mapping[r[field]]!=fold['fold']];held=[r for r in human if mapping[r[field]]==fold['fold']]
        inner=folds(train,grouping,n=3);tk,tx,ty,tw=image_targets(train,xmap)
        for family,columns in FAMILIES.items():
            scores=[]
            for alpha in LAMBDAS:
                values=[]
                for f in range(3):
                    tr=[r for r in train if inner[r[field]]!=f];va=[r for r in train if inner[r[field]]==f]
                    _,a,b,w=image_targets(tr,xmap);_,c,d,q=image_targets(va,xmap)
                    model=fit_regression(a,b,w,columns,alpha);values.append(float(q@abs(prediction(model,c)-d)))
                scores.append(dict(alpha=alpha,MAE=float(np.mean(values))))
            selected=min(scores,key=lambda r:(r['MAE'],-r['alpha']));model=fit_regression(tx,ty,tw,columns,selected['alpha'])
            # The lock contains training-only data. Outer responses are used below.
            lock=dict(grouping=grouping,fold=fold['fold'],family=family,view=v,inner_scores=scores,model=model,training_sha256=fingerprint(train))
            write(output/f"{grouping}_{fold['fold']}_{family}_lock.json",lock)
            vk,vx,vy,vw=image_targets(held,xmap)
            yp=prediction(model,vx);record=dict(lock,heldout_sha256=fingerprint(held),metrics=metrics(held,vk,vy,yp,vw),
                predictions=[dict(source_id=key[0],noise_level=key[1],human_mean=float(y),model_mean=float(p)) for key,y,p in zip(vk,vy,yp)],
                excluded_native_paths=len([r for r in read(bank['physical_rows'])[bank['views'][v]['physical_candidate']] if r['noise_level']>0])-len(xmap))
            records.append(record)
        write(output/'progress.json',dict(status='running',task=task,phase='confidence_diagnostic',folds_done=len(records)//3,folds_total=10,elapsed_seconds=time.monotonic()-started))
        print('CONFIDENCE_DIAGNOSTIC '+json.dumps(dict(task=task,grouping=grouping,fold=fold['fold'],elapsed_seconds=time.monotonic()-started)),flush=True)
    aggregates={}
    for grouping in ('source','subject'):
        aggregates[grouping]={}
        for family in FAMILIES:
            rs=[r for r in records if r['grouping']==grouping and r['family']==family];keys=rs[0]['metrics']
            aggregates[grouping][family]={key:float(np.mean([r['metrics'][key] for r in rs if r['metrics'][key] is not None])) if any(r['metrics'][key] is not None for r in rs) else None for key in keys}
    result=dict(protocol,status='complete_diagnostic',folds=records,aggregate=aggregates,native_activity_bindings=bound,wall_seconds=time.monotonic()-started,
        interpretation='Conditional exploratory mean-confidence prediction, not the registered generative choice/time/confidence acceptance score. No distributions, uncertainty or RT/DT improvement claimed.',goal_achieved=False)
    write(output/'comparison.json',result);write(output/'progress.json',dict(status='complete_diagnostic',task=task,phase='confidence_diagnostic_complete'))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('bank-path','fit-path','human-root','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=600):r=run(a.bank_path,a.fit_path,a.human_root,a.output)
    print(json.dumps(dict(task=r['task'],status=r['status'],aggregate=r['aggregate'],goal_complete=False)))
