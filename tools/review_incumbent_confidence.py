"""Independent ownTRAIN rows, map attempts, probabilities and CV selection replay."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from tools.refine_incumbent_confidence import inputs,REG,FAMILIES
from tools.log_gain_native_api import read,bind
from tools.review_population_gain import original_rows
from tools.review_mean_confidence_transfer import weights,valid_C,independent_scales,recount
from tools.review_ordinal_confidence import hist,probabilities,raw_means,rps
from behavioral.research.ordinal_confidence import kkt
from behavioral.pilot.observation import weighted_quantile
from tools.kaggle_parallel_vision import write_json


def close(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=1e-9)


def numeric_check(model,humans,native,norm):
    bounds=np.array([[-10,10],[0,5],[0,3]] if model['family']=='M0' else [[-10,10],[0,5],[-5,0],[0,3]])
    accepted=[]
    for attempt in model['attempts']:
        start=recount(humans,native,dict(model,theta=attempt['initial_theta']))['mean_absolute_error_points']/norm
        close(start,attempt['initial_objective']);good=False
        if attempt.get('theta') is not None:
            theta=np.asarray(attempt['theta']);loss=recount(humans,native,dict(model,theta=theta))['mean_absolute_error_points']/norm
            close(loss,attempt['objective'])
            good=bool(attempt['solver_success'] and np.isfinite(theta).all() and np.isfinite(loss) and loss<=start+1e-8
                      and np.all(theta>=bounds[:,0]-1e-12) and np.all(theta<=bounds[:,1]+1e-12))
        if good!=(attempt['status']=='converged'):raise ValueError('Invalid numeric fit status')
        if good:accepted.append(attempt)
    if bool(accepted)!=(model['status']=='converged'):raise ValueError('Numeric validity mismatch')
    if accepted:
        best=min(accepted,key=lambda a:(a['objective'],a['start']))
        if best['start']!=model['selected_start']:raise ValueError('Changed numeric attempt selection')
        close(best['theta'],model['theta'])


def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve independent map review')
    cpu,tick=time.process_time(),time.monotonic();saved=read(fits/'outer_ledger.json')
    if saved['status']!='all_attempts_terminal' or saved['error'] or saved['registration']!=bind(REG):raise ValueError('Exact completed fitter required')
    reg,protocol,fold,_,paths,_=inputs();humans=original_rows(protocol,'4class',set(fold['train_ids']),fold)
    if len(humans)!=11200:raise ValueError('Independent original ownTRAIN count differs')
    labels={r['source_id']:r['label'] for r in paths};split={}
    for label in range(4):
        order=sorted((s for s,v in labels.items() if v==label),key=lambda s:hashlib.sha256(('incumbent-confidence-source0-seed0|'+s).encode()).hexdigest())
        split.update({s:i%5 for i,s in enumerate(order)})
    summaries={n:[] for n in FAMILIES};checks=[];noimage=[];attempts=0
    for record in saved['folds']:
        inner=record['inner'];sf={s for s,f in split.items() if f!=inner};sv=set(split)-sf
        if sf!=set(record['train_sources']) or sv!=set(record['validation_sources']) or sf&sv:raise ValueError('Inner source leakage')
        hf=valid_C([r for r in humans if r['source_id'] in sf]);hv=valid_C([r for r in humans if r['source_id'] in sv])
        nr=[r for r in paths if r['source_id'] in sf];nv=[r for r in paths if r['source_id'] in sv]
        groups=[tuple(g) for g in record['groups']];scale=independent_scales(nr);target_means=raw_means(hv,groups)
        close(target_means,record['observed_raw_means']);close(record['validation_source_weight'],len(sv)/112)
        for family in FAMILIES:
            entry=record['models'][family];spec=entry['model']
            if bind(spec['path'])!=spec:raise ValueError('Fitted map changed')
            model=read(spec['path'])
            if family in ('M0','M1'):
                for n in ('mean','rms'):close(model['scales'][n],scale[n])
                numeric_check(model,hf,nr,fold['norms']['C']);attempts+=len(model['attempts'])
                if model['status']=='converged':
                    score=recount(hv,nv,model);pred=np.array([r['model_C'] for r in score['curves']]);error=score['mean_absolute_error_points']
            elif family.startswith('ordinal'):
                levels=int(family[-1]);htrain,reps=hist(hf,groups,levels);close(reps,model['representatives'])
                for n in ('mean','rms'):close(model['scales'][n],scale[n])
                bounds=np.array([[0,5],[-5,0]]+[[-10,10]]*(levels-1));accepted=[]
                def loss(theta):
                    p=probabilities(nr,groups,model,levels,theta)
                    return -float(np.mean(np.sum(htrain*np.log(p+1e-12),axis=1)))+.005*float(np.sum(np.asarray(theta)[:2]**2))
                for a in model['attempts']:
                    attempts+=1;good=False
                    if a.get('theta') is not None:
                        t=np.array(a['theta']);v,start=loss(t),loss(a['initial_theta']);grad=approx_derivative(loss,t,method='3-point').ravel();res=kkt(t,grad,bounds)
                        close([v,start],[a['loss'],a['initial_loss']])
                        good=bool(a['solver_success'] and np.isfinite(t).all() and v<=start+1e-10 and np.min(np.diff(t[2:]))>=1e-4-1e-9
                            and np.all(t>=bounds[:,0]-1e-9) and np.all(t<=bounds[:,1]+1e-9) and res<=1e-4)
                    if good!=(a['status']=='converged'):raise ValueError('Independent finite-difference ordinal KKT differs')
                    if good:accepted.append(a)
                if bool(accepted)!=(model['status']=='converged'):raise ValueError('Invalid ordinal model status')
                if accepted:
                    best=min(accepted,key=lambda a:(a['loss'],a['start']))
                    if best['start']!=model['selected_start']:raise ValueError('Ordinal attempt selection changed')
                    prob=probabilities(nv,groups,model,levels);pred=prob@reps;error=float(np.mean(abs(pred-target_means)))
                    actual,_=hist(hv,groups,levels);close(prob,entry['probabilities']);close(rps(actual,prob),entry['RPS'])
            else:
                from tools.review_mean_confidence_transfer import features
                _,x,w=features(nr);gap=np.expm1(x[:,0]);scores,inverse=np.unique(gap,return_inverse=True);mass=np.bincount(inverse,weights=w)
                cdf=(mass.cumsum()-.5*mass)/mass.sum();hw=weights(hf,True);expected=weighted_quantile([r['confidence_0_100'] for r in hf],hw,cdf)
                close(scores,model['x']);close(expected,model['y']);close(cdf,model['source_midrank'])
                # Reconstruct balanced native conditional means from actual rows.
                ids,xv,nw=features(nv);values=np.interp(np.expm1(xv[:,0]),scores,expected);pred=[]
                for g in groups:
                    take=[j for j,i in enumerate(ids) if (float(nv[i]['noise_level']),int(nv[i]['label']))==g]
                    pred.append(np.average(values[take],weights=nw[take]))
                pred=np.asarray(pred);error=float(np.mean(abs(pred-target_means)))
            if model['status']=='converged':
                if entry['status']!='valid':raise ValueError('Valid model improperly discarded')
                close(error,entry['C_mean_MAE']);close(pred,entry['predicted_raw_means']);summaries[family].append((record['validation_source_weight'],error,pred))
            elif entry['status']!='invalid_no_valid_score':raise ValueError('Invalid model exposes score')
            checks.append(dict(inner=inner,family=family,status='verified' if model['status']=='converged' else 'invalid_preserved'))
        TRAIN_means=raw_means(hf,groups);prediction=np.array([np.mean([TRAIN_means[j] for j,g in enumerate(groups) if g[0]==noise]) for noise,label in groups])
        error=float(np.mean(abs(prediction-target_means)));close(prediction,record['noimage']['predicted_raw_means']);close(error,record['noimage']['C_mean_MAE'])
        noimage.append(record['validation_source_weight']*error)
    means={}
    for family,values in summaries.items():
        score=saved['summary'][family]
        if len(values)!=5:
            if score['status']!='invalid_incomplete_CV':raise ValueError('Incomplete mapping CV was scored')
            continue
        value=sum(w*e for w,e,p in values);close(value,score['weighted_fold_C_mean_MAE']);close(sum(w*p for w,e,p in values),score['OOF_raw_means']);means[family]=value
    rank=('M0','M1','ordinal3','ordinal5','histogram')
    selected=min((n for n in means if means[n]<=min(means.values())+.001),key=rank.index) if means else None
    if selected!=saved['selected_by_ownTRAIN']:raise ValueError('InnerTRAIN mapping selection differs')
    close(sum(noimage),saved['noimage_weighted_fold_C_mean_MAE'])
    result=dict(schema='independent_protected_K4_R10_confidence_map_review_v30',status='verified',producer=bind(fits/'outer_ledger.json'),registration=bind(REG),
        checks=checks,attempts_replayed=attempts,summary=saved['summary'],selected_by_ownTRAIN=selected,
        noimage_weighted_fold_C_mean_MAE=sum(noimage),new_neural_paths=0,new_final_observer=0,held_human_outcomes_read=False,
        choices_DT_RT_unchanged=True,best_replaced=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.fits,a.output);print(json.dumps(dict(status=r['status'],selected=r['selected_by_ownTRAIN'],summary=r['summary'])))
