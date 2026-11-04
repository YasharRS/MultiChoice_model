"""Independent scalar native counts, original rows, log-law and optimum replay.

Does not import the new producer's mixture, gradient or optimizer and never
refits a weight. Shared original scalar counting and source provenance remain.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import math
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.population_gain_api import read, bind
from tools.fit_log_population_gain import checked_inputs, REG
from tools.fit_population_gain import REG as PARENT_REG
from tools.review_population_gain import original_rows, matrix, close, compare_matrix, loss
from tools.review_native_aware_choices_repair01 import scalar_metrics
from behavioral.research.pooled_protocol import training_signature
from tools.kaggle_parallel_vision import write_json


def combine(components,alpha):
    if not math.isfinite(alpha) or not 0<=alpha<=1:raise ValueError('Invalid population mass')
    return {g:[(1-alpha)*a+alpha*(b+c)/2 for a,b,c in zip(components[1.][g],components[.5][g],components[2.][g])]
            for g in components[1.]}


def derivative(human,components,alpha,k,margins):
    base,end,pred=components[1.],combine(components,1.),combine(components,alpha)
    js=center=radius=0.;n=len(human)
    for group in sorted(human):
        for col,(p,h) in enumerate(zip(pred[group],human[group])):
            d=end[group][col]-base[group][col]
            if not d:continue
            if p>0:js+=.5*d*math.log2(2*p/(p+h))/n
            elif h==0:js+=.5*d/n
            else:js+=-math.copysign(math.inf,d)
        col=group[1];residual=pred[group][col]-human[group][col];d=end[group][col]-base[group][col]
        if abs(residual)<=1e-14:radius+=abs(d)/n
        else:center+=math.copysign(1.,residual)*d/n
    return (.5*(js/margins['choice_jsd']+(center-radius)/margins['accuracy']),
            .5*(js/margins['choice_jsd']+(center+radius)/margins['accuracy']))


def verify_fit(fitted,human,components,k,margins):
    if fitted['family']!='log_symmetric_0p5_1_2':raise ValueError('Another scientific law')
    if fitted['status']!='converged':return dict(status='invalid_preserved_unscored')
    alpha=fitted['alpha'];actual=loss(human,combine(components,alpha),k,margins)
    start=loss(human,components[1.],k,margins)
    close(actual,fitted['objective'],'Accepted objective differs');close(start,fitted['initial_objective'],'Start differs')
    if actual>start+1e-12:raise ValueError('Accepted fit worse than reference')
    lo,hi=derivative(human,components,alpha,k,margins)
    stationary=hi>=-1e-7 if alpha==0 else lo<=1e-7 if alpha==1 else lo<=1e-7 and hi>=-1e-7
    if not stationary or not fitted['convex_stationary']:raise ValueError('Independent optimum failed')
    saved={float(g):w for g,w in fitted['mixture_weights'].items()}
    if set(saved)!={.5,1.,2.}:raise ValueError('Unmeasured native component')
    for g,weight in ((.5,alpha/2),(1.,1-alpha),(2.,alpha/2)):
        close(saved[g],weight,'Log-symmetric probability differs')
    close(sum(g*w for g,w in saved.items()),1+alpha/4,'Arithmetic mean increase mislabeled')
    close(sum(math.log(g)*w for g,w in saved.items()),0.,'Log center differs')
    close(fitted['arithmetic_mean_gain'],1+alpha/4,'Reported mean differs')
    return dict(status='verified',alpha=alpha,objective=actual,
                subgradient=[v if math.isfinite(v) else str(v) for v in (lo,hi)])


def review(fits,output):
    cpu,tick=time.process_time(),time.monotonic();fits,output=Path(fits),Path(output)
    if output.exists():raise FileExistsError('Preserve review attempt')
    saved=read(fits/'outer_ledger.json');reg,c=checked_inputs()
    if saved['status']!='all_attempts_terminal' or saved['registration']!=bind(REG):raise ValueError('Not an exact terminal producer')
    protocol=read(read(PARENT_REG)['protocol']['path']);k=c['k'];margins=c['fold']['human_human_margins']
    rows=original_rows(protocol,'3class',set(c['source_fold']),c['fold'])
    if len(rows)!=saved['human_rows'] or training_signature(rows)!=saved['pilot_TRAIN_signature']:raise ValueError('Original TRAIN rows differ')
    labels={r['source_id']:r['true_label_vision'] for r in rows};mapping={}
    for label in range(k):
        ordered=sorted((s for s in labels if labels[s]==label),key=lambda s:hashlib.sha256(('seed0|population-gain-inner|'+str(label)+'|'+s).encode()).hexdigest())
        mapping.update({s:n%5 for n,s in enumerate(ordered)})
    if mapping!=saved['source_folds']:raise ValueError('Original balanced source folds differ')
    refs=[];predictions=[];scores=[];ref_scores=[];proofs=[]
    for inner in range(5):
        r=saved['folds'][inner];sf={s for s,f in mapping.items() if f!=inner};sv=set(mapping)-sf
        hf=[r for r in rows if r['source_id'] in sf];hv=[r for r in rows if r['source_id'] in sv]
        if r['TRAIN_signature']!=training_signature(hf) or r['validation_signature']!=training_signature(hv):raise ValueError('Inner source/target leak')
        hfit,hval=matrix(hf,True,k),matrix(hv,True,k)
        train={g:matrix([r for r in rr if r['source_id'] in sf],False,k) for g,rr in c['paths'].items()}
        val={g:matrix([r for r in rr if r['source_id'] in sv],False,k) for g,rr in c['paths'].items()}
        proof=verify_fit(r['fit'],hfit,train,k,margins);proofs.append(dict(inner=inner,**proof))
        compare_matrix(r['human_validation_matrix'],hval);compare_matrix(r['reference_matrix'],val[1.])
        baseline=loss(hval,val[1.],k,margins);close(baseline,r['reference_loss'],'Reference objective differs')
        noimage={g:[sum(hfit[(g[0],label)][col] for label in range(k))/k for col in range(k+2)] for g in hval}
        compare_matrix(r['noimage_matrix'],noimage);close(loss(hval,noimage,k,margins),r['noimage_loss'],'No-image control differs')
        if proof['status']=='verified':
            pred=combine(val,r['fit']['alpha']);compare_matrix(r['validation_matrix'],pred)
            score=loss(hval,pred,k,margins);close(score,r['validation_loss'],'Inner validation score differs')
            predictions.append(pred);scores.append(score)
        refs.append(val[1.]);ref_scores.append(baseline)
    average=lambda ms:{g:[sum(m[g][col] for m in ms)/len(ms) for col in range(k+2)] for g in ms[0]}
    human=matrix(rows,True,k);raw={g:matrix(rr,False,k) for g,rr in c['paths'].items()}
    finalproof=verify_fit(saved['full_pilot_TRAIN_fit'],human,raw,k,margins);proofs.append(dict(inner='full_pilotTRAIN',**finalproof))
    summary=saved['summary']
    if len(predictions)==5:
        pred,ref=average(predictions),average(refs);candidate,reference=scalar_metrics(human,pred,k),scalar_metrics(human,ref,k)
        guards={n:candidate[n]<=reference[n]+1e-12 for n in reg['choice_guards']}
        score,baseline=sum(scores)/5,sum(ref_scores)/5;gain=(baseline-score)/baseline if baseline>0 else 0.
        improved=sum(a<b-1e-12 for a,b in zip(scores,ref_scores))
        final=scalar_metrics(human,combine(raw,saved['full_pilot_TRAIN_fit']['alpha']),k) if finalproof['status']=='verified' else None
        fullguards={n:final[n]<=reference[n]+1e-12 for n in reg['choice_guards']} if final else {}
        eligible=bool(c['component_controls_eligible'] and all(guards.values()) and gain>=reg['required_CV_improvement'] and improved>=3 and final and all(fullguards.values()))
        close(score,summary['validation_loss'],'Mean selection loss differs');close(gain,summary['choice_loss_improvement'],'Choice gain differs')
        compare_matrix(summary['OOF_matrix'],pred)
        for n in candidate:close(candidate[n],summary['candidate_metrics'][n],'Separate endpoint differs')
        if guards!=summary['choice_guards'] or fullguards!=summary['full_pilot_TRAIN_guards'] or eligible!=summary['eligible_for_native_confirmation']:
            raise ValueError('Original safeguards/promotion differs')
        for n in final or {}:close(final[n],summary['full_pilot_TRAIN_metrics'][n],'Full-pilot endpoint differs')
        if summary['selected_by_innerCV']!=('log_symmetric_0p5_1_2' if score<baseline-1e-12 else 'reference'):raise ValueError('Reference tie preference differs')
    elif summary['status']!='invalid_inner_fit_preserved' or summary['eligible_for_native_confirmation']:
        raise ValueError('Invalid inner fit was accepted')
    result=dict(schema='independent_log_symmetric_population_choice_review_v30',status='verified',
        recorded_at=datetime.now(timezone.utc).isoformat(),producer=bind(fits/'outer_ledger.json'),registration=bind(REG),
        checks=proofs,ownTRAIN_fits_replayed=len(proofs),summary=summary,
        independently_recounted_original_rows=True,conditional_innerCV_not_unseen_pipeline_validation=True,
        arithmetic_mean_increase_explicit=True,matched_MC_and_mean_controls_still_required=True,
        new_native_paths=0,new_observer_fits=0,held_evaluation_performed=False,best_replaced=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.fits,a.output);print(json.dumps(dict(status=r['status'],checks=r['ownTRAIN_fits_replayed'],summary=r['summary'])))
