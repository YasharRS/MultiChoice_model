"""Independent scalar recount and convex optimality review of native mixtures.

Rebuild original human rows and per-person/source balanced histograms. Never
refit lambda, change failed attempts or read any original outer-held outcome.
"""
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.population_gain_api import read,sha,bind
from tools.fit_population_gain import inputs,REG
from tools.review_native_aware_choices_repair01 import response_counts,scalar_metrics
from behavioral.research.pooled_protocol import training_signature
from tools.kaggle_parallel_vision import write_json


def close(a,b,message,tol=1e-10):
    if not math.isfinite(a) or not math.isfinite(b) or abs(a-b)>tol:raise ValueError(message)


def matrix(rows,human,k):
    counted=response_counts(rows,human,k)
    if len(counted)!=5*k:raise ValueError('Every original class/noise condition required')
    return counted


def combine(components,family,lam):
    low=.5 if family=='moderate' else .25
    a,b=(2/3,1/3) if family=='moderate' else (4/7,3/7)
    if not 0<=lam<=1:raise ValueError('Out-of-bounds mixtureweight')
    return {g:[(1-lam)*r+lam*a*l+lam*b*h for r,l,h in zip(components[1.][g],components[low][g],components[2.][g])]
            for g in components[1.]}


def loss(human,prediction,k,margins):
    r=scalar_metrics(human,prediction,k)
    return .5*(r['choice_jsd']/margins['choice_jsd']+r['accuracy_mae']/margins['accuracy'])


def derivative(human,components,family,lam,k,margins):
    base=components[1.];end=combine(components,family,1.)
    actual=combine(components,family,lam);js=0.;center=0.;radius=0.;n=len(human)
    for g in sorted(human):
        for c,(p,h) in enumerate(zip(actual[g],human[g])):
            d=end[g][c]-base[g][c]
            if not d:continue
            if p>0:js+=.5*d*math.log2(2*p/(p+h))/n
            elif h==0:js+=.5*d/n
            else:js+=-math.copysign(float('inf'),d)
        c=g[1];residual=actual[g][c]-human[g][c];d=end[g][c]-base[g][c]
        if abs(residual)<=1e-14:radius+=abs(d)/n
        else:center+=math.copysign(1.,residual)*d/n
    return (.5*(js/margins['choice_jsd']+(center-radius)/margins['accuracy']),
            .5*(js/margins['choice_jsd']+(center+radius)/margins['accuracy']))


def verify_fit(result,human,components,family,k,margins):
    if result['family']!=family:raise ValueError('Wrong fitted distribution family')
    if result['status']!='converged':return dict(status='invalid_attempt_preserved_not_scored')
    lam=result['lam'];pred=combine(components,family,lam)
    initial=loss(human,components[1.],k,margins);actual=loss(human,pred,k,margins)
    close(initial,result['initial_objective'],'Starting objective differs')
    close(actual,result['objective'],'Accepted fitted objective differs')
    if actual>initial+1e-12:raise ValueError('Accepted fit regresses from reference')
    low,high=derivative(human,components,family,lam,k,margins)
    stationary=high>=-1e-7 if lam==0 else low<=1e-7 if lam==1 else low<=1e-7 and high>=-1e-7
    if not stationary or not result['convex_stationary']:raise ValueError('Independent convex optimum certificate failed')
    expected={'1.':1-lam,str(.5 if family=='moderate' else .25):lam*(2/3 if family=='moderate' else 4/7),'2.0':lam*(1/3 if family=='moderate' else 3/7)}
    saved={float(g):w for g,w in result['mixture_weights'].items()}
    for key,value in expected.items():close(value,saved[float(key)],'Mixture probability weight differs')
    close(sum(g*w for g,w in saved.items()),1.,'Population mean gain differs')
    return dict(status='verified',lam=lam,objective=actual,
                subgradient=[x if math.isfinite(x) else str(x) for x in (low,high)],creates_neural_trajectories=False)


def original_rows(protocol,task,source_ids,original_fold):
    result=[];full=[];allowed=set(original_fold['train_ids'])
    with Path(protocol['dataset']['trials_path']).open(encoding='utf-8-sig',newline='') as stream:
        for raw in csv.DictReader(stream):
            if raw['task']!=task or raw['source_id'] not in allowed:continue
            row=dict(raw)
            for n in ('decision_time_s','reaction_time_s','confidence_0_100','noise_level'):row[n]=float(row[n]) if row[n] else float('nan')
            for n in ('true_label_vision','choice_vision'):row[n]=int(row[n]) if row[n] else -1
            for n in ('valid_choice','valid_DT','valid_RT','valid_C'):
                if row[n] not in ('True','False'):raise ValueError('Original validity masks required')
                row[n]=row[n]=='True'
            full.append(row)
            if row['source_id'] in source_ids:result.append(row)
    if training_signature(full)!=original_fold['train_signature']:raise ValueError('Original source0 ownTRAIN rows changed')
    return result


def compare_matrix(saved,actual):
    values=[actual[g] for g in sorted(actual)]
    if len(saved)!=len(values):raise ValueError('Condition set differs')
    for a,b in zip(saved,values):
        for x,y in zip(a,b):close(x,y,'Independent conditional response probabilities differ')


def review(fits,output):
    tick,cpu=time.monotonic(),time.process_time();fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent review')
    producer=read(fits/'outer_ledger.json')
    if producer['status']!='all_attempts_terminal' or producer['registration']!=bind(REG):
        raise ValueError('Reconcile live/missing/terminal fit before review')
    reg,tasks=inputs(producer['native_bank']['path']);protocol=read(reg['protocol']['path']);checked=[];results={}
    for task,c in tasks.items():
        k=c['k'];saved=producer['tasks'][task];margins=c['fold']['human_human_margins']
        rows=original_rows(protocol,task,set(c['source_fold']),c['fold'])
        if training_signature(rows)!=saved['pilot_TRAIN_signature'] or len(rows)!=saved['human_rows']:
            raise ValueError('Independent pilotTRAIN targets differ')
        mapping={};labels={r['source_id']:r['true_label_vision'] for r in rows}
        for label in range(k):
            ordered=sorted((s for s in labels if labels[s]==label),key=lambda s:hashlib.sha256(('seed0|population-gain-inner|'+str(label)+'|'+s).encode()).hexdigest())
            mapping.update({s:n%5 for n,s in enumerate(ordered)})
        if mapping!=saved['source_folds']:raise ValueError('Source folds changed')
        all_predictions={f:[] for f in reg['families']};refs=[];cv={f:[] for f in reg['families']};cvref=[];invalid=set()
        for inner in range(5):
            record=saved['folds'][inner];sf={s for s,v in mapping.items() if v!=inner};sv=set(mapping)-sf
            hf=[r for r in rows if r['source_id'] in sf];hv=[r for r in rows if r['source_id'] in sv]
            if record['TRAIN_signature']!=training_signature(hf) or record['validation_signature']!=training_signature(hv):
                raise ValueError('InnerTRAIN/validation sources or targets differ')
            human_fit,human_val=matrix(hf,True,k),matrix(hv,True,k)
            train={g:matrix([r for r in rr if r['source_id'] in sf],False,k) for g,rr in c['paths'].items()}
            val={g:matrix([r for r in rr if r['source_id'] in sv],False,k) for g,rr in c['paths'].items()}
            compare_matrix(record['human_validation_matrix'],human_val);compare_matrix(record['reference_matrix'],val[1.])
            rloss=loss(human_val,val[1.],k,margins);close(rloss,record['reference_loss'],'Reference validation objective differs')
            refs.append(val[1.]);cvref.append(rloss)
            noimage={g:[sum(human_fit[(g[0],label)][col] for label in range(k))/k for col in range(k+2)] for g in human_val}
            compare_matrix(record['noimage_matrix'],noimage);close(loss(human_val,noimage,k,margins),record['noimage_loss'],'Noise-only control differs')
            for family in reg['families']:
                model=record['families'][family];proof=verify_fit(model,human_fit,train,family,k,margins)
                checked.append(dict(task=task,inner=inner,family=family,**proof))
                if proof['status']!='verified':invalid.add(family);continue
                pred=combine(val,family,model['lam']);compare_matrix(model['validation_matrix'],pred)
                vloss=loss(human_val,pred,k,margins);close(vloss,model['validation_loss'],'Validation objective differs')
                all_predictions[family].append(pred);cv[family].append(vloss)
        def average(matrices):return {g:[sum(m[g][col] for m in matrices)/len(matrices) for col in range(k+2)] for g in matrices[0]}
        human=matrix(rows,True,k);reference=average(refs);base=scalar_metrics(human,reference,k);meanref=sum(cvref)/5
        scores={'reference':meanref};out={}
        for family in reg['families']:
            if family in invalid:
                if saved['family_summaries'][family]['status']!='invalid_inner_fit_preserved':raise ValueError('Invalid family was scored')
                continue
            pred=average(all_predictions[family]);score=sum(cv[family])/5;candidate=scalar_metrics(human,pred,k)
            guards={n:candidate[n]<=base[n]+1e-12 for n in reg['choice_guards']};gain=(meanref-score)/meanref if meanref>0 else 0.
            improved=sum(a<b-1e-12 for a,b in zip(cv[family],cvref));summary=saved['family_summaries'][family]
            eligible=bool(c['component_controls_eligible'] and all(guards.values()) and gain>=reg['required_CV_improvement'] and improved>=3)
            close(score,summary['validation_loss'],'Family selection score differs');close(gain,summary['choice_loss_improvement'],'Relative improvement differs')
            for n,x in candidate.items():close(x,summary['candidate_metrics'][n],'Separate endpoint differs')
            if guards!=summary['choice_guards'] or eligible!=summary['eligible_for_full_ownTRAIN_confirmation']:raise ValueError('Original guards/promotional scope differs')
            scores[family]=score;out[family]=dict(status='verified',choice_guards=guards,choice_loss_improvement=gain,
                improved_folds=improved,eligible_for_full_ownTRAIN_confirmation=eligible,candidate_metrics=candidate,reference_metrics=base)
        selected=min(scores,key=lambda n:(scores[n],('reference','moderate','wide').index(n)))
        if scores[selected]>=meanref-1e-12:selected='reference'
        if selected!=saved['selected_by_innerCV']:raise ValueError('Reference tie preference/inner selection differs')
        raw={g:matrix(rr,False,k) for g,rr in c['paths'].items()}
        for family in reg['families']:
            full_proof=verify_fit(saved['full_pilot_TRAIN_fits'][family],human,raw,family,k,margins)
            checked.append(dict(task=task,inner='full_pilotTRAIN',family=family,**full_proof))
            if family in out:
                out[family]['full_pilot_TRAIN_weight_valid']=full_proof['status']=='verified'
                out[family]['eligible_for_native_confirmation_with_locked_weight']=bool(
                    out[family]['eligible_for_full_ownTRAIN_confirmation'] and full_proof['status']=='verified')
        results[task]=dict(selected_by_innerCV=selected,families=out,human_rows=len(rows),people=20,
                           persistence_identifiable=False,outerheld_scored=False,best_replaced=False)
    result=dict(schema='independent_scalar_actual_population_gain_choice_review_v30',status='verified',
        checked_at=datetime.now(timezone.utc).isoformat(),producer=bind(fits/'outer_ledger.json'),registration=bind(REG),
        native_bank=producer['native_bank'],checks=checked,tasks=results,
        ownTRAIN_fits_replayed=len(checked),new_neural_trajectories=0,new_observer_fits=0,
        independently_recounted_original_rows=True,held_evaluation_performed=False,
        full_fit_or_individual_gain_or_persistence_claim=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.fits,a.output);print(json.dumps(dict(status=r['status'],checked=r['ownTRAIN_fits_replayed'])))
