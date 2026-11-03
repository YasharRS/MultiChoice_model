"""Independently replay ownTRAIN pilot calibrations before any held scoring.

Rebuild balanced human/model matrices and report means from the raw permitted
rows. No optimization or new native paths: bounded mean-time optimality is
checked by vertex enumeration, and every confidence start is replayed.
"""
from __future__ import annotations
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import logit,rel_entr
from behavioral.pilot.common import read,sha
from behavioral.pilot.observation import BOUNDS
from behavioral.research.pooled_protocol import read_rows,training_signature
from behavioral.research.pooled_observation import make_target
from tools.fit_wang_bo_observers import checked_inputs
from tools.review_locked_pooled_means import weights,path_means,train_histogram
from tools.review_human_bridge_observers import time_vertex_check
from tools.kaggle_parallel_vision import write_json

REG=ROOT/'research/WANG_BO_OBSERVER_REVIEW_20261103_v29.json'
FIELDS={'DT':'decision_time_s','RT':'reaction_time_s','C':'confidence_0_100'}

def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def bound(b):
    if bind(b['path'])!=b:raise ValueError('Immutable input changed')
    return read(b['path'])

def register():
    if REG.exists():raise FileExistsError('Keep the original review registration')
    names=('tools/review_wang_bo_observers.py','tools/review_locked_pooled_means.py',
        'tools/review_human_bridge_observers.py','tools/fit_wang_bo_observers.py',
        'behavioral/research/wang_bo_observation.py','behavioral/research/pooled_observation.py',
        'behavioral/research/pooled_protocol.py','behavioral/pilot/observation.py')
    result=dict(schema='prospective_Wang_BO_reporting_TRAIN_review_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        fitter_registration=bind(ROOT/'research/WANG_BO_OBSERVER_SCORE_20261103_v29.json'),
        source_sha256={n:sha(ROOT/n) for n in names},new_fits=False,new_native_paths=0,held_evaluation_performed=False,
        checks=['original ownTRAIN and distinct pilot signatures','all actual repeat/slot identities',
            'balanced endpoint masks, choice matrices and arithmetic means','TRAIN moments and fixed dispersions',
            'bounded mean-time vertex optimality','histogram TRAIN CDF','all three confidence start objectives, convergence, bounds and selection',
            'explicit revision29 endpoint weights, missing-support exclusion','byte-exact reference calibration reuse'])
    write_json(REG,result);return result

def flag(value):return str(value).lower() in ('true','1')

def human_valid(row,name,k):
    if not flag(row.get('source_context_valid',True)) or not flag(row.get('valid_'+name,True)):return False
    try:v=float(row['choice_vision'] if name=='choice' else row[FIELDS[name]])
    except (TypeError,ValueError,KeyError):return False
    return bool(np.isfinite(v) and (v==int(v) and 0<=v<k if name=='choice' else 0<=v<=100 if name=='C' else v>0))

def moments(train,native,k):
    rows=[r for r in train if flag(r.get('source_context_valid',True))]
    valid=[r for r in native if r['choice']>=0];nw=weights(valid,False)
    def stats(v,w):
        m=float(np.average(v,weights=w));return m,float(np.average((np.asarray(v)-m)**2,weights=w))
    d=[r for r in rows if human_valid(r,'DT',k)];c=[r for r in rows if human_valid(r,'C',k)]
    paired=[r for r in rows if human_valid(r,'DT',k) and human_valid(r,'RT',k)
        and r['reaction_time_s']>=r['decision_time_s'] and flag(r.get('valid_time_pair',True))]
    # Native weights are defined before excluding missing decisions. This
    # preserves the same relative image mass as the reporting equations.
    nw=weights(native,False)[[i for i,r in enumerate(native) if r['choice']>=0]]
    md,vd=stats(np.log([r['decision_time_s'] for r in d]),weights(d,True))
    ml,vl=stats(np.log([max(r['L_s'],.0001) for r in valid]),nw)
    mm,vm=stats(np.log([max(r['reaction_time_s']-r['decision_time_s'],.0001) for r in paired]),weights(paired,True))
    mc,vc=stats(logit(np.clip([r['confidence_0_100']/100 for r in c],1e-6,1-1e-6)),weights(c,True))
    mg,vg=stats(np.log1p([r['gap_hz'] for r in valid]),nw)
    return np.clip([md-ml,np.sqrt(max(0,vd-vl)),mm,np.sqrt(vm),mc-mg,1.,np.sqrt(max(0,vc-vg))],BOUNDS[:,0],BOUNDS[:,1])

def replay(train,native,k,calibration,fold):
    rows=[r for r in train if flag(r.get('source_context_valid',True))]
    groups=sorted({(float(r['noise_level']),int(r['true_label_vision'])) for r in rows})
    valid,predicted=path_means(native,calibration);nw=weights(native,False)
    human=[];model=[];means={n:[] for n in FIELDS};errors={n:[] for n in FIELDS};missing={n:0 for n in FIELDS};observed={n:0 for n in FIELDS}
    for noise,label in groups:
        h=[r for r in rows if (r['noise_level'],r['true_label_vision'])==(noise,label) and human_valid(r,'choice',k)]
        ni=np.array([i for i,r in enumerate(native) if (r['noise_level'],r['label'])==(noise,label)],int)
        hp=np.bincount([int(r['choice_vision']) for r in h],weights=weights(h,True),minlength=k+2) if h else np.full(k+2,np.nan)
        if h:hp=hp/hp.sum()
        mp=np.bincount([native[i]['choice'] if native[i]['choice']>=0 else k if native[i]['tie'] else k+1 for i in ni],weights=nw[ni],minlength=k+2);mp=mp/mp.sum()
        human.append(hp);model.append(mp)
        vi=np.array([j for j,i in enumerate(valid) if (native[i]['noise_level'],native[i]['label'])==(noise,label)],int)
        for name,field in FIELDS.items():
            hs=[r for r in rows if (r['noise_level'],r['true_label_vision'])==(noise,label) and human_valid(r,name,k)]
            truth=float(np.average([r[field] for r in hs],weights=weights(hs,True))) if hs else None
            pred=float(np.average(predicted[name][vi],weights=nw[valid][vi])) if len(vi) else None
            means[name].append((truth,pred))
            if truth is not None:
                observed[name]+=1
                if pred is None:missing[name]+=1
                else:errors[name].append(abs(truth-pred))
    hm,mm=np.array(human),np.array(model);seen=np.isfinite(hm).all(1);mid=(hm[seen]+mm[seen])/2
    jsd=float(np.mean(np.sum(.5*rel_entr(hm[seen],mid)+.5*rel_entr(mm[seen],mid),axis=1))/np.log(2.))
    labels=np.array([g[1] for g in groups])[seen];at=np.arange(seen.sum())
    raw=dict(choice_jsd=jsd,accuracy_mae=float(np.mean(abs(hm[seen][at,labels]-mm[seen][at,labels]))))
    raw.update({dict(DT='DT_mean_mae_s',RT='RT_mean_mae_s',C='C_mean_mae')[n]:float(np.mean(v)) if v else None for n,v in errors.items()})
    saved=calibration['training']
    for n,v in raw.items():np.testing.assert_allclose(v,saved[n],rtol=0,atol=1e-9) if v is not None else saved[n] is None or (_ for _ in ()).throw(ValueError('Missing endpoint was scored'))
    np.testing.assert_allclose(hm,np.array(saved['human_response_matrix'],float),rtol=0,atol=1e-12)
    np.testing.assert_allclose(mm,saved['native_response_matrix'],rtol=0,atol=1e-12)
    for i,curve in enumerate(saved['curves']):
        if (curve['noise_level'],curve['label'])!=groups[i]:raise ValueError('Condition order changed')
        for n in FIELDS:
            for actual,value in zip(means[n][i],(curve['human'][n],curve['model'][n])):
                if actual is None:
                    if value is not None:raise ValueError('Invented mean for missing decisions')
                else:np.testing.assert_allclose(actual,value,rtol=0,atol=1e-9)
        for n in FIELDS:
            if saved['endpoint_errors'][n]['missing_model_groups']!=missing[n] or saved['endpoint_errors'][n]['observed_groups']!=observed[n]:raise ValueError('Missing group acceptance changed')
    margins=fold['human_human_margins'];components=None
    if not any(missing.values()) and all(observed.values()):
        components=dict(choice_component=.5*(raw['choice_jsd']/margins['choice_jsd']+raw['accuracy_mae']/margins['accuracy']),
            time_component=.5*(raw['DT_mean_mae_s']/margins['DT']+raw['RT_mean_mae_s']/margins['RT']),confidence_component=raw['C_mean_mae']/margins['C'])
        components['total']=sum(components.values())/3.
    return dict(raw=raw,components=components,missing=missing,observed=observed)

def check_calibration(train,native,k,fold,c):
    if c['status']!='converged':raise ValueError('Invalid fit cannot receive a valid score')
    initial=moments(train,native,k);theta=np.array(c['theta']);kind=c['confidence']['kind']
    if not np.isfinite(theta).all() or np.any(theta<BOUNDS[:,0]-1e-12) or np.any(theta>BOUNDS[:,1]+1e-12):raise ValueError('Observer parameter domain')
    np.testing.assert_allclose(theta[[1,3]],initial[[1,3]],rtol=0,atol=1e-12)
    if c['time_solver']['status']!=0:raise ValueError('Time fit not converged')
    result=replay(train,native,k,c,fold)
    if kind=='histogram':
        human=[r for r in train if flag(r.get('source_context_valid',True)) and human_valid(r,'C',k)]
        x,y=train_histogram(human,native)
        np.testing.assert_allclose(c['confidence']['x'],x,rtol=0,atol=1e-12);np.testing.assert_allclose(c['confidence']['y'],y,rtol=0,atol=1e-9)
    elif kind=='parametric':
        if c['fitted_free_parameters']!=5 or c['neural_repetitions_added']!=0:raise ValueError('Observer degrees of freedom/repetitions changed')
        v=np.array([i for i,r in enumerate(native) if r['choice']>=0]);nw=weights(native,False)[v]
        mg=float(np.average(np.log1p([native[i]['gap_hz'] for i in v]),weights=nw));center=initial[4]+initial[5]*mg
        starts=[initial[4:]]+[np.clip([center-s*mg,s,initial[6]],BOUNDS[4:,0],BOUNDS[4:,1]) for s in (.25,3.)]
        if len(c['attempts'])!=3:raise ValueError('Confidence start coverage changed')
        accepted=[]
        for a,start in zip(c['attempts'],starts):
            np.testing.assert_allclose(a['initial'],start,rtol=0,atol=1e-12)
            def loss(values):
                candidate=dict(theta=[*theta[:4],*values],confidence=dict(kind='parametric'))
                valid,pred=path_means(native,candidate);w=weights(native,False)[valid];vals=[]
                for noise,label in sorted({(r['noise_level'],r['true_label_vision']) for r in train}):
                    h=[r for r in train if (r['noise_level'],r['true_label_vision'])==(noise,label) and human_valid(r,'C',k)]
                    if not h:continue
                    truth=float(np.average([r['confidence_0_100'] for r in h],weights=weights(h,True)))
                    ix=[j for j,i in enumerate(valid) if (native[i]['noise_level'],native[i]['label'])==(noise,label)]
                    vals.append(abs(truth-np.average(pred['C'][ix],weights=w[ix]))/fold['norms']['C'] if ix else 1.)
                return float(np.mean(vals))
            first=loss(start);np.testing.assert_allclose(first,a['initial_objective'],rtol=0,atol=1e-9)
            if a['status']=='converged':
                values=np.array(a['theta']);value=loss(values)
                if not a['solver_success'] or not np.isfinite(value) or value>first+1e-8 or np.any(values<BOUNDS[4:,0]-1e-12) or np.any(values>BOUNDS[4:,1]+1e-12):raise ValueError('Invalid accepted confidence start')
                np.testing.assert_allclose(value,a['objective'],rtol=0,atol=1e-9);accepted.append((value,a['start']))
        if not accepted:raise ValueError('No converged confidence starts')
        choice=min(accepted)
        if c['selected_start']!=choice[1]:raise ValueError('Confidence start not selected on ownTRAIN minimum')
        np.testing.assert_allclose(theta[4:],c['attempts'][choice[1]]['theta'],rtol=0,atol=0)
        np.testing.assert_allclose(choice[0],c['confidence_training_objective'],rtol=0,atol=1e-9)
    else:raise ValueError('Unregistered confidence model')
    target=make_target(train,k,norms=fold['norms'])
    return dict(status='verified',kind=kind,replay=result,time_optimality=time_vertex_check(target,native,c),held_outcomes_used=False)

def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve();tick,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('Keep every independent review attempt')
    registration=read(REG)
    for n,d in registration['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Prospective review source changed')
    reg=bound(registration['fitter_registration']);ledger=read(fits/'outer_ledger.json');plan=bound(ledger['plan'])
    if ledger['registration']!=registration['fitter_registration'] or plan['registration']!=ledger['registration']:raise ValueError('Fitter registration differs')
    output.mkdir(parents=True);checked=[];invalid=[];reuses=[]
    try:
        if plan.get('reference_observers'):
            previous=bound(plan['reference_observers'])
            if previous['registration']!=ledger['registration']:raise ValueError('Reference fitter registration differs')
        for attempt in ledger['attempts']:
            task=attempt['task'];k=int(task[0]);saved=bound(attempt['result'])
            if attempt['returncode']!=0 or saved['status']!='TRAIN_attempts_terminal' or len(saved['contexts'])!=10:raise ValueError('Fitter attempt incomplete')
            protocol,ids,samples,arms=checked_inputs(reg,task,plan.get('candidate_bank'))
            human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task];sources={samples[i]['source_id'] for i in ids}
            for entry in saved['contexts']:
                grouping=entry['grouping'];fold=next(f for f in protocol['tasks'][task]['folds'][grouping] if f['fold']==entry['fold'])
                field='source_id' if grouping=='source' else 'subject_id';full=[r for r in human if r[field] in fold['train_ids']]
                if training_signature(full)!=fold['train_signature'] or set(fold['train_ids'])&set(fold['validation_ids']):raise ValueError('Original fold mismatch')
                train=[r for r in full if r['source_id'] in sources];proof=entry['TRAIN_proof']
                if proof['original_ownTRAIN_signature']!=fold['train_signature'] or proof['pilot_TRAIN_signature']!=training_signature(train) or proof['pilot_TRAIN_rows']!=len(train) or proof['original_ownTRAIN_rows']!=len(full) or proof['source_ids']!=sorted({r['source_id'] for r in train}):raise ValueError('Pilot/full TRAIN scope changed')
                if set(entry['models'])!=set(arms):raise ValueError('Missing/duplicate native arm')
                for arm,model in entry['models'].items():
                    meta=dict(task=task,context=entry['name'],arm=arm)
                    if not arms[arm]['eligible']:
                        if model['status']!='ineligible_native_controls' or model['v29_objective'] is not None:raise ValueError('Failed control got a score')
                        invalid.append(dict(meta,status=model['status']));continue
                    if model.get('reused_exactly'):
                        old=bound(next(a for a in previous['attempts'] if a['task']==task)['result']);oldmodel=next(c for c in old['contexts'] if c['name']==entry['name'])['models']['reference']
                        if {n:v for n,v in model.items() if n!='reused_exactly'}!=oldmodel:raise ValueError('Reference calibration was changed')
                        reuses.append(meta)
                    fitted=bound(model['TRAIN_result']);values=[r for r in arms[arm]['rows'] if r['source_id'] in set(proof['source_ids'])]
                    if fitted['pilot_TRAIN_signature']!=proof['pilot_TRAIN_signature'] or fitted['human_rows']!=len(train) or fitted['native_paths']!=len(values) or fitted['held_evaluation_performed']:raise ValueError('Wrong calibration support')
                    if fitted['status'] not in ('TRAIN_calibration_locked','invalid_missing_behavioral_support'):
                        if fitted.get('v29_objective') is not None:raise ValueError('Invalid fit received a GP score')
                        invalid.append(dict(meta,status=fitted['status']));continue
                    checks=[check_calibration(train,values,k,fold,c) for c in fitted['calibrations'].values()]
                    rec=next(c for c in checks if c['kind']=='parametric')['replay'];objective=fitted['v29_objective']
                    for n,v in rec['raw'].items():
                        if v is None:
                            if objective['raw'][n] is not None:raise ValueError('Missing endpoint raw score')
                        else:np.testing.assert_allclose(v,objective['raw'][n],rtol=0,atol=1e-9)
                    if objective['original_TRAIN_margins']!=fold['human_human_margins']:raise ValueError('Original margins changed')
                    if rec['components'] is None:
                        if objective['total'] is not None or fitted['status']!='invalid_missing_behavioral_support':raise ValueError('Missing group got valid GP score')
                    else:
                        if fitted['status']!='TRAIN_calibration_locked':raise ValueError('Valid fit mislabeled')
                        for n,v in rec['components'].items():np.testing.assert_allclose(v,objective[n],rtol=0,atol=1e-9)
                    checked.append(dict(meta,status=fitted['status'],TRAIN_result=model['TRAIN_result'],checks=checks))
        result=dict(schema='independent_Wang_BO_observer_TRAIN_verification_v29',status='verified' if not invalid else 'verified_available_invalid_preserved',
            checked=checked,invalid=invalid,exact_reference_reuses=reuses,observer_ledger=bind(fits/'outer_ledger.json'),review_registration=bind(REG),
            actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_fits=False,new_native_paths=0,
            held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
        write_json(output/'TRAIN_verification.json',result);return result
    except Exception as exc:
        write_json(output/'failure.json',dict(status='review_failed',error=type(exc).__name__+': '+str(exc),checked=checked,invalid=invalid,
            observer_ledger=bind(fits/'outer_ledger.json'),review_registration=bind(REG),actual_process_seconds=time.process_time()-cpu,new_fits=False))
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--fits',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    result=register() if a.register else review(a.fits,a.output)
    print(json.dumps(dict(status=result.get('status'),checked=len(result.get('checked',[])),invalid=len(result.get('invalid',[])))))
