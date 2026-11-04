"""Registered single-family K3 follow-up, using existing measured native paths.

Inner scores condition on the previously human-trained fixed head. They are not
independent validation of that head or the complete adaptive modeling process.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key] = '1'
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import numpy as np
from tools.population_gain_api import read, bind, sha, BASE
from tools.fit_population_gain import inputs, REG as PARENT_REG
from tools.kaggle_parallel_vision import write_json, state_lock
from behavioral.research.log_population_gain import FAMILY, mixture, fit_alpha
from behavioral.research.population_gain_fit import metrics, objective, GUARDS
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.pooled_observation import make_target
from behavioral.pilot.observation import make_native

REG = ROOT/'research/LOG_POPULATION_GAIN_POLICY_20261104_v30.json'


def register(bank):
    if REG.exists(): raise FileExistsError('Preserve prospective policy')
    if read(bank)['status'] != 'verified': raise ValueError('Independent native proof required')
    parent = read(PARENT_REG)
    sources = ['behavioral/research/log_population_gain.py', 'tools/fit_log_population_gain.py',
               'tools/review_log_population_gain.py', 'behavioral/research/population_gain_fit.py',
               'tools/review_population_gain.py']
    result = dict(schema='prospective_log_symmetric_native_population_gain_v30',
        recorded_at=datetime.now(timezone.utc).isoformat(), status='registered_before_new_fit',
        parent_policy=bind(PARENT_REG), native_bank=bind(bank),
        failure_directed_scope=bind(ROOT/'research/POPULATION_GAIN_FOLLOWUP_20261104_v30.json'),
        prior_numeric_costs=bind(BASE/'population_local_costs_01.json'),
        source_sha256={n: sha(ROOT/n) for n in sources}, task='3class', family=FAMILY,
        law='P(f=.5)=alpha/2,P(f=1)=1-alpha,P(f=2)=alpha/2;alpha in[0,1]. Elog(f)=0,E(f)=1+alpha/4.',
        scientific_change='Changes both variance and arithmetic mean. Not the closed fixed-arithmetic-mean control, not a technical retry. No mechanistic or person-persistence identification from pooled marginals.',
        data_scope='Exactly previous source0 ownTRAIN pilot,10sources/class,all5noises/all20people; same frozen human-trained head. Original outer-held outcomes excluded.',
        inner_validation_limit='Conditional calibration only; fixed K3 head previously learned outerTRAIN human choices. No unseen head/pipeline validation claim.',
        folds='Byte-identical five balanced inner source folds inherited from parent policy; all noises/source grouped.',
        loss=parent['loss'], fitting='One convex scalar alpha,<=128bisections plus endpoints/accuracykinks;finite,no-worse-start,stationarity1e-7. Reference preferred within1e-12.',
        choice_guards=list(GUARDS), nonworse_tolerance=parent['nonworse_tolerance'],
        required_CV_improvement=parent['required_CV_improvement'], required_improved_folds=3,
        promotion='All five original aggregate guards must be nonworse, >=5% mean conditional-inner loss gain, >=3/5improved folds, eligible native controls. Also full-pilot fixed-alpha fit must not regress on any original guard. Only qualifies confirmation, not held/full-human-fit acceptance.',
        MC_precision='R3 per measured component; stratified weighted mixtures do not have matched reference Monte Carlo precision. Repeat-pair/off-diagonal sensitivity only descriptive after fitting, no unbiased adaptive estimate. Actual matched-reference precision required before promotion beyond pilot.',
        mean_variance_confound_control='Before any native confirmation compare actual constant gain16*(1+alpha/4), matched reference, and discrete gain law. No interpolation of neural trajectories.',
        K4='No fit: native omission algebra fails every context for positive log-spread; different task evidence requires its own scope audit.',
        no_new_observers_before_choice_eligibility=True, raw_humans_uploaded=False,
        new_native_paths=0, held_evaluation_performed=False, best_replaced=False, human_fit_accepted=False, goal_complete=False)
    write_json(REG,result)
    return result


def checked_inputs():
    reg = read(REG)
    if reg['parent_policy'] != bind(PARENT_REG): raise ValueError('Parent policy changed')
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name) != digest: raise ValueError('Registered source changed: '+name)
    if bind(reg['native_bank']['path']) != reg['native_bank']: raise ValueError('Native bank changed')
    _,tasks = inputs(reg['native_bank']['path'])
    return reg,tasks['3class']


def fit(output):
    tick,cpu = time.monotonic(),time.process_time()
    output = Path(output).resolve()
    if output.exists(): raise FileExistsError('Reconcile prior terminal/live fitter; no duplicates')
    reg,c = checked_inputs()
    k=c['k']; margins=c['fold']['human_human_margins']; output.mkdir(parents=True)
    ledger=dict(status='running',pid=os.getpid(),registration=bind(REG),native_bank=reg['native_bank'],
                task='3class',folds=[],source_folds=c['source_fold'],endpoints=c['endpoints'],
                pilot_TRAIN_signature=c['pilot_TRAIN_signature'],human_rows=len(c['train']),
                people=20,new_native_paths=0,new_observer_fits=0,held_evaluation_performed=False)
    with state_lock(output/'outer_ledger.json'):
        for inner in range(5):
            sf={s for s,f in c['source_fold'].items() if f!=inner};sv=set(c['source_fold'])-sf
            hf=[r for r in c['train'] if r['source_id'] in sf];hv=[r for r in c['train'] if r['source_id'] in sv]
            hfit=make_target(hf,k,norms=c['fold']['norms']).matrix
            hval=make_target(hv,k,norms=c['fold']['norms']).matrix
            train={g:make_native([r for r in rows if r['source_id'] in sf],k).matrix for g,rows in c['paths'].items()}
            val={g:make_native([r for r in rows if r['source_id'] in sv],k).matrix for g,rows in c['paths'].items()}
            fitted=fit_alpha(hfit,train,k,margins)
            noiseonly=np.repeat(hfit.reshape(5,k,k+2).mean(1)[:,None,:],k,axis=1).reshape(5*k,k+2)
            row=dict(inner=inner,TRAIN_signature=training_signature(hf),validation_signature=training_signature(hv),
                     human_validation_matrix=hval.tolist(),reference_matrix=val[1.].tolist(),
                     reference_loss=objective(hval,val[1.],k,margins),noimage_matrix=noiseonly.tolist(),
                     noimage_loss=objective(hval,noiseonly,k,margins),fit=fitted)
            if fitted['status']=='converged':
                pred=mixture(val,fitted['alpha'],k)
                row.update(validation_matrix=pred.tolist(),validation_loss=objective(hval,pred,k,margins))
            ledger['folds'].append(row);write_json(output/'outer_ledger.json',ledger)
            print(json.dumps(dict(task='3class',phase='log_gain_inner_fit',done=inner+1,total=5)),flush=True)
        human=make_target(c['train'],k,norms=c['fold']['norms']).matrix
        raw={g:make_native(rows,k).matrix for g,rows in c['paths'].items()}
        final=fit_alpha(human,raw,k,margins)
        if all(r['fit']['status']=='converged' for r in ledger['folds']):
            pred=np.mean([r['validation_matrix'] for r in ledger['folds']],axis=0)
            reference=np.mean([r['reference_matrix'] for r in ledger['folds']],axis=0)
            if not np.allclose(human,np.mean([r['human_validation_matrix'] for r in ledger['folds']],axis=0),rtol=0,atol=1e-12):
                raise ValueError('Balanced OOF target averaging differs')
            loss=float(np.mean([r['validation_loss'] for r in ledger['folds']]))
            baseline=float(np.mean([r['reference_loss'] for r in ledger['folds']]))
            candidate,ref=metrics(human,pred,k),metrics(human,reference,k)
            guards={n:candidate[n]<=ref[n]+1e-12 for n in GUARDS}
            gain=(baseline-loss)/baseline if baseline>0 else 0.
            improved=sum(r['validation_loss']<r['reference_loss']-1e-12 for r in ledger['folds'])
            finalmetrics=metrics(human,mixture(raw,final['alpha'],k),k) if final['status']=='converged' else None
            finalguards={n:finalmetrics[n]<=ref[n]+1e-12 for n in GUARDS} if finalmetrics else {}
            eligible=bool(c['component_controls_eligible'] and all(guards.values()) and gain>=reg['required_CV_improvement']
                          and improved>=3 and finalmetrics and all(finalguards.values()))
            ledger['summary']=dict(status='complete_conditional_innerCV',validation_loss=loss,reference_loss=baseline,
                choice_loss_improvement=gain,improved_folds=improved,choice_guards=guards,candidate_metrics=candidate,
                reference_metrics=ref,OOF_matrix=pred.tolist(),selected_by_innerCV=FAMILY if loss<baseline-1e-12 else 'reference',
                full_pilot_TRAIN_metrics=finalmetrics,full_pilot_TRAIN_guards=finalguards,
                eligible_for_native_confirmation=eligible)
        else: ledger['summary']=dict(status='invalid_inner_fit_preserved',eligible_for_native_confirmation=False)
        ledger.update(status='all_attempts_terminal',full_pilot_TRAIN_fit=final,
            actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
            best_replaced=False,human_fit_accepted=False,goal_complete=False)
        write_json(output/'outer_ledger.json',ledger)
    return ledger


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--register',action='store_true');p.add_argument('--bank',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.register and a.bank: r=register(a.bank)
    elif a.output: r=fit(a.output)
    else: p.error('--register --bank or --output required')
    print(json.dumps(dict(status=r.get('status'),summary=r.get('summary'),new_native_paths=0)))
