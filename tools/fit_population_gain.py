"""OwnTRAIN grouped scalar mixture fitting after full independent native review.

No new trajectories, participant parameters, observers or held scoring here.
The fixed human-trained K3 head predates this conditional calibration study;
inner validation is not a fresh whole-pipeline generalization experiment.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from datetime import datetime,timezone
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.population_gain_api import read,sha,bind,BASE,DESIGN
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.v30_native_behavior_inputs import load_paths,bound
from tools.screen_nmda_charge_choices import own_rows
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.pooled_observation import make_target
from behavioral.pilot.observation import make_native
from behavioral.research.population_gain_fit import metrics,objective,mixture,fit_lambda,GUARDS

REG=ROOT/'research/POPULATION_COMMON_GAIN_FIT_POLICY_20261104_v30.json'


def register():
    if REG.exists():raise FileExistsError('Preserve every prospective calibration policy')
    design=read(DESIGN)
    names=['behavioral/research/population_gain_fit.py','tools/fit_population_gain.py',
           'tools/v30_native_behavior_inputs.py','tools/screen_nmda_charge_choices.py',
           'behavioral/pilot/observation.py','behavioral/research/pooled_observation.py']
    value=dict(schema='prospective_actual_component_population_gain_choice_policy_v30',
        recorded_at=datetime.now(timezone.utc).isoformat(),design=bind(DESIGN),
        jobs_manifest=read(ROOT/'research/POPULATION_COMMON_GAIN_EXECUTION_20261104_v30.json')['jobs_manifest'],
        protocol=design['protocol'],cached_ON=bind(BASE/'cached_ON_readouts_01/preparation.json'),
        cached_ON_seal=bind(ROOT/'research/CACHED_ON_READOUT_REVIEW_20261104_v30.json'),
        prior_costs=bind(BASE/'population_gain_costs_in_flight_01.json'),
        source_sha256={n:sha(ROOT/n) for n in names},families=['moderate','wide'],
        scientific_scope='Conditional source0-ownTRAIN gain-distribution calibration on the already fixed head; K3 head previously used human outerTRAIN choices. Inner scores do not constitute unseen validation of that head or the whole adaptive pipeline.',
        target_scope='Filter original source0 TRAIN metadata before behavioral parsing; then fixed pilot sources/all20people/all5noises. No original outer-held outcomes.',
        split='Five balanced source folds: SHA256 seed0|population-gain-inner|label|source, round-robin. All noises/source remain together, two sources/class/fold.',
        loss='Original .5*(JSD/original_outerTRAIN_HH_JSD+accuracyMAE/original_outerTRAIN_HH_accuracy); these preregistered objective-unit constants are not newly learned input features or inner-response normalizations.',
        fitting='One scalar lambda per family, deterministic convex subgradient bisection<=128steps plus endpoints/allaccuracykinks; stationary tolerance1e-7, finite/no-worse-than-lambda0. Preserve every fit including invalid.',
        selection='Minimum mean five-inner-validation choice loss; reference favored within1e-12; moderate beforewide exactties. After selection, refit that familylambda on full pilotTRAIN. No per-person/class/noise parameters.',
        promotion='All actual component controls eligible; complete5folds; >=5percent conditional innerCV choice loss improvement; at least3of5folds improve; every original aggregate choice/accuracy/bias/tie/timeout guard nonworse1e-12. This qualifies only a full-ownTRAIN confirmation, never best replacement/held acceptance.',
        choice_guards=list(GUARDS),nonworse_tolerance=1e-12,required_CV_improvement=.05,
        noimage='OwninnerTRAIN noise-only response distributions with no image/category feature, same balanced response weighting; score on correspondinginnerheld sources.',
        identifiability='Persistent-person and per-trial common-gain distributions have identical pooled marginal predictions. Current objective cannot identify persistence or individual gain values. A separate source-split person association check is required for that claim.',
        neural_scope='R3actual trajectories percomponent/image; analytical population marginal weights are not extra trajectories. No synthetic choices/latencies/confidence for omissions.',
        behavior_changed_by_fitter='Only group mixtureweights; SNN/head/nativecomponents/circuit/readout and originalhumanrows unchanged.',
        raw_humans_uploaded=False,new_observer_fits=0,held_evaluation_performed=False,best_replaced=False,human_fit_accepted=False,goal_complete=False)
    write_json(REG,value);return value


def inputs(bank_path):
    reg=read(REG)
    for name,h in reg['source_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('Prospective fitting source changed')
    bank=read(bank_path)
    if (bank['status']!='verified' or bank['schema']!='verified_persistent_population_gain_component_R3_v30'
            or bank['design']!=reg['design'] or bank['jobs_manifest']!=reg['jobs_manifest']
            or bank['native_data_paths']!=3150 or len(bank['candidates'])!=6 or len(bank['jobs'])!=6
            or any(j['status']!='verified' for j in bank['jobs'])):
        raise ValueError('All six independently verified actual native component banks required before human fitting')
    design,manifest,protocol=map(bound,(reg['design'],reg['jobs_manifest'],reg['protocol']))
    cache,seal=map(bound,(reg['cached_ON'],reg['cached_ON_seal']))
    cached_review=bound(seal['independent_review'])
    if seal['preparation']!=reg['cached_ON'] or cached_review['status']!='verified' or cached_review['preparation']!=reg['cached_ON']:
        raise ValueError('Exact cached ON independent replay required')
    if sha(protocol['dataset']['trials_path'])!=protocol['dataset']['trials_sha256']:
        raise ValueError('Original25200humanobservations changed')
    tasks={}
    for task in ('3class','4class'):
        jobs=[j for j in manifest['jobs'] if j['tasks']==[task]];k=int(task[0]);spec=jobs[0]['population_gain_design'];ids=spec['image_indices']
        fold=next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold']==0)
        arm=next(a for a in cache['arms'] if a['task']==task and a['arm']=='protected20')
        if arm['image_indices']!=ids or arm['policy']!=jobs[0]['decision_readout']:
            raise ValueError('Matched exact reference image/readout support differs')
        ref,streams=load_paths(arm['endpoint'],ids,task,arm['policy']);paths={1.:ref};endpoints={'1.':arm['endpoint']}
        for r in ref:
            if any(r['setting'][n]!=spec['base'][n] for n in ('gain','contrast','window_ms','mapping_sha256','evidence_case')):
                raise ValueError('Cached reference is another head/gain/contrast/window')
        for job in jobs:
            entry=next(c for c in bank['candidates'] if c['job']==job['job']);f=job['population_gain_design']['gain_fraction']
            if (entry['candidate']!=job['native_plan']['candidates'][0] or entry['image_indices']!=ids
                    or entry['common_gain_fraction']!=f or entry['native_paths']!=3*len(ids)):
                raise ValueError('Native component coverage/model identity differs')
            endpoint=dict(path=entry['endpoint_path'],sha256=entry['endpoint_sha256'])
            rows,paired=load_paths(endpoint,ids,task,job['decision_readout'],entry['candidate'])
            if paired!=streams:raise ValueError('All components must use exact paired original image/noise/label/slot/seed streams')
            paths[f]=rows;endpoints[str(f)]=endpoint
        sources={r['source_id'] for r in ref}
        full=own_rows(protocol['dataset']['trials_path'],task,fold)
        train=[r for r in full if r['source_id'] in sources]
        if (len(sources)!=10*k or len(train)!=20*len(ids) or fold['train_signature']!=spec['owner']['original_ownTRAIN_signature']):
            raise ValueError('All20people and exact source0 ownTRAIN pilot support required')
        source_label={r['source_id']:r['label'] for r in ref};source_fold={}
        for label in range(k):
            ordered=sorted((s for s in sources if source_label[s]==label),key=lambda s:hashlib.sha256(('seed0|population-gain-inner|'+str(label)+'|'+s).encode()).hexdigest())
            for n,s in enumerate(ordered):source_fold[s]=n%5
        eligible=all(c['readout_eligible'] for c in bank['candidates'] if c['task']==task)
        tasks[task]=dict(k=k,fold=fold,train=train,paths=paths,endpoints=endpoints,source_fold=source_fold,
                         component_controls_eligible=eligible,pilot_TRAIN_signature=training_signature(train))
    return reg,tasks


def fit(bank_path,output):
    tick,cpu=time.monotonic(),time.process_time();output=Path(output).resolve()
    if output.exists():raise FileExistsError('Reconcile prior live/terminal fit; never duplicate')
    reg,tasks=inputs(bank_path);output.mkdir(parents=True)
    ledger=dict(status='running',pid=os.getpid(),registration=bind(REG),native_bank=bind(bank_path),tasks={},
                neural_trajectories_created=0,new_observer_fits=0,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    with state_lock(output/'outer_ledger.json'):
        for task,c in tasks.items():
            k=c['k'];folds=[];margins=c['fold']['human_human_margins'];task_cpu=time.process_time()
            for inner in range(5):
                source_fit={s for s,f in c['source_fold'].items() if f!=inner};source_val=set(c['source_fold'])-source_fit
                human_fit=[r for r in c['train'] if r['source_id'] in source_fit];human_val=[r for r in c['train'] if r['source_id'] in source_val]
                hfit=make_target(human_fit,k,norms=c['fold']['norms']).matrix
                hval=make_target(human_val,k,norms=c['fold']['norms']).matrix
                trainmat={g:make_native([r for r in v if r['source_id'] in source_fit],k).matrix for g,v in c['paths'].items()}
                valmat={g:make_native([r for r in v if r['source_id'] in source_val],k).matrix for g,v in c['paths'].items()}
                # No image/category enters the prediction: same distribution
                # for every class at a given noise, learned on this innerTRAIN.
                noimage=np.repeat(hfit.reshape(5,k,k+2).mean(1)[:,None,:],k,axis=1).reshape(5*k,k+2)
                row=dict(inner=inner,train_sources=sorted(source_fit),validation_sources=sorted(source_val),
                    TRAIN_signature=training_signature(human_fit),validation_signature=training_signature(human_val),
                    human_validation_matrix=hval.tolist(),reference_matrix=valmat[1.].tolist(),
                    reference_loss=objective(hval,valmat[1.],k,margins),noimage_matrix=noimage.tolist(),
                    noimage_loss=objective(hval,noimage,k,margins),families={})
                for family in reg['families']:
                    result=fit_lambda(hfit,trainmat,family,k,margins)
                    if result['status']=='converged':
                        prediction=mixture(valmat,family,result['lam'],k)
                        result.update(validation_matrix=prediction.tolist(),validation_loss=objective(hval,prediction,k,margins))
                    row['families'][family]=result
                folds.append(row)
                ledger['tasks'][task]=dict(status='fitting',folds=folds)
                write_json(output/'outer_ledger.json',ledger)
                print(json.dumps(dict(task=task,phase='population_weight_inner_fold',done=inner+1,total=5)),flush=True)
            human=make_target(c['train'],k,norms=c['fold']['norms']).matrix
            reference=np.mean([r['reference_matrix'] for r in folds],axis=0)
            if not np.allclose(human,np.mean([r['human_validation_matrix'] for r in folds],axis=0),rtol=0,atol=1e-12):
                raise ValueError('OOF averaging changes original balanced subject/source weighting')
            ref_loss=float(np.mean([r['reference_loss'] for r in folds]));scores={'reference':ref_loss};summaries={}
            for family in reg['families']:
                if any(r['families'][family]['status']!='converged' for r in folds):
                    summaries[family]=dict(status='invalid_inner_fit_preserved');continue
                prediction=np.mean([r['families'][family]['validation_matrix'] for r in folds],axis=0)
                loss=float(np.mean([r['families'][family]['validation_loss'] for r in folds]));scores[family]=loss
                a,b=metrics(human,prediction,k),metrics(human,reference,k)
                guards={n:a[n]<=b[n]+reg['nonworse_tolerance'] for n in GUARDS}
                improved=sum(r['families'][family]['validation_loss']<r['reference_loss']-1e-12 for r in folds)
                gain=(ref_loss-loss)/ref_loss if ref_loss>0 else 0.
                summaries[family]=dict(status='complete_conditional_innerCV',validation_loss=loss,reference_loss=ref_loss,
                    choice_loss_improvement=gain,improved_folds=improved,choice_guards=guards,
                    candidate_metrics=a,reference_metrics=b,OOF_matrix=prediction.tolist(),
                    eligible_for_full_ownTRAIN_confirmation=bool(c['component_controls_eligible'] and all(guards.values()) and gain>=reg['required_CV_improvement'] and improved>=3))
            selected=min(scores,key=lambda name:(scores[name],('reference','moderate','wide').index(name)))
            if scores[selected]>=ref_loss-1e-12:selected='reference'
            allmat={g:make_native(rows,k).matrix for g,rows in c['paths'].items()}
            final={family:fit_lambda(human,allmat,family,k,margins) for family in reg['families']}
            ledger['tasks'][task]=dict(status='all_attempts_terminal',folds=folds,family_summaries=summaries,
                selected_by_innerCV=selected,full_pilot_TRAIN_fits=final,component_controls_eligible=c['component_controls_eligible'],
                endpoints=c['endpoints'],pilot_TRAIN_signature=c['pilot_TRAIN_signature'],original_ownTRAIN_signature=c['fold']['train_signature'],
                fixed_original_human_human_margins=margins,human_rows=len(c['train']),people=20,sources=len(c['source_fold']),
                image_count=len(c['paths'][1.])//3,actual_paths_per_component=len(c['paths'][1.]),
                mixture_weights_not_new_neural_trials=True,new_final_identity=False,source_folds=c['source_fold'],
                persistence_not_identifiable_from_current_pooled_loss=True,actual_process_seconds=time.process_time()-task_cpu)
            write_json(output/'outer_ledger.json',ledger)
        ledger.update(status='all_attempts_terminal',wall_seconds=time.monotonic()-tick,actual_process_seconds=time.process_time()-cpu,
                      new_raw_native_paths=3150,reused_native_paths=1050,best_replaced=False)
        write_json(output/'outer_ledger.json',ledger)
    return ledger


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register',action='store_true')
    p.add_argument('--bank',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.register:r=register()
    elif a.bank and a.output:r=fit(a.bank,a.output)
    else:p.error('--register or both --bank and --output required')
    print(json.dumps(dict(status=r.get('status','registered'),human_fit_accepted=False)))
