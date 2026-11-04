"""Five matched confidence mappings on the protected K4 actual-R10 reference.

One original source0 ownTRAIN context; conditional inner validation, not a new
held-population result or a rescue of the reference's failed choice acceptance.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.log_gain_native_api import read,bind,sha,BASE
from tools.v30_native_behavior_inputs import bound
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.cpu_fit_slots import reserve
from tools.screen_nmda_charge_choices import own_rows
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.pooled_observation import make_target,fit_histogram,_native_group,_pool
from behavioral.pilot.observation import make_native
from behavioral.research.case_locked_readout import require_row_policy
from behavioral.research import mean_confidence_transfer as numeric
from behavioral.research import ordinal_confidence as ordinal
from tools.summarize_pooled_human_fit import learn_noimage

REG=ROOT/'research/INCUMBENT_K4_CONFIDENCE_SELECTION_20261104_v30.json'
FAMILIES=('M0','M1','histogram','ordinal3','ordinal5')


def partition(paths):
    labels={r['source_id']:r['label'] for r in paths};split={}
    for label in range(4):
        order=sorted((s for s,v in labels.items() if v==label),key=lambda s:hashlib.sha256(('incumbent-confidence-source0-seed0|'+s).encode()).hexdigest())
        for i,s in enumerate(order):split[s]=i%5
    return split


def register():
    if REG.exists():raise FileExistsError('Preserve prospective incumbent-map policy')
    old=read(ROOT/'research/NATIVE_IMAGE_PARAMETER_AND_RECURRENCE_STUDY_20261104_v30_r02.json')
    ref=bound(old['cached_K4_ON_R10_bank']);entry=next(v for v in ref['jobs'] if v['task']=='4class')
    sources=['tools/refine_incumbent_confidence.py','tools/review_incumbent_confidence.py',
        'behavioral/research/mean_confidence_transfer.py','behavioral/research/ordinal_confidence.py',
        'behavioral/research/pooled_observation.py','tools/review_ordinal_confidence.py',
        'tools/review_mean_confidence_transfer.py']
    value=dict(schema='prospective_protected_K4_R10_confidence_family_refinement_v30',
        recorded_at=datetime.now(timezone.utc).isoformat(),status='registered_before_new_ownTRAIN_fits',
        user_priority=bind(ROOT/'research/BEST_FIT_REFINEMENT_PRIORITY_20261104_v30.json'),
        confidence_authorization=bind(ROOT/'research/CONFIDENCE_MAPPING_SELECTION_AUTHORIZATION_20261104_v30.json'),
        protected_best=bind(ROOT/'research/CURRENT_BEST_FIT_DISPLAY_20261103.json'),
        reference_native_bank=old['cached_K4_ON_R10_bank'],endpoint=dict(path=entry['endpoint_path'],sha256=entry['endpoint_sha256']),
        protocol=old['protocol'],native_policy=entry['decision_readout'],families=list(FAMILIES),
        task='4class',context='source_0',native_repetitions=10,
        frozen_model='Exact visual-TRAINhead03ab/checkpoint295e/defaultfull2000Wang,gain8,contrast1,50--1050ms,protected20Hz/50msdwell/gate0. No SNN/head/neural/input/readout changes.',
        data_scope='All original source0TRAIN people/sources/noises; filter task/source metadata before humanoutcomes. Originalouterheld human outcomes never parsed. Existing nativeR10 bank is reused only.',
        split='SHA256 incumbent-confidence-source0-seed0|source,class-balanced roundrobin5. Eachclass has28sources: folds6/6/6/5/5. Allnoises/source together. Scale/model learned only on corresponding innerTRAIN.',
        fitting='Unchanged numericM0/M1 Powell3starts/120s/2000eval perattempt;M1 warm from sameinnerM0. Ordinal3/5 SLSQP3starts/120s/2000eval,KKT<=1e-4,finite/no-worse-start. Histogram deterministicweightedTRAINCDF. Invalidattempts/models receive no validscore.',
        selection='Weightedmean inner-held class/noise raw0--100 meanCMAE,foldweights=numberheldsources/112. Complete5folds required. Within.001rawpoints prefer M0 thenM1 thenordinal3 thenordinal5 thenhistogram. No originalouterheld selection.',
        reports='Everyfamily/noimage control,OOFclass/noise means andweightedfoldMAE;same-resolution ordinalRPS secondary. No cross-categorycount RPS ranking. No finalfull-data observer refit yet: require independent review first.',
        noimage='Learn confidence mean bynoise on eachinnerTRAIN only;no image/class predictor. Report asstrongcontrol. Neural map improvement doesnotclaimmeaningful neuralconfidence ifthiscontrol remainsbetter.',
        scope_limit='Same-cohort adaptiveinternal map-only study,not independent wholepipeline/newpopulationvalidation. Doesnotfixchoices/DT/RT or replacebestmodel. No omissionconfidence is created.',
        primary_original_means_and_200_margins_unchanged=True,operational_worker_watchdog_seconds=7200,max_single_thread_fitters=1,
        source_sha256={n:sha(ROOT/n) for n in sources},prior_costs=bind(BASE/'log_gain_local_costs_02.json'),
        new_neural_paths=0,new_final_observer=0,original_held_outcomes_used=False,best_replaced=False,human_fit_accepted=False,goal_complete=False)
    write_json(REG,value);return value


def inputs():
    reg=read(REG)
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered map source changed: '+n)
    bank=bound(reg['reference_native_bank']);protocol=bound(reg['protocol'])
    if bank['status']!='verified' or sha(protocol['dataset']['trials_path'])!=protocol['dataset']['trials_sha256']:raise ValueError('Verified native bank/original humanrows required')
    fold=next(f for f in protocol['tasks']['4class']['folds']['source'] if f['fold']==0)
    allowed=set(fold['train_ids']);native=[];seen=set();physical=set()
    if bind(reg['endpoint']['path'])!=reg['endpoint']:raise ValueError('Native endpoint changed')
    with Path(reg['endpoint']['path']).open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['source_id'] not in allowed:continue
            if row['task']!='4class' or row['split']!='test_noisy' or row['repeat'] not in range(10):raise ValueError('Wrong native scope')
            require_row_policy(row,reg['native_policy']);p=row['physical_native_path'];key=row['index'],row['repeat'];actual=tuple(p[n] for n in ('ref','version','batch','slot','seed'))
            s=row['setting']
            if (key in seen or actual in physical or p['version']!=1 or p['seed']!=2026110201 or p['slot']!=row['slot']
                    or s['mapping_sha256']!='03ab44a8d98c7a2e80d1847a450060a20842b4130fb01264c744c8b1fd7bc14c'
                    or s['gain']!=8. or s['contrast']!=1. or s['window_ms']!=1000.):raise ValueError('Frozen native identity/stream changed')
            seen.add(key);physical.add(actual);native.append(row)
    images={r['index'] for r in native}
    if len(native)!=5600 or len(images)!=560 or len(allowed)!=112 or seen!={(i,r) for i in images for r in range(10)}:
        raise ValueError('All112originalTRAINsources,560images,actualR10 required')
    train=own_rows(protocol['dataset']['trials_path'],'4class',fold)
    if len(train)!=11200:raise ValueError('All20people and11200originalownTRAINhumanrows required')
    return reg,protocol,fold,train,native,partition(native)


def predict(native,model,name):
    if name in ('M0','M1'):return numeric.means(native,model)
    if name.startswith('ordinal'):return ordinal.prediction(native,model)[1]
    group,w,total=_native_group(native)
    return _pool(np.interp(np.expm1(native.log_gap),model['x'],model['y']),group,w,total)


def run(output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Reconcile prior active/terminal fitter; never duplicate')
    cpu,tick=time.process_time(),time.monotonic();reg,protocol,fold,train,paths,split=inputs();output.mkdir(parents=True)
    state=dict(schema='protected_incumbent_confidence_CPU_progress_v30',status='running',pid=os.getpid(),registration=bind(REG),
        task='4class',context='source_0',native_paths=5600,native_R=10,completed_folds=0,new_neural_paths=0,goal_complete=False)
    def progress(value):
        state.update(value,wall_seconds=time.monotonic()-tick,updated_at=datetime.now(timezone.utc).isoformat());write_json(output/'progress.json',state)
        print('INCUMBENT_CONFIDENCE '+json.dumps(value),flush=True)
    records=[];error=None;terminal='incomplete_preserved'
    try:
        with state_lock(output/'outer_ledger.json'),reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
            for inner in range(5):
                if time.monotonic()-tick>reg['operational_worker_watchdog_seconds']:raise TimeoutError('Map refinement operational watchdog')
                folder=output/f'fold{inner}';folder.mkdir();sf={s for s,f in split.items() if f!=inner};sv=set(split)-sf
                hf=[r for r in train if r['source_id'] in sf];hv=[r for r in train if r['source_id'] in sv]
                nr=[r for r in paths if r['source_id'] in sf];nv=[r for r in paths if r['source_id'] in sv]
                hfit=make_target(hf,4,norms=fold['norms']);hval=make_target(hv,4,norms=fold['norms'])
                nfit,nval=make_native(nr,4),make_native(nv,4);models={};entries={}
                for family in FAMILIES:
                    progress(dict(fold=inner,phase='confidence_TRAIN_fit',family=family))
                    if family in ('M0','M1'):
                        model=numeric.fit(hfit,nfit,family,attempt_seconds=120.,max_nfev=2000,m0=models.get('M0'),progress=lambda v:progress(dict(fold=inner,**v)))
                    elif family=='histogram':model=dict(fit_histogram(hfit,nfit),status='converged',family='histogram')
                    else:model=ordinal.fit(hfit,nfit,int(family[-1]),seconds=120.,max_nfev=2000)
                    models[family]=model;path=folder/(family+'.json');write_json(path,model)
                    entry=dict(status='invalid_no_valid_score',model=bind(path))
                    if model['status']=='converged':
                        pred=predict(nval,model,family)
                        if not np.isfinite(pred).all() or np.any(pred<0) or np.any(pred>100):raise ValueError('Invalid confidence prediction/no missing-group imputation')
                        entry.update(status='valid',C_mean_MAE=float(np.mean(abs(pred-hval.means['C']))),predicted_raw_means=pred.tolist())
                        if family.startswith('ordinal'):
                            levels=int(family[-1]);prob,_=ordinal.prediction(nval,model);h,_,_=ordinal.human_histogram(hval,levels)
                            entry.update(RPS=ordinal.ranked_score(h,prob),probabilities=prob.tolist())
                    entries[family]=entry
                noimage=learn_noimage(hf,4);p=np.array([noimage[str(g[0])]['C'] for g in hval.groups])
                record=dict(inner=inner,train_sources=sorted(sf),validation_sources=sorted(sv),TRAIN_signature=training_signature(hf),
                    validation_signature=training_signature(hv),validation_source_weight=len(sv)/len(split),
                    groups=[list(g) for g in hval.groups],observed_raw_means=hval.means['C'].tolist(),models=entries,
                    noimage=dict(C_mean_MAE=float(np.mean(abs(p-hval.means['C']))),predicted_raw_means=p.tolist()))
                write_json(folder/'result.json',record);records.append(record);progress(dict(phase='fold_terminal',fold=inner,completed_folds=len(records)))
            terminal='all_attempts_terminal'
    except Exception as exc:error=type(exc).__name__+': '+str(exc);raise
    finally:
        summaries={}
        for family in FAMILIES:
            valid=[r for r in records if r['models'][family]['status']=='valid']
            if len(valid)!=5:summaries[family]=dict(status='invalid_incomplete_CV',valid_folds=len(valid));continue
            score=sum(r['validation_source_weight']*r['models'][family]['C_mean_MAE'] for r in records)
            pred=sum(r['validation_source_weight']*np.array(r['models'][family]['predicted_raw_means']) for r in records)
            observed=sum(r['validation_source_weight']*np.array(r['observed_raw_means']) for r in records)
            summaries[family]=dict(status='complete_CV',weighted_fold_C_mean_MAE=score,OOF_C_mean_MAE=float(np.mean(abs(pred-observed))),OOF_raw_means=pred.tolist())
        valid=[n for n,s in summaries.items() if s['status']=='complete_CV'];rank=('M0','M1','ordinal3','ordinal5','histogram')
        if valid:
            minimum=min(summaries[n]['weighted_fold_C_mean_MAE'] for n in valid)
            selected=min((n for n in valid if summaries[n]['weighted_fold_C_mean_MAE']<=minimum+.001),key=lambda n:rank.index(n))
        else:selected=None
        ledger=dict(schema='protected_K4_R10_confidence_inner_source_CV_v30',status=terminal,error=error,registration=bind(REG),
            folds=records,summary=summaries,selected_by_ownTRAIN=selected,
            noimage_weighted_fold_C_mean_MAE=sum(r['validation_source_weight']*r['noimage']['C_mean_MAE'] for r in records) if len(records)==5 else None,
            prior_costs=reg['prior_costs'],all_attempts_preserved=True,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
            original_TRAIN_signature=training_signature(train),new_neural_paths=0,new_final_observer=0,original_held_outcomes_used=False,
            choices_DT_RT_unchanged=True,best_replaced=False,human_fit_accepted=False,goal_complete=False)
        write_json(output/'outer_ledger.json',ledger);progress(dict(status=terminal,phase='stage_terminal',error=error))
    return ledger


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    r=register() if a.register else run(a.output);print(json.dumps(dict(status=r['status'],selected=r.get('selected_by_ownTRAIN'),summary=r.get('summary'))))
