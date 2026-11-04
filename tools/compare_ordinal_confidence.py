"""Matched numeric/3-level/5-level TRAIN-only confidence pilot, no GPU run."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_key]='1'
from pathlib import Path
import argparse,json,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.synaptic_fulltrain_api import read,bind,sha
from tools.v30_native_behavior_inputs import inputs
from tools.audit_causal_input_confidence import source_folds
from tools.kaggle_parallel_vision import write_json
from tools.cpu_fit_slots import reserve
from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import make_target
from behavioral.research import mean_confidence_transfer as numeric
from behavioral.research import ordinal_confidence as ordinal
from tools.summarize_pooled_human_fit import learn_noimage


def compare(registration,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Inspect prior active/terminal fitter; never duplicate')
    cpu,tick=time.process_time(),time.monotonic();reg=read(registration)
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered confidence source changed')
    old=reg['original_policy']
    if bind(old['path'])!=old:raise ValueError('Original task/context policy changed')
    _,banks,cells,native_rows,contexts=inputs(old['path'],reg['closed_bank_root']);output.mkdir(parents=True)
    status=dict(schema='finite_ordinal_confidence_CPU_controller_v30',status='running',pid=os.getpid(),command=sys.argv,
        registration=bind(registration),native_banks=banks,no_GPU_jobs=True,no_original_held_outcomes=True,goal_complete=False)
    def progress(value):
        status.update(value,wall_seconds=time.monotonic()-tick);write_json(output/'progress.json',status)
        print('ORDINAL_CONFIDENCE '+json.dumps(value),flush=True)
    results={};terminal='incomplete';error=None
    try:
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
            for task in ('3class','4class'):
                cell='K'+task[0]+'_ON20';context=contexts[task];rows=context['train'];paths=native_rows[cell];k=int(task[0])
                partition=source_folds(paths);folds=[]
                for f in range(5):
                    if time.monotonic()-tick>reg['operational_watchdog_seconds']:raise TimeoutError('Ordinal CPU-stage watchdog')
                    folder=output/task/f'fold{f}';folder.mkdir(parents=True)
                    train=[r for r in rows if partition[r['source_id']]!=f];test=[r for r in rows if partition[r['source_id']]==f]
                    ntrain=make_native([r for r in paths if partition[r['source_id']]!=f],k)
                    ntest=make_native([r for r in paths if partition[r['source_id']]==f],k)
                    htrain=make_target(train,k,norms=context['fold']['norms']);htest=make_target(test,k,norms=context['fold']['norms'])
                    progress(dict(task=task,fold=f,phase='matched_numeric_M0_M1_TRAIN_fit'))
                    warm=numeric.fit(htrain,ntrain,'M0',attempt_seconds=120.,max_nfev=2000)
                    numeric_model=numeric.fit(htrain,ntrain,'M1',attempt_seconds=120.,max_nfev=2000,m0=warm)
                    write_json(folder/'numeric_M0.json',warm);write_json(folder/'numeric_M1.json',numeric_model)
                    entries={};noimage=learn_noimage(train,k);noimage_mean=np.array([noimage[str(g[0])]['C'] for g in htest.groups])
                    if numeric_model['status']=='converged':
                        pred=numeric.means(ntest,numeric_model)
                        entries['numeric']=dict(status='valid',C_mean_MAE=float(np.mean(abs(pred-htest.means['C']))),
                            predicted_raw_means=pred.tolist(),model=bind(folder/'numeric_M1.json'))
                    else:entries['numeric']=dict(status='invalid_no_valid_score',model=bind(folder/'numeric_M1.json'))
                    for levels in (3,5):
                        progress(dict(task=task,fold=f,phase=f'ordinal{levels}_TRAIN_fit'))
                        model=ordinal.fit(htrain,ntrain,levels,seconds=120.,max_nfev=2000)
                        path=folder/f'ordinal{levels}.json';write_json(path,model)
                        target,_,_=ordinal.human_histogram(htest,levels)
                        if model['status']!='converged':entries[str(levels)]=dict(status='invalid_no_valid_score',model=bind(path));continue
                        prob,mean=ordinal.prediction(ntest,model)
                        noise_prob=np.array([np.mean([ordinal.human_histogram(htrain,levels)[0][j] for j,gg in enumerate(htrain.groups) if gg[0]==g[0]],axis=0) for g in htest.groups])
                        entry=dict(status='valid',C_mean_MAE=float(np.mean(abs(mean-htest.means['C']))),RPS=ordinal.ranked_score(target,prob),
                            predicted_probabilities=prob.tolist(),human_bin_frequencies=target.tolist(),predicted_raw_means=mean.tolist(),model=bind(path),
                            noimage_RPS=ordinal.ranked_score(target,noise_prob),noimage_numeric_C_mean_MAE=float(np.mean(abs(noimage_mean-htest.means['C']))))
                        if numeric_model['status']=='converged':entry['numeric_RPS_same_bins']=ordinal.ranked_score(target,ordinal.numeric_bin_probabilities(ntest,numeric_model,levels))
                        entries[str(levels)]=entry
                    result=dict(fold=f,train_sources=sorted({r['source_id'] for r in train}),test_sources=sorted({r['source_id'] for r in test}),
                        human_train_rows=len(train),human_test_rows=len(test),group_order=[list(g) for g in htest.groups],
                        observed_raw_means=htest.means['C'].tolist(),models=entries)
                    write_json(folder/'result.json',result);folds.append(dict(result=bind(folder/'result.json'),**result))
                    progress(dict(task=task,fold=f,phase='fold_terminal_all_attempts_preserved',completed_folds=len(folds)))
                summary={}
                for name in ('numeric','3','5'):
                    values=[f['models'][name] for f in folds]
                    if any(v['status']!='valid' for v in values):summary[name]=dict(status='invalid_incomplete_CV',valid_folds=sum(v['status']=='valid' for v in values));continue
                    summary[name]=dict(status='complete_CV',C_mean_MAE=float(np.mean([v['C_mean_MAE'] for v in values])))
                    if name!='numeric':
                        score=summary[name];score.update(RPS=float(np.mean([v['RPS'] for v in values])),numeric_RPS_same_bins=float(np.mean([v.get('numeric_RPS_same_bins',float('nan')) for v in values])),noimage_RPS=float(np.mean([v['noimage_RPS'] for v in values])),noimage_numeric_C_mean_MAE=float(np.mean([v['noimage_numeric_C_mean_MAE'] for v in values])))
                        if summary['numeric']['status']=='complete_CV':
                            gain=1-score['C_mean_MAE']/summary['numeric']['C_mean_MAE']
                            score.update(raw_scale_error_gain=gain,eligible_for_future_outer_context_test=bool(gain>=.05 and score['RPS']<=score['numeric_RPS_same_bins']+1e-12 and sum(v['C_mean_MAE']<f['models']['numeric']['C_mean_MAE'] for f,v in zip(folds,values))>=3))
                results[task]=dict(cell=cell,folds=folds,summary=summary,human_rows=len(rows),native_paths=len(paths),
                    original_source0_TRAIN_only=True,no_current_reference_or_choice_changed=True)
            terminal='all_attempts_terminal'
    except Exception as exc:error=type(exc).__name__+': '+str(exc);raise
    finally:
        ledger=dict(schema='ordinal_confidence_fixed_scale_source_CV_ledger_v30',status=terminal,error=error,registration=bind(registration),
            tasks=results,prior_costs=reg['prior_costs'],actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
            raw_observations_unchanged=True,original_human_human_margins_unchanged=True,original_held_outcomes_used=False,
            new_neural_paths=0,new_final_observers=0,all_failed_attempts_preserved=True,human_fit_accepted=False,goal_complete=False)
        write_json(output/'outer_ledger.json',ledger);progress(dict(status=terminal,phase='stage_terminal',error=error))
    return ledger


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('registration','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=compare(a.registration,a.output);print(json.dumps(dict(status=r['status'],summary={k:v['summary'] for k,v in r['tasks'].items()})))
