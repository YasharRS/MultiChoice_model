"""Reuse actual full-Wang traces; fit confidence while keeping old time fits.

This is a separate conditional readout study. It never changes a live joint
search objective, creates neural repetitions, or fabricates missing reports.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,copy,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.cohort import load_rows
from behavioral.pilot.fitting import read_endpoints
from behavioral.pilot.observation import make_target,make_native,BOUNDS
from behavioral.research.calibration import score,fit_histogram
from behavioral.research.confidence_dynamics import margins,DELAYS_MS
from behavioral.research.selected_report import descriptive
from behavioral.research.validation_relationships import aggregate_images,relationships
from decision.readout import causal_rates
from tools.collect_kaggle_wang_results import Inventory


def calibrate(target,native,baseline,kind,deadline):
    result=dict(theta=list(baseline['theta']),confidence=fit_histogram(target,native) if kind=='histogram' else dict(kind='parametric'))
    if kind=='histogram':return dict(result,status='converged',time_parameters_fixed=True)
    initial=np.asarray(result['theta'],dtype=float);bounds=BOUNDS[4:];jit=qmc.Sobol(3,scramble=True,seed=0).random_base2(1)-.5
    starts=[initial[4:],*[np.clip(initial[4:]+j*.2*(bounds[:,1]-bounds[:,0]),bounds[:,0],bounds[:,1]) for j in jit]];attempts=[]
    for start in starts:
        until=min(deadline,time.monotonic()+60)
        def objective(x):
            if time.monotonic()>=until:raise TimeoutError('Confidence calibration attempt deadline')
            theta=initial.copy();theta[4:]=x
            return score(target,native,dict(theta=theta.tolist(),confidence=result['confidence']))['confidence_quantile']
        try:
            first=objective(start);fit=minimize(objective,start,method='Powell',bounds=bounds,options=dict(maxfev=1000,xtol=1e-3,ftol=1e-4))
            ok=bool(fit.success and np.isfinite(fit.fun) and fit.fun<=first+1e-10)
            attempts.append(dict(accepted=ok,status='converged' if ok else 'not_accepted',objective=float(fit.fun),theta_C=fit.x.tolist() if ok else None))
        except TimeoutError:attempts.append(dict(accepted=False,status='timed_out'))
    accepted=[a for a in attempts if a['accepted']]
    if not accepted:return dict(status='no_converged_fit',attempts=attempts)
    result['theta'][4:]=min(accepted,key=lambda a:a['objective'])['theta_C']
    return dict(result,status='converged',attempts=attempts,time_parameters_fixed=True)


def run(jobs,state,gated_proof,fit_root,human_root,task,output,seconds=1200):
    jobs,state,gated_proof,fit_root,human_root,output=map(Path,(jobs,state,gated_proof,fit_root,human_root,output))
    if output.exists():raise FileExistsError('Confidence readout studies are immutable')
    source=read(fit_root/'result.json');selected=source['selected'];proof=read(gated_proof);manifest=read(jobs);deployment=read(state)
    if source['status']!='complete' or proof['status']!='verified' or source['bank_sha256']!=sha(gated_proof):raise ValueError('Complete source confidence calibration/native lineage required')
    job=next(j for j in manifest['jobs'] if j['tasks']==[task]);entry=next(j for j in proof['jobs'] if j['task']==task)
    if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Saved native endpoints changed')
    inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,deployment['jobs'][job['job']],state.parent)
    rows=[r for r in read_endpoints(entry['endpoint_path']) if r['candidate']==selected['setting']['id'] and r['threshold_hz']==selected['threshold_hz'] and r['noise_level']>0]
    variants={d:[] for d in DELAYS_MS};metadata={d:dict(truncated=0) for d in DELAYS_MS};started=time.monotonic();deadline=started+seconds
    output.mkdir(parents=True)
    def progress(phase,**detail):write(output/'progress.json',dict(status='running',phase=phase,task=task,remaining_seconds=max(0,deadline-time.monotonic()),**detail))
    for batch in sorted({r['batch'] for r in rows}):
        group=[r for r in rows if r['batch']==batch];prefix=f'human_outputs/batches/batch_{batch:04d}/';meta=inv.json(prefix+'batch.json')
        inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz'])
        with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as a:rates=causal_rates(a['pool_counts']);clock=a['time_ms']
        for delay in DELAYS_MS:
            for row,value in zip(group,margins(rates,clock,group,delay)):
                updated=dict(row,initial_gap_hz=row['gap_hz'],gap_hz=value['gap_hz'],confidence_delay_ms=delay,confidence_support=value)
                variants[delay].append(updated);metadata[delay]['truncated']+=value['truncated']
        progress('derive_measured_postdecision_support',batch=batch)
    source_ids={r['source_id'] for r in rows};humans=[r for r in load_rows(human_root,task) if r['source_id'] in source_ids];k=int(task[0])
    refined=read(fit_root/'refined/comparison.json');case=next(c for c in refined['cases'] if c['setting']==selected['setting'] and c['threshold_hz']==selected['threshold_hz'] and c['confidence']==selected['confidence'])
    if case['status']!='converged' or len(case['folds'])!=10:raise ValueError('Ten original held-out calibrations required')
    protocol=source['coverage']['binding']['folds'];binding=dict(source_fit_sha256=sha(fit_root/'result.json'),native_bank_sha256=sha(gated_proof),native_endpoints_sha256=sha(entry['endpoint_path']),cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),code_sha256=sha(__file__))
    results=[]
    for delay in DELAYS_MS:
        for kind in ('parametric','histogram'):
            records=[];images={'source':[],'subject':[]}
            for old in case['folds']:
                if time.monotonic()>=deadline:raise TimeoutError('Confidence readout stage deadline; completed folds retained')
                grouping=old['grouping'];fold=old['fold'];mapping=protocol[grouping];field='source_id' if grouping=='source' else 'subject_id'
                train=[r for r in humans if mapping[r[field]]!=fold];held=[r for r in humans if mapping[r[field]]==fold]
                native=variants[delay];nf=[r for r in native if mapping[r['source_id']]!=fold] if grouping=='source' else native
                nv=[r for r in native if mapping[r['source_id']]==fold] if grouping=='source' else native
                target=make_target(train,k);validation=make_target(held,k,target.norms);nt=make_native(nf,k);nh=make_native(nv,k)
                baseline=old['calibration'];initial=score(validation,nh,baseline)
                if delay==0:
                    for metric in ('choice_jsd','DT_quantile','RT_quantile','confidence_quantile'):
                        if not np.isclose(initial[metric],old['validation'][metric],atol=1e-9,rtol=1e-9):raise ValueError('Zero delay does not reproduce original held-out predictions')
                progress('confidence_only_internal_cv',delay_ms=delay,kind=kind,grouping=grouping,fold=fold)
                fit=copy.deepcopy(baseline) if delay==0 and kind==selected['confidence'] else calibrate(target,nt,baseline,kind,deadline)
                record=dict(grouping=grouping,fold=fold,delay_ms=delay,kind=kind,calibration=fit,status=fit['status'])
                if fit['status']=='converged':
                    value=score(validation,nh,fit)
                    if any(not np.isclose(value[m],old['validation'][m],atol=1e-9,rtol=1e-9) for m in ('choice_jsd','DT_quantile','RT_quantile')):raise ValueError('Confidence-only study changed choices or time predictions')
                    record['validation']=value;description,_=descriptive(held,nh,fit);images[grouping].extend(description['images'])
                write(output/'folds'/f'd{delay:g}-{kind}-{grouping}-{fold}.json',record);records.append(record)
            valid=[r for r in records if 'validation' in r]
            result=dict(delay_ms=delay,kind=kind,converged_folds=len(valid),readout_metadata=metadata[delay])
            if len(valid)==10:
                result.update(confidence_error=float(np.mean([r['validation']['confidence_quantile'] for r in valid])),
                    choice_error=float(np.mean([r['validation']['choice_jsd'] for r in valid])),time_error=float(np.mean([r['validation']['time_quantile'] for r in valid])),
                    relationships={g:relationships(aggregate_images(v)) for g,v in images.items()})
            results.append(result);write(output/'results_partial.json',dict(binding=binding,results=results))
    eligible=[r for r in results if r.get('converged_folds')==10]
    report=dict(schema='fixed_decisions_confidence_dynamics_study_v1',status='complete',task=task,binding=binding,results=results,
        selected=min(eligible,key=lambda r:(r['confidence_error'],r['delay_ms'])) if eligible else None,
        new_neural_simulations=0,native_paths=len(rows),human_subjects=20,human_rows=len(humans),decisions_and_neural_latencies_unchanged=True,time_predictions_fixed_per_fold=True,
        delays_are_not_independent_neural_repetitions=True,independent_final_test=False,nested_readout_selection=False,
        scope='Conditional confidence-signal study on a previously selected original Wang circuit. Postdecision support is the measured positive margin of the chosen pool; bounded simulation-end reads are flagged. Compatibility of this delay with the calibrated human click event is not established. Not a new input/circuit search result or evidence of a complete human fit.',goal_complete=False)
    write(output/'comparison.json',report);write(output/'progress.json',dict(status='complete',task=task,selected=report['selected']));return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','gated-proof','fit-root','human-root','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',choices=('3class','4class'),required=True);p.add_argument('--seconds',type=int,default=1200);a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=2700):r=run(a.jobs,a.state,a.gated_proof,a.fit_root,a.human_root,a.task,a.output,a.seconds)
    print(json.dumps(dict(status=r['status'],task=a.task,selected=r['selected'])))
