"""Replay registered TRAIN confidence fits, without optimizing or reading held people.

Predict individual native reports directly; do not reuse the producer's
compressed-support prediction, scale, objective or selection helpers.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
import argparse, json, sys, time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import expit
from behavioral.pilot.observation import quadrature
from behavioral.research.pooled_protocol import training_signature
from tools import fit_incumbent_strength_observer as producer
from tools.score_goal33_native_point import read,bind,bound
from tools.kaggle_parallel_vision import write_json


def predictions(native,features,model,theta=None):
    t=np.asarray(model['theta'] if theta is None else theta,float)
    x=np.column_stack((native.log_gap,native.log_latency))
    if model['family']=='M2_past_strength':
        x=np.column_stack((x,features.values[native.valid_indices]))
    x=(x-np.asarray(model['scales']['mean']))/np.asarray(model['scales']['rms'])
    # Retain individual paths and quadrature; no rounded/binned support.
    values=(100*expit((t[0]+x@t[1:-1])[:,None]+t[-1]*quadrature(0)[None,:,2])).mean(axis=1)
    result=[]
    for noise,label in native.groups:
        ii=np.array([j for j,i in enumerate(native.valid_indices)
                     if (native.rows[i]['noise_level'],native.rows[i]['label'])==(noise,label)])
        if not len(ii):raise ValueError('Missing unique-decision group has no confidence score')
        w=native.weights[native.valid_indices[ii]]
        result.append(float(np.average(values[ii],weights=w)))
    return np.asarray(result)


def verify_model(model,target,native,features,m1=None):
    family=model['family'];d=5 if family=='M2_past_strength' else 4
    limits=np.array([[-10,10],[0,5],[-5,0]]+([[0,5]] if d==5 else [])+[[0,3]])
    x=np.column_stack((native.log_gap,native.log_latency))
    if d==5:x=np.column_stack((x,features.values[native.valid_indices]))
    w=native.weights[native.valid_indices];mean=np.average(x,axis=0,weights=w)
    rms=np.maximum(np.sqrt(np.average((x-mean)**2,axis=0,weights=w)),1e-12)
    np.testing.assert_allclose(model['scales']['mean'],mean,atol=1e-12,rtol=0)
    np.testing.assert_allclose(model['scales']['rms'],rms,atol=1e-12,rtol=0)
    def objective(t):return float(np.mean(np.abs(target.means['C']-predictions(native,features,model,t)))/100.)
    valid=[];maximum=0.
    for a in model['attempts']:
        initial=objective(a['initial_theta'])
        np.testing.assert_allclose(initial,a['initial_objective'],atol=1e-12,rtol=0)
        if a['theta'] is None:
            if a['status']=='converged':raise ValueError('Failed attempt has no valid parameters')
            continue
        t=np.asarray(a['theta']);value=objective(t)
        maximum=max(maximum,abs(value-a['objective']))
        np.testing.assert_allclose(value,a['objective'],atol=1e-12,rtol=0)
        good=bool(a['solver_success'] and np.isfinite(t).all() and np.isfinite(value)
                  and np.all(t>=limits[:,0]-1e-12) and np.all(t<=limits[:,1]+1e-12)
                  and value<=initial+1e-8)
        if d==5:
            baseline=float(np.mean(np.abs(target.means['C']-predictions(native,features,m1)))/100.)
            good=good and value<=baseline+1e-8
            np.testing.assert_allclose(baseline,model['nested_M1_objective'],atol=1e-12,rtol=0)
        if good!=(a['status']=='converged'):raise ValueError('Attempt convergence/start guard differs')
        if good:valid.append(a)
    if valid:
        winner=min(valid,key=lambda a:(a['objective'],a['start']))
        if (model['status']!='converged' or model['selected_start']!=winner['start']
                or model['theta']!=winner['theta'] or model['objective']!=winner['objective']):
            raise ValueError('Invalid attempt promoted or valid minimum not retained')
    elif model['status']=='converged':raise ValueError('No converged attempt')
    return dict(attempts=len(model['attempts']),valid_attempts=len(valid),maximum_objective_difference=maximum)


def review(registration,fits,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve independent review')
    cpu,tick=time.process_time(),time.monotonic()
    reg=producer.policy(registration,producer.FIT_SCHEMA,fits)
    bound(reg['independent_input_review']);data,arms,splits=producer.load_cache(reg)
    summary=read(Path(fits)/'TRAIN_summary.json');out={}
    if summary['registration']!=bind(registration):raise ValueError('Registration differs')
    for arm,(rows,features) in arms.items():
        folder=Path(fits)/arm;ledger=read(folder/'TRAIN_ledger.json')
        if summary['arms'][arm]['ledger']!=bind(folder/'TRAIN_ledger.json') or ledger['error'] is not None:
            raise ValueError('Both arm workers must finish; failed scores remain invalid')
        cells=[];folds=[]
        for f in range(6):
            ids=set(splits) if f==5 else {s for s,v in splits.items() if v!=f}
            human=[r for r in data['train'] if r['source_id'] in ids]
            tr,tf=producer.subset(rows,features,ids)
            target,native,_=producer.observer.prepare(human,tr,tf,k=3,norms=dict(data['fold']['norms'],C=100.))
            dest=folder/('fullTRAIN' if f==5 else f'inner_{f}')
            models={n:read(dest/(n+'.json')) for n in ('M1','M2')}
            checks={n:verify_model(m,target,native,tf,models['M1']) for n,m in models.items()}
            cells.append(dict(cell=dest.name,checks=checks,human_TRAIN_signature=training_signature(human)))
            if f==5:continue
            held_ids=set(splits)-ids;vh=[r for r in data['train'] if r['source_id'] in held_ids]
            vr,vf=producer.subset(rows,features,held_ids)
            vt,vn,_=producer.observer.prepare(vh,vr,vf,k=3,norms=dict(data['fold']['norms'],C=100.))
            record=read(dest/'comparison.json');scores={}
            if record!=ledger['folds'][f] or record['human_TRAIN_signature']!=training_signature(human):
                raise ValueError('Inner TRAIN or locked validation record changed')
            for n,m in models.items():
                if m['status']!='converged':scores[n]=None;continue
                prediction=predictions(vn,vf,m);value=float(np.mean(np.abs(vt.means['C']-prediction)))
                np.testing.assert_allclose(record['validation'][n]['model'],prediction,atol=1e-10,rtol=0)
                np.testing.assert_allclose(record['validation'][n]['raw_C_MAE'],value,atol=1e-10,rtol=0)
                scores[n]=value
            folds.append(dict(fold=f,held_sources=len(held_ids),raw_C_MAE=scores))
        means={n:float(np.average([f['raw_C_MAE'][n] for f in folds],weights=[f['held_sources'] for f in folds]))
               if all(f['raw_C_MAE'][n] is not None for f in folds) else None for n in ('M1','M2')}
        winner=None if means['M1'] is None else 'M1'
        if all(v is not None for v in means.values()) and means['M2']<means['M1']-.1:winner='M2'
        if ledger['inner_selection']['winner']!=winner:raise ValueError('Prespecified .1point M2 selection changed')
        out[arm]=dict(cells=cells,folds=folds,inner_mean_C_MAE=means,selected=winner,
            raw_improvement=None if any(v is None for v in means.values()) else means['M1']-means['M2'],
            process_seconds=ledger['actual_process_seconds'],all_human_rows_preserved=True)
    result=dict(schema='independent_goal34_incumbent_confidence_TRAIN_fit_review',status='verified',
        registration=bind(registration),summary=bind(Path(fits)/'TRAIN_summary.json'),arms=out,
        source=bind(__file__),new_fits=0,original_outer_held_used=False,new_native_paths=0,
        conditional_on_frozen_TRAIN_head=True,whole_pipeline_CV=False,choices_DT_RT_unchanged=True,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        human_fit_accepted=False,best_replaced=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('registration','fits','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=review(a.registration,a.fits,a.output)
    print(json.dumps(dict(status=r['status'],arms={n:{k:v[k] for k in ('inner_mean_C_MAE','selected','raw_improvement')} for n,v in r['arms'].items()})))
