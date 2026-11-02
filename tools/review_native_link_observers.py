"""Seal ownTRAIN observer calculations before reading held outcomes.

No optimization: time LP optimality is checked by enumerating the vertices of
its bounded two-parameter piecewise-linear objective. Histogram CDF and native
mean predictions are separately reconstructed from original TRAIN rows.
"""
from __future__ import annotations
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from itertools import combinations
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.stats import qmc
from scipy.special import ndtri
from behavioral.pilot.common import read,sha
from behavioral.pilot.observation import BOUNDS,make_native
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.pooled_observation import make_target,initial_theta,score
from behavioral.research.native_link_human_comparison import training_rows,native_rows,context_native,CONTEXTS
from tools.fit_native_link_observers import binding,check_native
from tools.fit_pooled_observation import checked_protocol
from tools.review_locked_pooled_means import path_means,train_histogram,weights
from tools.kaggle_parallel_vision import write_json


def time_vertex_check(target,rows,calibration):
    theta=np.array(calibration['theta']);z=ndtri(qmc.Sobol(d=3,scramble=True,seed=0).random_base2(6))
    fd=np.exp(theta[1]*z[:,0]).mean();fm=np.exp(theta[3]*z[:,1]).mean()
    bounds=np.exp(BOUNDS[[0,2]])*np.array([fd,fm])[:,None]
    valid=[i for i,r in enumerate(rows) if r['choice']>=0];w=weights(rows,False)
    average=[]
    for noise,label in target.groups:
        ids=[i for i in valid if rows[i]['noise_level']==noise and rows[i]['label']==label]
        average.append(np.average([max(rows[i]['L_s'],.0001) for i in ids],weights=w[ids]) if ids else np.nan)
    design=[];truth=[];penalties=[]
    for name in ('DT','RT'):
        for i,latency in enumerate(average):
            if np.isfinite(latency) and np.isfinite(target.means[name][i]):
                design.append([latency,float(name=='RT')]);truth.append(target.means[name][i])
                penalties.append(1./(2*np.isfinite(target.means[name]).sum()*target.norms[name]))
    a=np.array(design);b=np.array(truth);p=np.array(penalties)
    if not len(a):raise ValueError('No observed native time groups')
    equations=list(zip(a,b))
    for j in (0,1):
        for value in bounds[j]:
            normal=np.eye(2)[j];equations.append((normal,value))
    vertices=[]
    for (v1,t1),(v2,t2) in combinations(equations,2):
        matrix=np.stack([v1,v2])
        if abs(np.linalg.det(matrix))<1e-14:continue
        point=np.linalg.solve(matrix,[t1,t2])
        if np.all(point>=bounds[:,0]-1e-9) and np.all(point<=bounds[:,1]+1e-9):vertices.append(point)
    if not vertices:raise ValueError('No finite bounded time vertices')
    objective=lambda point:float(np.sum(np.abs(a@point-b)*p))
    optimum=min(map(objective,vertices));actual=np.array([np.exp(theta[0])*fd,np.exp(theta[2])*fm])
    gap=objective(actual)-optimum
    if gap>1e-8 or gap< -1e-8:raise ValueError('Stored mean-time coefficients are not the bounded L1 optimum')
    return dict(optimality_gap=gap,enumerated_vertices=len(vertices),new_optimization_performed=False)


def check_calibration(train,native,fold,calibration):
    target=make_target(train,4,norms=fold['norms']);neural=make_native(native,4)
    if calibration['status']!='converged':raise ValueError('Invalid observation fit cannot be scored')
    initial=initial_theta(target,neural);theta=np.array(calibration['theta']);kind=calibration['confidence']['kind']
    if not np.isfinite(theta).all() or np.any(theta<BOUNDS[:,0]-1e-12) or np.any(theta>BOUNDS[:,1]+1e-12):raise ValueError('Observer parameters out of domain')
    np.testing.assert_array_equal(theta[[1,3]],initial[[1,3]])
    if calibration['time_solver']['status']!=0:raise ValueError('Nonconverged time solver')
    if kind=='histogram':
        x,y=train_histogram(train,native)
        np.testing.assert_allclose(calibration['confidence']['x'],x,atol=1e-12,rtol=0)
        np.testing.assert_allclose(calibration['confidence']['y'],y,atol=1e-9,rtol=0)
    elif kind=='parametric':
        a=calibration['confidence_attempt']
        if a['status']!='converged' or a['objective']>a['start_objective']+1e-8:
            raise ValueError('Invalid parametric confidence attempt')
    else:raise ValueError('Unregistered confidence family')
    actual=score(target,neural,calibration)
    if actual!=calibration['training']:raise ValueError('TRAIN score differs')
    first=score(target,neural,dict(theta=initial.tolist(),confidence=calibration['confidence'] if kind=='histogram' else dict(kind='parametric')))
    if actual['total']>first['total']+1e-8:raise ValueError('Stored observer is worse than its starting point')
    valid,predicted=path_means(native,calibration);w=weights(native,False)[valid];errors=[]
    for i,(noise,label) in enumerate(target.groups):
        ids=[j for j,s in enumerate(valid) if native[s]['noise_level']==noise and native[s]['label']==label]
        for name in ('DT','RT','C'):
            saved=actual['curves'][i]['model'][name]
            if ids:
                value=float(np.average(predicted[name][ids],weights=w[ids]));errors.append(abs(value-saved))
                if abs(value-saved)>1e-9:raise ValueError('Independent native mean replay differs')
            elif saved is not None:raise ValueError('A missing decision received an invented report')
    return dict(status='verified',confidence=kind,max_mean_replay_error=max(errors or [0]),
        time_optimality=time_vertex_check(target,native,calibration),no_held_outcomes_used=True)


def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve independent TRAIN reviews')
    ledger=read(fits/'outer_ledger.json');plan=read(fits/'plan.json');reg=read(plan['registration']['path'])
    if ledger['plan']!=binding(fits/'plan.json'):raise ValueError('Observer plan changed')
    for name,digest in plan['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Bound observation source changed')
    if binding(plan['registration']['path'])!=plan['registration'] or binding(plan['native_bank']['path'])!=plan['native_bank']:
        raise ValueError('Registered input changed')
    for name,digest in reg['review_source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered observer review source changed')
    protocol=checked_protocol(reg['protocol']['path']);reference,heads=check_native(plan['native_bank']['path'],reg)
    human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']=='4class'];checked=[];invalid=[];reuses=[]
    output.mkdir(parents=True)
    for attempt in ledger['attempts']:
        grouping=attempt['grouping'];task=read(attempt['result']['path'])
        if binding(attempt['result']['path'])!=attempt['result'] or len(task['contexts'])!=5:raise ValueError('Actual observer coverage incomplete')
        for entry in task['contexts']:
            fold=next(f for f in protocol['tasks']['4class']['folds'][grouping] if int(f['fold'])==entry['fold'])
            name=grouping+'_'+str(entry['fold']);train=training_rows(human,fold,grouping)
            if entry['name']!=name or entry['pipeline_uses_new_head']!=(name in CONTEXTS):raise ValueError('Prospective pipeline changed')
            chosen=context_native(reference,heads,name)
            for arm,values in [('reference',reference),('pipeline',chosen)]:
                model=entry['models'][arm]
                if arm=='pipeline' and name not in CONTEXTS:
                    if model['reused_exactly_from']!='reference' or model['TRAIN_result']!=entry['models']['reference']['TRAIN_result']:
                        raise ValueError('Fallback calibration is not byte-exact reference')
                    reuses.append(name);continue
                spec=model['TRAIN_result']
                if binding(spec['path'])!=spec:raise ValueError('Observer artifact changed')
                fitted=read(spec['path']);nf=native_rows(values,fold,grouping)
                if fitted['training_signature']!=fold['train_signature'] or fitted['held_evaluation_performed']:
                    raise ValueError('Observer used a different TRAIN or held scoring')
                target=make_target(train,4,norms=fold['norms'])
                for noise in {g[0] for g in target.groups}:
                    ids=[i for i,g in enumerate(target.groups) if g[0]==noise];m=fitted['noimage_TRAIN_mapping'][str(float(noise))]
                    np.testing.assert_allclose(m['choice'],target.matrix[ids].mean(0),atol=1e-12)
                    for key in ('DT','RT','C'):np.testing.assert_allclose(m[key],np.nanmean(target.means[key][ids]),atol=1e-9)
                for c in fitted['calibrations']:
                    meta=dict(context=name,arm=arm,kind=c['kind'],TRAIN_result=spec)
                    if c['status']!='converged':invalid.append(dict(meta,status=c['status']));continue
                    checked.append(dict(meta,**check_calibration(train,nf,fold,c['calibration'])))
    if len(reuses)!=0 or len(checked)+len(invalid)!=40:raise ValueError('Missing/duplicate observer contexts')
    result=dict(schema='native_link_K4_observer_TRAIN_verification_v1',status='verified' if not invalid else 'verified_available_invalid_preserved',
        observer_ledger=binding(fits/'outer_ledger.json'),plan=binding(fits/'plan.json'),checked=checked,invalid=invalid,
        exact_reference_fallbacks=reuses,held_evaluation_performed=False,new_fits=False,human_fit_accepted=False,goal_complete=False,
        source_sha256=sha(__file__))
    write_json(output/'TRAIN_verification.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fits',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.fits,a.output);print(json.dumps(dict(status=r['status'],valid=len(r['checked']),invalid=len(r['invalid']))))
