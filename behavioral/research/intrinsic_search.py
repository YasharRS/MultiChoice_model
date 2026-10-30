"""Bayesian proposals use human CV losses; only full spiking runs are evidence."""
from __future__ import annotations
import json,warnings
from pathlib import Path
import numpy as np
from .intrinsic_plan import PARAMETER_ORDER,BOUNDS
from behavioral.pilot.common import sha
from decision.tunable import CircuitParameters


def search_domain(variant):
    if variant=='extended_runtime_v2':
        from .extended_plan import PARAMETER_ORDER as extended_order,BOUNDS as extended_bounds
        from decision.extended import ExtendedCircuit
        return extended_order,extended_bounds,ExtendedCircuit
    if variant!='core_runtime_v1':raise ValueError('Unknown intrinsic search variant')
    return PARAMETER_ORDER,BOUNDS,CircuitParameters


def observations(paths,variant='core_runtime_v1'):
    order,bounds,factory=search_domain(variant)
    records={};binding=None;sensory=None
    for path in map(Path,paths):
        report=json.loads(path.read_text());current={key:report['binding'][key] for key in ('cohort_sha256','trials_sha256','folds','observation_sha256','calibration_sha256')}
        if binding is None:binding=current
        elif current!=binding:raise ValueError('Search losses have different human folds or calibration objectives')
        settings={case['setting']['id']:case['setting'] for case in report['cases']}
        for candidate,setting in settings.items():
            if candidate in records:raise ValueError('Duplicate circuit proposal in search history')
            current_sensory={key:setting.get(key) for key in ('gain','contrast','window_ms','evidence_case','mapping_sha256')}
            if sensory is None:sensory=current_sensory
            elif current_sensory!=sensory:raise ValueError('Circuit search mixes different sensory input settings')
            if variant=='core_runtime_v1' and (setting['circuit'].get('selective_recurrence_scale',1.)!=1. or setting['circuit'].get('excitatory_tau_ms',20.)!=20.):
                raise ValueError('Extended circuit cannot be projected into four search dimensions')
            parameters=factory.from_dict(setting['circuit']);values=np.array([getattr(parameters,key) for key in order]);unit=(values-bounds[:,0])/(bounds[:,1]-bounds[:,0])
            if np.any((unit<0)|(unit>1)):raise ValueError('Circuit outside registered Bayesian domain')
            valid=[c for c in report['cases'] if c['setting']['id']==candidate and 'aggregate' in c]
            best=min(valid,key=lambda c:c['aggregate']['total']) if valid else None
            records[candidate]=dict(id=candidate,circuit=parameters.to_dict(),unit_point=unit.tolist(),
                measured_cv_loss=None if best is None else best['aggregate']['total'],
                surrogate_target=2. if best is None else best['aggregate']['total'],
                invalid_fit_constraint_penalty=best is None,source_cv_report_sha256=sha(path))
    return list(records.values()),binding


def propose(paths,count=4,start_index=0,variant='core_runtime_v1'):
    from scipy.stats import norm,qmc
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel,Matern,WhiteKernel
    order,bounds,factory=search_domain(variant);dimensions=len(order)
    history,binding=observations(paths,variant)
    if not {f'sobol-{i:02d}' for i in range(8)}<={r['id'] for r in history}:
        raise ValueError('Complete all eight registered Sobol candidates before Bayesian proposals')
    x=np.array([r['unit_point'] for r in history]);y=np.array([r['surrogate_target'] for r in history])
    pool=qmc.Sobol(dimensions,scramble=True,seed=100+start_index).random_base2(12);chosen=[]
    for offset in range(count):
        with warnings.catch_warnings(record=True) as captured:
            gp=GaussianProcessRegressor(kernel=ConstantKernel(1.,(.01,100))*Matern(np.ones(dimensions),(.05,5),nu=2.5)+WhiteKernel(.001,(1e-6,.25)),
                alpha=1e-8,normalize_y=True,n_restarts_optimizer=2,random_state=0).fit(x,y)
        mean,sd=gp.predict(pool,return_std=True);sd=np.maximum(sd,1e-12);delta=y.min()-mean-.005;z=delta/sd
        improvement=delta*norm.cdf(z)+sd*norm.pdf(z)
        distance=np.min(np.linalg.norm(pool[:,None]-x[None],axis=2),axis=1);improvement[distance<1e-3]=-np.inf
        index=int(np.argmax(improvement));unit=pool[index];values=bounds[:,0]+unit*(bounds[:,1]-bounds[:,0]);parameters=factory(**dict(zip(order,values)))
        chosen.append(dict(id=f'bayes-{start_index+offset:02d}',circuit=parameters.to_dict(),unit_point=unit.tolist(),proposal='batch_expected_improvement_mean_fantasy',
            surrogate_mean=float(mean[index]),surrogate_sd=float(sd[index]),expected_improvement=float(improvement[index]),kernel=str(gp.kernel_),
            surrogate_fit_warnings=[str(w.message) for w in captured]))
        # Batch fantasies only diversify proposals; these values are never
        # reported as measured fit quality or independent neural replications.
        x=np.vstack((x,unit));y=np.append(y,mean[index])
    return dict(schema='intrinsic_candidates_v1',candidates=chosen,history=history,binding=binding,circuit_variant=variant,
        parameter_order=order,search_bounds=bounds.tolist(),
        surrogate_only_for_proposals=True,full_native_validation_required=True,
        penalty_note='2 is an acquisition constraint penalty for nonfittable circuits, not a measured model discrepancy.')


if __name__=='__main__':
    import argparse
    from behavioral.pilot.common import write
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reports',nargs='+',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--count',type=int,default=4);p.add_argument('--start-index',type=int,default=0)
    p.add_argument('--variant',choices=('core_runtime_v1','extended_runtime_v2'),default='core_runtime_v1');a=p.parse_args()
    if a.output.exists():raise FileExistsError('Never overwrite a submitted or proposed candidate batch')
    result=propose(a.reports,a.count,a.start_index,a.variant);write(a.output,result)
    print(json.dumps(dict(candidates=[c['id'] for c in result['candidates']],full_native_validation_required=True)))
