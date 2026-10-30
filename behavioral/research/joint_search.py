"""Joint sensory/intrinsic candidates; every outcome needs full spiking truth.

Six genuine Wang parameters vary within a predeclared local physiological trust
region. Gain is log-scaled; contrast/window are registered discrete choices.
Connector weights/scales never change during this search. The case category is
a TRAIN-qualified hypothesis, not an image-specific or noise-specific setting.
"""
from __future__ import annotations
import numpy as np
from behavioral.pilot.protocol import contrast
from .extended_plan import PARAMETER_ORDER
from decision.extended import ExtendedCircuit

BOUNDS=np.array([[1.50,1.75],[.90,1.15],[85.,125.],[.98,1.08],[.85,1.10],[15.,25.]])
GAINS=(4.,24.)
CONTRASTS=(1.,1.5,2.,3.)
WINDOWS=(250,500,1000,1500)


def decode(unit,cases,index):
    unit=np.asarray(unit,dtype=float)
    if unit.shape!=(10,) or not np.isfinite(unit).all() or np.any((unit<0)|(unit>=1)) or not cases:raise ValueError('Finite ten-dimensional Sobol point and registered connector cases required')
    circuit=ExtendedCircuit(**dict(zip(PARAMETER_ORDER,BOUNDS[:,0]+unit[:6]*(BOUNDS[:,1]-BOUNDS[:,0]))))
    return dict(id=f'joint-{index:02d}',circuit=circuit.to_dict(),gain=float(np.exp(np.log(GAINS[0])+unit[6]*np.log(GAINS[1]/GAINS[0]))),
        contrast=CONTRASTS[min(3,int(unit[7]*4))],window_ms=WINDOWS[min(3,int(unit[8]*4))],
        evidence_case=cases[min(len(cases)-1,int(unit[9]*len(cases)))],proposal='joint_local_trust_region_Sobol',sobol_unit=unit.tolist())


def features(candidate,cases):
    p=ExtendedCircuit.from_dict(candidate['circuit']);v=np.array([getattr(p,k) for k in PARAMETER_ORDER])
    if np.any(v<BOUNDS[:,0]) or np.any(v>BOUNDS[:,1]):raise ValueError('Circuit outside the registered joint trust region')
    if candidate['contrast'] not in CONTRASTS or candidate['window_ms'] not in WINDOWS or candidate['evidence_case'] not in cases:raise ValueError('Unknown joint categorical setting')
    if not GAINS[0]<=candidate['gain']<=GAINS[1]:raise ValueError('Gain outside the registered search range')
    return np.r_[(v-BOUNDS[:,0])/(BOUNDS[:,1]-BOUNDS[:,0]),
        np.log(candidate['gain']/GAINS[0])/np.log(GAINS[1]/GAINS[0]),
        (candidate['contrast']-1)/2,np.log(candidate['window_ms']/250)/np.log(6),
        [float(name==candidate['evidence_case']) for name in cases]]


def rate_constraint(capsule,candidate):
    name=candidate['evidence_case'];gain=capsule.gain_hz(name,candidate['gain']);maximum=0.
    # Labels and choices do not enter this technical domain check. It neither
    # clips a schedule nor changes the global clean-TRAIN normalization.
    for array in capsule.arrays[name].values():
        maximum=max(maximum,float(contrast(array,candidate['contrast']).max())*gain)
    return dict(valid=maximum*.0001<=1,maximum_rate_hz=maximum,maximum_step_probability=maximum*.0001,
        all_clean_noisy_rows_checked=True,labels_used=False,clipping=False)


def initial(capsule,count=8):
    from scipy.stats import qmc
    if not 1<=count<=8:raise ValueError('At most eight initial Sobol candidates')
    cases=sorted(capsule.cases);pool=qmc.Sobol(10,scramble=True,seed=0).random_base2(12);result=[];rejected=[]
    for i,point in enumerate(pool):
        # Stratify only the connector category; numeric dimensions remain the
        # fixed Sobol stream. Invalid rates are explicit rejections, not clips.
        point=point.copy();point[9]=(len(result)%len(cases)+.5)/len(cases)
        candidate=decode(point,cases,len(result));domain=rate_constraint(capsule,candidate)
        if not domain['valid']:
            rejected.append(dict(sobol_index=i,case=candidate['evidence_case'],constraint=domain));continue
        candidate.update(sobol_index=i,rate_constraint=domain);result.append(candidate)
        if len(result)==count:return result,rejected
    raise ValueError('Unable to find registered valid initial rates; no GPU submission')


def observations(reports,cases):
    """Profile readout nuisance choices once per actual joint configuration."""
    from behavioral.pilot.common import read,sha
    records={};binding=None;mapping={}
    for path in reports:
        report=read(path)
        current={key:report['binding'][key] for key in ('cohort_sha256','trials_sha256','folds','observation_sha256','calibration_sha256')}
        if binding is None:binding=current
        elif binding!=current:raise ValueError('Joint search mixes human folds or calibration objectives')
        grouped={}
        for row in report['cases']:
            setting=row['setting'];physical=setting.get('physical_candidate_id')
            if physical is None:raise ValueError('Joint acquisition requires registered causal readout views')
            grouped.setdefault(physical,[]).append(row)
        for physical,rows in grouped.items():
            if physical in records:raise ValueError('Duplicate native joint configuration')
            setting=rows[0]['setting'];name=setting['evidence_case'];digest=setting['mapping_sha256']
            if name not in cases or name in mapping and mapping[name]!=digest:raise ValueError('A TRAIN connector changed within the joint search')
            mapping[name]=digest
            identity={key:setting[key] for key in ('circuit','gain','contrast','window_ms','evidence_case','mapping_sha256')}
            if any(any(row['setting'][key]!=v for key,v in identity.items()) for row in rows):raise ValueError('Readout views do not share one physical configuration')
            valid=[]
            for row in rows:
                if 'aggregate' not in row:continue
                folds=row.get('folds',[])
                if row.get('status')!='coarse_only' or len(folds)!=10 or any('validation' not in f for f in folds):raise ValueError('A joint acquisition score lacks ten valid internal folds')
                if not np.isfinite(row['aggregate']['total']):raise ValueError('Nonfinite joint acquisition score')
                if not np.isclose(row['aggregate']['total'],np.mean([f['validation']['total'] for f in folds]),atol=1e-12,rtol=1e-12):raise ValueError('Joint CV aggregate differs from its measured fold scores')
                valid.append(row)
            best=min(valid,key=lambda r:r['aggregate']['total']) if valid else None
            records[physical]=dict(id=physical,setting=identity,features=features(setting,cases).tolist(),feasible=best is not None,
                measured_coarse_cv_loss=None if best is None else best['aggregate']['total'],
                profiled_readout=None if best is None else dict(gate=best['setting']['readout_gate_fraction'],threshold_hz=best['threshold_hz'],confidence=best['confidence']),
                cv_report_sha256=sha(path),new_native_repetitions=0)
    return list(records.values()),binding


def propose(reports,capsule,count=4,start=8):
    """Constrained EI proposes points; predictions are never neural evidence."""
    import warnings
    from scipy.stats import norm,qmc
    from sklearn.gaussian_process import GaussianProcessRegressor,GaussianProcessClassifier
    from sklearn.gaussian_process.kernels import ConstantKernel,Matern,WhiteKernel
    if not 1<=count<=4 or not 8<=start<=24-count:raise ValueError('Sixteen Bayesian configurations follow the eight Sobol points')
    cases=sorted(capsule.cases);history,binding=observations(reports,cases)
    if not {f'joint-{i:02d}' for i in range(start)}<={r['id'] for r in history}:raise ValueError('Complete the registered joint native history before proposing more points')
    if sum(r['id']!='original-circuit' for r in history)+count>24:raise ValueError('Joint round exceeds its twenty-four nonreference settings')
    x=np.array([r['features'] for r in history]);feasible=np.array([r['feasible'] for r in history]);valid=[r for r in history if r['feasible']]
    if not valid:raise ValueError('No responsive/calibratable native setting; inspect controls before more GPU work')
    observed_x=np.array([r['features'] for r in valid]);observed_y=np.array([r['measured_coarse_cv_loss'] for r in valid]);dimension=x.shape[1]
    pool=[]
    for i,unit in enumerate(qmc.Sobol(10,scramble=True,seed=100+start).random_base2(12)):
        candidate=decode(unit,cases,start);domain=rate_constraint(capsule,candidate)
        if domain['valid']:candidate['rate_constraint']=domain;pool.append(candidate)
    if len(pool)<count:raise ValueError('Insufficient physically valid acquisition points')
    design=np.array([features(c,cases) for c in pool]);chosen=[]
    if np.all(feasible):probability=np.ones(len(pool))
    else:
        with warnings.catch_warnings(record=True):
            classifier=GaussianProcessClassifier(ConstantKernel(1.,(.1,10))*Matern(np.ones(dimension),(.05,5),nu=1.5),random_state=0).fit(x,feasible)
        probability=classifier.predict_proba(design)[:,list(classifier.classes_).index(True)]
    fit_objective=len(valid)>=2
    for offset in range(count):
        distance=np.min(np.linalg.norm(design[:,None]-x[None],axis=2),axis=1)
        if fit_objective:
            with warnings.catch_warnings(record=True) as captured:
                gp=GaussianProcessRegressor(ConstantKernel(1.,(.01,100))*Matern(np.ones(dimension),(.05,5),nu=2.5)+WhiteKernel(.001,(1e-6,.25)),
                    alpha=1e-8,normalize_y=True,n_restarts_optimizer=2,random_state=0).fit(observed_x,observed_y)
            mean,sd=gp.predict(design,return_std=True);sd=np.maximum(sd,1e-12);delta=observed_y.min()-mean-.005;z=delta/sd
            acquisition=(delta*norm.cdf(z)+sd*norm.pdf(z))*probability
        else:
            mean=np.full(len(pool),observed_y[0]);sd=np.ones(len(pool));acquisition=probability*distance;captured=[]
        acquisition[distance<1e-3]=-np.inf;index=int(np.argmax(acquisition));candidate=dict(pool[index],id=f'joint-{start+offset:02d}',proposal='control_constrained_expected_improvement_mean_fantasy' if fit_objective else 'control_feasibility_exploration',
            surrogate_mean=float(mean[index]),surrogate_sd=float(sd[index]),feasibility_probability=float(probability[index]),
            surrogate_fit_warnings=[str(w.message) for w in captured])
        chosen.append(candidate);x=np.vstack((x,design[index]));observed_x=np.vstack((observed_x,design[index]));observed_y=np.append(observed_y,mean[index])
    return dict(candidates=chosen,history=history,binding=binding,reference_cases=cases,
        acquisition_only=True,surrogate_only_for_proposals=True,full_native_validation_required=True,
        invalid_configurations_have_no_fabricated_loss=True,readout_views_are_not_independent_neural_repetitions=True)
