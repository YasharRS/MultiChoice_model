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


def cached_rate_constraint(capsule):
    """Exact domain checks; scan immutable image evidence only once per contrast."""
    maxima={(name,value):max(float(contrast(a,value).max()) for a in arrays.values())
            for name,arrays in capsule.arrays.items() for value in CONTRASTS}
    def check(candidate):
        maximum=maxima[candidate['evidence_case'],candidate['contrast']]*capsule.gain_hz(candidate['evidence_case'],candidate['gain'])
        return dict(valid=maximum*.0001<=1,maximum_rate_hz=maximum,maximum_step_probability=maximum*.0001,
                    all_clean_noisy_rows_checked=True,labels_used=False,clipping=False)
    return check


def control_features(design):
    """Nominal controls depend on six circuit parameters and their input duration.

    The 40 Hz control schedules cancel gain, bypass image contrast and have no
    connector dependence. Do not teach their classifier a spurious dependence
    on those deliberately varied image-input settings.
    """
    return np.asarray(design)[...,np.r_[np.arange(6),8]]


def nominal_training(history,prior=()):
    """Each physical nominal protocol contributes once, across image mappings."""
    groups={}
    for row in history:
        vector=tuple(control_features(row['features']).tolist())
        groups.setdefault(vector,set()).add(bool(row['controls_eligible']))
    for row in prior:
        if row['status']!='consistent' or row['seed']!=1729:raise ValueError('A control prior contains discordant or unmatched streams')
        circuit=ExtendedCircuit.from_dict(row['circuit']);p=np.array([getattr(circuit,k) for k in PARAMETER_ORDER])
        vector=tuple(np.r_[(p-BOUNDS[:,0])/(BOUNDS[:,1]-BOUNDS[:,0]),np.log(row['window_ms']/250)/np.log(6)].tolist())
        groups.setdefault(vector,set()).add(bool(row['controls_eligible']))
    accepted=[(vector,next(iter(labels))) for vector,labels in groups.items() if len(labels)==1]
    if not accepted or not any(label for _,label in accepted):raise ValueError('No consistent responsive nominal-control observations; inspect conflicting source streams')
    return np.asarray([v for v,_ in accepted]),np.asarray([label for _,label in accepted]),dict(
        input_rows=len(history)+len(prior),unique_nominal_protocols=len(groups),training_points=len(accepted),
        discordant_points_excluded=sum(len(labels)>1 for labels in groups.values()),
        repeated_image_mappings_not_counted_as_independent_controls=True)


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
        eligibility=report['binding'].get('threshold_eligibility')
        if not isinstance(eligibility,dict):raise ValueError('Measured control eligibility is required for joint acquisition')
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
            flags=[]
            for row in rows:
                key=row['setting']['id'];h=str(float(row['threshold_hz']))
                if key not in eligibility or h not in eligibility[key]:raise ValueError('Joint readout has no measured control gate')
                flags.append(eligibility[key][h])
                if 'aggregate' not in row:continue
                folds=row.get('folds',[])
                if not eligibility[key][h]:raise ValueError('A control-rejected readout has a scored human fit')
                if row.get('status')!='coarse_only' or len(folds)!=10 or any('validation' not in f or f.get('status') not in ('moment_coarse_only','converged') for f in folds):raise ValueError('A joint acquisition score lacks ten valid internal folds')
                if not np.isfinite(row['aggregate']['total']):raise ValueError('Nonfinite joint acquisition score')
                if not np.isclose(row['aggregate']['total'],np.mean([f['validation']['total'] for f in folds]),atol=1e-12,rtol=1e-12):raise ValueError('Joint CV aggregate differs from its measured fold scores')
                valid.append(row)
            best=min(valid,key=lambda r:r['aggregate']['total']) if valid else None
            records[physical]=dict(id=physical,setting=identity,features=features(setting,cases).tolist(),feasible=best is not None,controls_eligible=any(flags),
                measured_coarse_cv_loss=None if best is None else best['aggregate']['total'],
                profiled_readout=None if best is None else dict(gate=best['setting']['readout_gate_fraction'],threshold_hz=best['threshold_hz'],confidence=best['confidence']),
                cv_report_sha256=sha(path),new_native_repetitions=0)
    return list(records.values()),binding


def propose(reports,capsule,count=4,start=8,control_prior=()):
    """Constrained EI proposes points; predictions are never neural evidence."""
    import warnings
    from scipy.stats import norm,qmc
    from sklearn.gaussian_process import GaussianProcessRegressor,GaussianProcessClassifier
    from sklearn.gaussian_process.kernels import ConstantKernel,Matern,WhiteKernel
    if not 1<=count<=4 or not 8<=start<=24-count:raise ValueError('At most twenty-four native settings, beginning with eight Sobol points')
    cases=sorted(capsule.cases);history,binding=observations(reports,cases)
    if not {f'joint-{i:02d}' for i in range(start)}<={r['id'] for r in history}:raise ValueError('Complete the registered joint native history before proposing more points')
    if sum(r['id']!='original-circuit' for r in history)+count>24:raise ValueError('Joint round exceeds its twenty-four nonreference settings')
    x=np.array([r['features'] for r in history]);feasible=np.array([r['feasible'] for r in history]);controls=np.array([r['controls_eligible'] for r in history]);valid=[r for r in history if r['feasible']]
    if not valid:raise ValueError('No responsive/calibratable native setting; inspect controls before more GPU work')
    observed_x=np.array([r['features'] for r in valid]);observed_y=np.array([r['measured_coarse_cv_loss'] for r in valid]);dimension=x.shape[1]
    pool=[];domain_check=cached_rate_constraint(capsule)
    for i,unit in enumerate(qmc.Sobol(10,scramble=True,seed=100+start).random_base2(12)):
        candidate=decode(unit,cases,start);domain=domain_check(candidate)
        if domain['valid']:candidate['rate_constraint']=domain;pool.append(candidate)
    # Keep the full joint space, and offer controlled variations around circuits
    # that actually passed native controls. A surrogate still only proposes;
    # none of these unrun settings is counted as an observation or repetition.
    units=qmc.Sobol(4,scramble=True,seed=1000+start).random_base2(7)
    for anchor in (r for r in history if r['controls_eligible']):
        for unit in units:
            candidate=dict(id=f'joint-{start:02d}',circuit=anchor['setting']['circuit'],
                gain=float(np.exp(np.log(GAINS[0])+unit[0]*np.log(GAINS[1]/GAINS[0]))),
                contrast=CONTRASTS[min(3,int(unit[1]*4))],window_ms=WINDOWS[min(3,int(unit[2]*4))],
                evidence_case=cases[min(len(cases)-1,int(unit[3]*len(cases)))],
                proposal_pool='fixed_measured_circuit_new_input',anchor_physical_candidate=anchor['id'])
            domain=domain_check(candidate)
            if domain['valid']:candidate['rate_constraint']=domain;pool.append(candidate)
        for dimension_index,key in enumerate(PARAMETER_ORDER):
            base_value=anchor['setting']['circuit'][key]
            variants=[(base_value+fraction*np.ptp(BOUNDS[dimension_index]),'one_intrinsic_parameter_perturbation') for fraction in (-.15,-.05,.05,.15)]
            variants.append((getattr(ExtendedCircuit(),key),'one_intrinsic_parameter_restored_to_reference'))
            for value,kind in variants:
                if not BOUNDS[dimension_index,0]<=value<=BOUNDS[dimension_index,1]:continue
                if np.isclose(value,base_value,rtol=0,atol=1e-12):continue
                circuit=dict(anchor['setting']['circuit'])
                circuit[key]=value;candidate=dict(anchor['setting'],id=f'joint-{start:02d}',
                    circuit=ExtendedCircuit.from_dict(circuit).to_dict(),
                    proposal_pool=kind,anchor_physical_candidate=anchor['id'],changed_intrinsic_parameter=key)
                domain=domain_check(candidate)
                if domain['valid']:candidate['rate_constraint']=domain;pool.append(candidate)
    if len(pool)<count:raise ValueError('Insufficient physically valid acquisition points')
    design=np.array([features(c,cases) for c in pool]);chosen=[]
    def probability_of_pass(train,labels,target):
        if np.all(labels):return np.ones(len(target))
        if not np.any(labels):return np.zeros(len(target))
        with warnings.catch_warnings(record=True):
            classifier=GaussianProcessClassifier(ConstantKernel(1.,(.1,10))*Matern(np.ones(train.shape[1]),(.05,5),nu=1.5),random_state=0).fit(train,labels)
        return classifier.predict_proba(target)[:,list(classifier.classes_).index(True)]
    physical_x,physical_labels,control_training=nominal_training(history,control_prior)
    control_probability=probability_of_pass(physical_x,physical_labels,control_features(design))
    calibration_probability=probability_of_pass(x[controls],feasible[controls],design)
    probability=control_probability*calibration_probability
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
            nominal_control_probability=float(control_probability[index]),conditional_calibration_probability=float(calibration_probability[index]),
            surrogate_fit_warnings=[str(w.message) for w in captured])
        chosen.append(candidate);x=np.vstack((x,design[index]));observed_x=np.vstack((observed_x,design[index]));observed_y=np.append(observed_y,mean[index])
    return dict(candidates=chosen,history=history,binding=binding,reference_cases=cases,
        acquisition_only=True,surrogate_only_for_proposals=True,full_native_validation_required=True,
        invalid_configurations_have_no_fabricated_loss=True,readout_views_are_not_independent_neural_repetitions=True,
        nominal_control_model_excludes_gain_contrast_connector=True,exact_rate_domain_maxima_cached=True,
        conditional_and_single_parameter_pools_are_unrun_proposals=True,proposal_pool_size=len(pool),
        nominal_control_training=control_training,prior_controls_used_only_for_feasibility=True)
