"""Own-context GP tuning for the explicitly non-Wang Bernoulli control.

No feasible counter exists initially. First maximize constraint feasibility,
without fabricating a Wang objective at a counter parameter point. This follows
the feasibility-first principle in Gelbart etal2014 section3.2/Eq9; our MLE
hyperparameters, product approximation and conditionalR3 noise proxy are explicit.
"""
import re
import numpy as np
from scipy.stats import norm,qmc
from .wang_bo_search import _regression,noisy_improvement,CONSTRAINTS,context_history
from .wang_bo_search_v2 import _probability

BOUNDS=np.array([[-2.,1.],[1/16,1.],[0.,7.]])

def decode(unit,gain0):
    unit=np.asarray(unit,float)
    if unit.shape[-1]!=3 or np.any((unit<0)|(unit>1)) or not np.isfinite(unit).all():raise ValueError('Counter3Dunitdomain')
    z=BOUNDS[:,0]+unit*np.diff(BOUNDS,axis=1).ravel()
    return np.stack((gain0*2**z[...,0],z[...,1],np.floor(2**z[...,2]+.5)),axis=-1)

def canonical(unit,gain0):
    p=decode(unit,gain0);z=np.stack((np.log2(p[...,0]/gain0),p[...,1],np.log2(p[...,2])),axis=-1)
    return (z-BOUNDS[:,0])/np.diff(BOUNDS,axis=1).ravel()

def validate_history(records,task,context):
    selected=context_history(records,task,context);common={f'race-init-{i:02d}' for i in range(8)}
    if not common.issubset({r['id'] for r in selected}):raise ValueError('Original8actual counter points required')
    for row in selected:
        if row.get('model_family')!='independent_Bernoulli_race_control' or row.get('full_native_Wang') is not False:raise ValueError('Wang/other identities cannot be counter GP observations')
        if row['id'] in common:
            if row['proposal_origin']!='common_outcome_independent_initial':raise ValueError('Changed initial counter provenance')
        elif (row['proposal_origin']!=context or row.get('native_counter_replay_verified') is not True
                or not re.fullmatch('race-v29-'+re.escape(task)+'-'+re.escape(context)+r'-f[1-9][0-9]*',row['id'])):
            raise ValueError('Unmeasured/foreign counter point')
        if row['constraints'] is None or row['constraint_variance'] is None:raise ValueError('Actual choice constraints are required even when reporting fails')
    return selected

def propose(records,task,context,*,gain0,seed=0,pool_power=12,domain=None):
    history=validate_history(records,task,context);pool=canonical(qmc.Sobol(3,scramble=True,seed=seed).random_base2(pool_power),gain0)
    x=np.array([r['unit_point'] for r in history]);technical,tm=_probability(x,[r['eligible'] for r in history],pool,seed)
    probability=np.ones(len(pool));models={}
    for name in CONSTRAINTS:
        cg,cm,cs,cw=_regression(x,np.array([r['constraints'][name] for r in history]),np.array([r['constraint_variance'][name] for r in history]),seed)
        mean,sd=cg.predict(pool,return_std=True);probability*=norm.cdf(-(cm+cs*mean)/np.maximum(cs*sd,1e-12));models[name]=dict(kernel=str(cg.kernel_),warnings=cw)
    valid=[r for r in history if r['eligible']];feasible=[i for i,r in enumerate(valid) if all(r['constraints'][n]<=1e-12 for n in CONSTRAINTS)]
    improvement=None;objective=None
    if feasible and len(valid)>=4:
        gx=np.array([r['unit_point'] for r in valid]);gp,center,scale,warnings=_regression(gx,np.array([r['joint'] for r in valid]),np.array([r['variance'] for r in valid]),seed)
        improvement=noisy_improvement(gp,pool,gx[feasible],seed=seed)*scale;acquisition=improvement*probability*technical;mode='noisy_constrained_EI';objective=dict(kernel=str(gp.kernel_),warnings=warnings)
    else:acquisition=probability*technical;mode='feasibility_restoration'
    acquisition[np.linalg.norm(pool[:,None]-x[None],axis=2).min(1)<1e-3]=-np.inf
    if domain is not None:
        allowed=np.asarray(domain(pool),bool)
        if allowed.shape!=(len(pool),):raise ValueError('Counter physical domain mask differs')
        acquisition[~allowed]=-np.inf
    index=int(np.argmax(acquisition))
    if not np.isfinite(acquisition[index]) or acquisition[index]<=0:return dict(task=task,context=context,status='no_admissible_positive_acquisition',new_proposals=[])
    values=decode(pool[index],gain0);setting=dict(gain=float(values[0]),contrast=float(values[1]),bound=int(values[2]))
    return dict(task=task,context=context,status='own_counter_proposal_requires_actual_measurement',acquisition_mode=mode,
        new_proposals=[dict(unit_point=pool[index].tolist(),setting=setting,proposal_origin=context,acquisition=float(acquisition[index]),
            choice_constraint_probability_product=float(probability[index]),observer_support_probability=float(technical[index]),
            expected_improvement=float(improvement[index]) if improvement is not None else None,surrogate_values_are_not_results=True)],
        feasible_measured_counter_ids=[valid[i]['id'] for i in feasible],constraint_models=models,technical_model=tm,objective_model=objective,
        no_Wang_observation_in_counter_parameter_space=True,integer_bound_is_canonicalized=True,
        probability_product_is_approximation=True,held_evaluation_performed=False,neural_Wang_paths=0)
