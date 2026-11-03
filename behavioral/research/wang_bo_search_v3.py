"""Continue the same factored GP after actual owned native measurements.

Only the history admission rule changes from revision2: admit the original
reference/eightinitial points plus measured proposals owned by this context.
Objective, noise, kernels, feasibility, quadrature, pool and acquisition stay.
"""
import re
import numpy as np
from scipy.stats import norm,qmc
from .wang_bo_search import context_history,_regression,noisy_improvement,CONSTRAINTS
from .wang_bo_search_v2 import factorized_eligibility


def validate_measured_history(history,task,context):
    common={'reference',*(f'bo-init-{i:02d}' for i in range(8))}
    if not common.issubset({r['id'] for r in history}):raise ValueError('Preserve exact common initial/reference bank')
    for r in history:
        if r['id'] in common:
            origin='fixed_reference' if r['id']=='reference' else 'common_outcome_independent_initial'
            if r['proposal_origin']!=origin:raise ValueError('Changed common initial provenance')
        elif (r['proposal_origin']!=context or r.get('adaptive_owner')!=context or r.get('native_observation_verified') is not True
                or not re.fullmatch('bo-v29-'+re.escape(task)+'-'+re.escape(context)+r'-f[1-9][0-9]*',r['id'])):
            raise ValueError('Unmeasured or foreign adaptive proposal cannot enter GP')


def propose(records,task,context,*,seed=0,pool_power=12,domain=None):
    history=context_history(records,task,context)
    validate_measured_history(history,task,context)
    valid=[r for r in history if r['eligible']]
    if len(valid)<4:return dict(status='insufficient_valid_native_objectives',task=task,context=context,valid_points=len(valid),new_proposals=[])
    x=np.array([r['unit_point'] for r in valid]);y=np.array([r['joint'] for r in valid]);variance=np.array([r['variance'] for r in valid])
    if x.shape[1]!=4 or np.any((x<0)|(x>1)):raise ValueError('Wrong current4Ddomain')
    feasible=[i for i,r in enumerate(valid) if all(r['constraints'][n]<=1e-12 for n in CONSTRAINTS)]
    if not feasible or 'reference' not in [valid[i]['id'] for i in feasible]:raise ValueError('Matched reference must remain feasible')
    pool=qmc.Sobol(4,scramble=True,seed=seed).random_base2(pool_power)
    gp,center,scale,captured=_regression(x,y,variance,seed)
    improvement=noisy_improvement(gp,pool,x[feasible],seed=seed)*scale
    probability=np.ones(len(pool));constraint_models={}
    for name in CONSTRAINTS:
        cg,cm,cs,cw=_regression(x,np.array([r['constraints'][name] for r in valid]),np.array([r['constraint_variance'][name] for r in valid]),seed)
        m,sd=cg.predict(pool,return_std=True);rawmean=cm+cs*m;rawsd=np.maximum(cs*sd,1e-12)
        probability*=norm.cdf(-rawmean/rawsd);constraint_models[name]=dict(kernel=str(cg.kernel_),warnings=cw)
    technical,technical_model=factorized_eligibility(history,pool,seed)
    acquisition=improvement*probability*technical;measured=np.array([r['unit_point'] for r in history])
    acquisition[np.linalg.norm(pool[:,None]-measured[None],axis=2).min(1)<1e-3]=-np.inf
    if domain is not None:
        allowed=np.asarray(domain(pool),bool)
        if allowed.shape!=(len(pool),):raise ValueError('Physical domain mask differs')
        acquisition[~allowed]=-np.inf
    index=int(np.argmax(acquisition));mean,sd=gp.predict(pool[index:index+1],return_std=True)
    if not np.isfinite(acquisition[index]) or acquisition[index]<=0:return dict(status='no_positive_constrained_acquisition',task=task,context=context,new_proposals=[])
    return dict(status='one_ownTRAIN_proposal_requires_native_measurement',task=task,context=context,
        new_proposals=[dict(unit_point=pool[index].tolist(),proposal_origin=context,expected_improvement=float(improvement[index]),
            choice_constraint_probability_product=float(probability[index]),technical_eligibility_probability=float(technical[index]),
            acquisition=float(acquisition[index]),surrogate_mean=float(center+scale*mean[0]),surrogate_sd=float(scale*sd[0]),surrogate_values_are_not_results=True)],
        kernel=str(gp.kernel_),warnings=captured,constraint_models=constraint_models,technical_feasibility_model=technical_model,
        valid_points=len(valid),feasible_incumbents=[valid[i]['id'] for i in feasible],eligibility_model_revision=2,
        noise_note='Same locked-observer pairedR3jackknife proxy; full calibration/source uncertainty not integrated.',
        constraint_note='Same product of marginal choice/bias/tie/timeout feasibility probabilities, not an exact joint probability.',
        acquisition_quadrature_points=64,neural_repetitions_added=0,other_context_outcomes_used=False,held_evaluation_performed=False)
