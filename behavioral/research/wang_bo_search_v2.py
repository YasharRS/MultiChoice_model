"""Physics-factored technical feasibility; same noisy behavioral acquisition.

Nominal control input rates are invariant to sensory gain/compression. Native
control eligibility is therefore learned in(w_plus,inhibition)only. Observer
support, when it varies, remains a distinct4D ownTRAIN conditional gate.
"""
import warnings
import numpy as np
from scipy.stats import norm,qmc
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import ConstantKernel,Matern
from .wang_bo_search import _regression,noisy_improvement,context_history,CONSTRAINTS

def _probability(x,labels,pool,seed):
    labels=np.asarray(labels,int)
    if not len(labels):return np.zeros(len(pool)),dict(status='no_qualified_observations',kernel=None,warnings=[])
    if len(np.unique(labels))==1:return np.full(len(pool),float(labels[0])),dict(status='constant_observed_eligibility',kernel=None,warnings=[])
    with warnings.catch_warnings(record=True) as captured:
        gp=GaussianProcessClassifier(kernel=ConstantKernel(1.,(.01,100))*Matern(np.full(x.shape[1],.35),(.05,2.),nu=2.5),random_state=seed).fit(x,labels)
    values=gp.predict_proba(pool)[:,list(gp.classes_).index(1)]
    return values,dict(status='GP_classifier',kernel=str(gp.kernel_),warnings=[str(w.message) for w in captured])

def factorized_eligibility(history,pool,seed=0):
    x=np.array([r['unit_point'] for r in history]);control=np.array([r['native_control_eligible'] for r in history],bool)
    a,am=_probability(x[:,[2,3]],control,pool[:,[2,3]],seed)
    qualified=[r for r in history if r['native_control_eligible']]
    ox=np.array([r['unit_point'] for r in qualified]);oy=np.array([r['observer_fit_eligible'] for r in qualified],int)
    b,bm=_probability(ox,oy,pool,seed)
    return a*b,dict(native_controls=am,conditional_observer_support=bm,control_feature_indices=[2,3],observer_feature_indices=[0,1,2,3],
        known_invariance='Constant-rate native controls do not depend on sensory gain or contrast',conditional_product_is_an_acquisition_approximation=True)

def propose(records,task,context,*,seed=0,pool_power=12,domain=None):
    history=context_history(records,task,context)
    if {r['id'] for r in history}!={'reference',*(f'bo-init-{i:02d}' for i in range(8))}:raise ValueError('Exact current reference plus8initial own-context points required')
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
