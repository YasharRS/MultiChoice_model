"""Own-context noisy constrained GP proposals, never surrogate fit results.

The finite R3 replicate variance is a conditional Monte Carlo proxy, not a
confidence interval for an adaptively calibrated behavioral model. The GP
hyperparameters use marginal likelihood; acquisition integrates uncertainty
in the latent incumbent instead of using the lowest noisy observed score.
"""
import warnings
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtri
from scipy.stats import norm,qmc
from sklearn.gaussian_process import GaussianProcessRegressor,GaussianProcessClassifier
from sklearn.gaussian_process.kernels import ConstantKernel,Matern

CONSTRAINTS=('choice_jsd','accuracy_mae','max_response_bias','tie_fraction','timeout_fraction')

def context_history(records,task,context):
    """Filter before looking at outcomes; cross-context losses cannot enter."""
    selected=[r for r in records if r['task']==task and r['context']==context]
    if len({r['id'] for r in selected})!=len(selected):raise ValueError('Duplicate own-context history')
    for r in selected:
        if r['proposal_origin'] not in ('common_outcome_independent_initial',context,'fixed_reference'):
            raise ValueError('Another context outcome-dependent point is not this history')
        if r['eligible'] and (not np.isfinite(r['joint']) or r['joint']<0 or r['variance']<0):raise ValueError('Invalid actual GP observation')
    return selected

def _regression(x,y,variance,seed):
    center=float(np.mean(y));scale=max(float(np.std(y)),.1)
    kernel=ConstantKernel(1.,(.01,100))*Matern(np.full(x.shape[1],.35),(.05,2.),nu=2.5)
    with warnings.catch_warnings(record=True) as captured:
        gp=GaussianProcessRegressor(kernel=kernel,alpha=np.maximum(variance/scale**2,1e-6),
            normalize_y=False,n_restarts_optimizer=1,random_state=seed).fit(x,(y-center)/scale)
    return gp,center,scale,[str(w.message) for w in captured]

def noisy_improvement(gp,pool,baseline,*,draws=64,seed=0):
    """MC noisy expected improvement without a dense pool×pool covariance."""
    bm,bc=gp.predict(baseline,return_cov=True);mean,sd=gp.predict(pool,return_std=True)
    bc=(bc+bc.T)/2+np.eye(len(baseline))*1e-10;chol=np.linalg.cholesky(bc)
    bt=solve_triangular(gp.L_,gp.kernel_(gp.X_train_,baseline),lower=True)
    pt=solve_triangular(gp.L_,gp.kernel_(gp.X_train_,pool),lower=True)
    cross=gp.kernel_(pool,baseline)-pt.T@bt
    coefficient=np.linalg.solve(bc,cross.T).T
    conditional_variance=np.maximum(sd**2-np.einsum('ij,ij->i',coefficient,cross),0.)
    if draws!=64:raise ValueError('Registered fixed64 acquisition quadrature points')
    z=ndtri(np.clip(qmc.Sobol(len(baseline)+1,scramble=True,seed=seed).random_base2(6),1e-12,1-1e-12))
    latent=bm+z[:,:len(baseline)]@chol.T
    conditional=mean[:,None]+coefficient@(latent-bm).T+np.sqrt(conditional_variance[:,None])*z[None,:,-1]
    return np.maximum(latent.min(axis=1)[None,:]-conditional,0.).mean(1)

def propose(records,task,context,*,seed=0,pool_power=12,domain=None):
    history=context_history(records,task,context)
    if {r['id'] for r in history}!={'reference',*(f'bo-init-{i:02d}' for i in range(8))}:raise ValueError('The exact reference and eight new initial points are required')
    valid=[r for r in history if r['eligible']]
    if len(valid)<4:return dict(status='insufficient_valid_native_objectives',task=task,context=context,valid_points=len(valid),new_proposals=[])
    x=np.array([r['unit_point'] for r in valid]);y=np.array([r['joint'] for r in valid]);variance=np.array([r['variance'] for r in valid])
    if x.shape[1]!=4 or np.any((x<0)|(x>1)):raise ValueError('Wrong current four-parameter domain')
    feasible=[i for i,r in enumerate(valid) if all(r['constraints'][n]<=1e-12 for n in CONSTRAINTS)]
    if not feasible or 'reference' not in [valid[i]['id'] for i in feasible]:raise ValueError('Fixed matched reference must remain feasible')
    pool=qmc.Sobol(4,scramble=True,seed=seed).random_base2(pool_power)
    gp,center,scale,captured=_regression(x,y,variance,seed)
    improvement=noisy_improvement(gp,pool,x[feasible],seed=seed)*scale
    probability=np.ones(len(pool));constraint_models={}
    for name in CONSTRAINTS:
        values=np.array([r['constraints'][name] for r in valid]);v=np.array([r['constraint_variance'][name] for r in valid])
        cg,cm,cs,cw=_regression(x,values,v,seed)
        m,sd=cg.predict(pool,return_std=True);rawmean=cm+cs*m;rawsd=np.maximum(cs*sd,1e-12)
        probability*=norm.cdf(-rawmean/rawsd)
        constraint_models[name]=dict(kernel=str(cg.kernel_),warnings=cw)
    eligibility=np.array([r['eligible'] for r in history],int);technical=np.ones(len(pool));classifier=None
    if len(np.unique(eligibility))>1:
        with warnings.catch_warnings(record=True) as captured_classifier:
            classifier=GaussianProcessClassifier(kernel=ConstantKernel(1.,(.01,100))*Matern(np.full(4,.35),(.05,2.),nu=2.5),random_state=seed).fit(np.array([r['unit_point'] for r in history]),eligibility)
        technical=classifier.predict_proba(pool)[:,list(classifier.classes_).index(1)]
        captured.extend(str(w.message) for w in captured_classifier)
    acquisition=improvement*probability*technical
    measured=np.array([r['unit_point'] for r in history]);distance=np.linalg.norm(pool[:,None]-measured[None],axis=2).min(1)
    acquisition[distance<1e-3]=-np.inf
    if domain is not None:
        permitted=np.asarray(domain(pool),bool)
        if permitted.shape!=(len(pool),):raise ValueError('Explicit physical-domain mask required')
        acquisition[~permitted]=-np.inf
    index=int(np.argmax(acquisition));mean,sd=gp.predict(pool[index:index+1],return_std=True)
    if not np.isfinite(acquisition[index]) or acquisition[index]<=0:return dict(status='no_positive_constrained_acquisition',task=task,context=context,new_proposals=[])
    return dict(status='one_ownTRAIN_proposal_requires_native_measurement',task=task,context=context,
        new_proposals=[dict(unit_point=pool[index].tolist(),proposal_origin=context,expected_improvement=float(improvement[index]),
            choice_constraint_probability_product=float(probability[index]),technical_eligibility_probability=float(technical[index]),
            acquisition=float(acquisition[index]),surrogate_mean=float(center+scale*mean[0]),surrogate_sd=float(scale*sd[0]),
            surrogate_values_are_not_results=True)],kernel=str(gp.kernel_),warnings=captured,constraint_models=constraint_models,
        feasibility_classifier_kernel=str(classifier.kernel_) if classifier else None,valid_points=len(valid),
        feasible_incumbents=[valid[i]['id'] for i in feasible],noise_note='Conditional three-stream variance proxy; observer fitting and source uncertainty are not integrated.',
        constraint_note='Product of marginal feasibility probabilities, not a calibrated joint probability.',
        acquisition_quadrature_points=64,neural_repetitions_added=0,other_context_outcomes_used=False,held_evaluation_performed=False)
