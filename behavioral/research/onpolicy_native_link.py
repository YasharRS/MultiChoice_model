"""Small convex conditional-native response model, never a sensory transform.

Full: betaF*qFull. Enhanced: additionally betaE*qEarly+betaA*A*qEarly.
q are centred class fractions; A is fixed log1p(totalphysicalHz/(40*K)).
The extra terms let physical drive alter the balance of early/full evidence.
"""
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

RIDGE=.01
COEFFICIENT_SCALE=32.
UPPER=128.


def design(early,full,amplitude,family):
    e,f,a=np.asarray(early,float),np.asarray(full,float),np.asarray(amplitude,float)
    if e.shape!=f.shape or e.ndim!=2 or a.shape!=(len(e),) or not np.isfinite(e).all() or not np.isfinite(f).all() or not np.isfinite(a).all():
        raise ValueError('Finite matched neural-input feature geometry required')
    if family=='full':return f[:,None,:]
    if family=='drive_time':return np.stack((f,e,a[:,None]*e),axis=1)
    raise ValueError('Unknown registered native surrogate')


def objective(beta,x,choice,weights):
    beta=np.asarray(beta,float);weights=np.asarray(weights,float);weights=weights/weights.sum();y=np.asarray(choice,int)
    logits=np.einsum('npk,p->nk',x,beta);lp=logits-logsumexp(logits,axis=1,keepdims=True);p=np.exp(lp)
    residual=p.copy();residual[np.arange(len(y)),y]-=1
    prior=np.zeros(len(beta));prior[0]=30.;delta=(beta-prior)/COEFFICIENT_SCALE
    value=-float(np.sum(weights*lp[np.arange(len(y)),y]))+RIDGE*float(delta@delta)
    gradient=np.einsum('n,nk,npk->p',weights,residual,x)+2*RIDGE*(beta-prior)/COEFFICIENT_SCALE**2
    return value,gradient


def projected_gradient(beta,gradient):
    b,g=np.asarray(beta,float),np.asarray(gradient,float).copy()
    g[(b<=1e-10)&(g>0)]=0.;g[(b>=UPPER-1e-10)&(g<0)]=0.;return float(np.abs(g).max())


def fit(early,full,amplitude,choice,weights,family,*,baseline=None,watchdog=30.):
    x=design(early,full,amplitude,family);y=np.asarray(choice,int);w=np.asarray(weights,float)
    if y.shape!=(len(x),) or np.any(y<0) or np.any(y>=x.shape[2]) or w.shape!=y.shape or np.any(w<0) or not np.isfinite(w).all() or w.sum()<=0:
        raise ValueError('Observed unique native choices and positive balanced weights required')
    start=np.array([30.]) if family=='full' else np.array([baseline['coefficients'][0],0.,0.])
    if family=='drive_time' and baseline['status']!='converged':raise ValueError('A valid nested baseline is mandatory')
    tick=time.monotonic();cpu=time.process_time();initial,_=objective(start,x,y,w);calls=0;last=start.copy()
    def fun(b):
        nonlocal calls,last
        if time.monotonic()-tick>watchdog:raise TimeoutError('Native surrogate operational attempt watchdog')
        calls+=1;last=np.asarray(b).copy();return objective(b,x,y,w)
    try:
        r=minimize(fun,start,jac=True,method='L-BFGS-B',bounds=[(0.,UPPER)]*len(start),
            options=dict(maxiter=1000,maxls=50,ftol=1e-14,gtol=1e-8))
        value,g=objective(r.x,x,y,w);pg=projected_gradient(r.x,g)
        valid=bool(r.success and np.isfinite(r.x).all() and np.isfinite(value) and value<=initial+1e-12 and pg<=1e-4
            and np.all(r.x>=0) and np.all(r.x<=UPPER))
        result=dict(status='converged' if valid else 'invalid_nonconverged_or_regressed',solver_success=bool(r.success),
            coefficients=r.x.tolist(),objective=value,gradient=g.tolist(),projected_gradient_inf=pg,iterations=int(r.nit),message=str(r.message))
    except Exception as exc:
        value,g=objective(last,x,y,w)
        result=dict(status='failed_attempt',solver_success=False,coefficients=last.tolist(),objective=value,gradient=g.tolist(),
            projected_gradient_inf=projected_gradient(last,g),message=type(exc).__name__+': '+str(exc))
    result.update(family=family,initial_coefficients=start.tolist(),initial_objective=initial,evaluations=calls,
        conditional_native_paths=len(y),actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        regularizer=RIDGE,coefficient_scale=COEFFICIENT_SCALE,strictly_convex_in_coefficients=True)
    return result


def nll(model,early,full,amplitude,choice,weights):
    if model['status']!='converged':raise ValueError('Invalid native surrogate has no valid validation score')
    x=design(early,full,amplitude,model['family']);logits=np.einsum('npk,p->nk',x,np.array(model['coefficients']))
    lp=logits-logsumexp(logits,axis=1,keepdims=True);w=np.asarray(weights,float).copy();w/=w.sum()
    return float(-np.sum(w*lp[np.arange(len(x)),np.asarray(choice,int)]))
