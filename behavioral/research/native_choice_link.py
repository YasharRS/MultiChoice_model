"""A conditional native-choice surrogate; never a sensory-input transform.

Calibrate one temperature on preserved full-Wang responses. Human supervision
can then target that link while Wang still receives raw nonnegative evidence.
Zero/tied evidence remains an omission/tie in diagnostics, not a fake choice.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.optimize import brentq,minimize
from scipy.special import logsumexp

EPS=1e-9


def proportions(strength):
    x=np.asarray(strength,dtype=float)
    return (x+EPS)/(x.sum(axis=-1,keepdims=True)+x.shape[-1]*EPS)


def link_probabilities(e,lengths,temperature,*,diagnostic=False):
    if not np.isfinite(temperature) or temperature<=0:raise ValueError('Positive calibrated temperature required')
    e=np.asarray(e,dtype=float);lengths=np.asarray(lengths,dtype=float)
    if e.ndim!=3 or lengths.shape!=(e.shape[1],) or np.any(lengths<=0) or np.any(e<0) or not np.isfinite(e).all():
        raise ValueError('Ordered nonnegative evidence and fixed bin durations required')
    s=np.einsum('ntk,t->nk',e,lengths);logits=temperature*proportions(s)
    p=np.exp(logits-logsumexp(logits,axis=1,keepdims=True))
    if not diagnostic:return p
    k=s.shape[1];out=np.zeros((len(s),k+2));positive=s.sum(1)>0
    ties=positive&((s==s.max(1,keepdims=True)).sum(1)!=1);unique=positive&~ties
    out[unique,:k]=p[unique];out[ties,k]=1.;out[~positive,k+1]=1.
    return out


def temperature_fit(ratios,choices,weights):
    """Bounded convex 1D neural calibration; no human outcomes or intercept."""
    x=np.asarray(ratios,float);y=np.asarray(choices,int);w=np.asarray(weights,float)
    if (x.ndim!=2 or y.shape!=(len(x),) or w.shape!=y.shape or np.any(x<0)
            or not np.isfinite(x).all() or not np.allclose(x.sum(1),1.)
            or np.any(y<0) or np.any(y>=x.shape[1]) or np.any(w<0) or w.sum()<=0):
        raise ValueError('Finite unique native choices and complete rate ratios required')
    w=w/w.sum();at=x[np.arange(len(y)),y]
    def evaluate(t):
        logits=t*x;lz=logsumexp(logits,axis=1);p=np.exp(logits-lz[:,None])
        return float(np.sum(w*(lz-t*at))),float(np.sum(w*((p*x).sum(1)-at)))
    lo,hi=0.,64.;_,g0=evaluate(lo);_,g1=evaluate(hi)
    if g0>=0:t=lo;reason='lower_boundary'
    elif g1<=0:t=hi;reason='upper_boundary'
    else:t=float(brentq(lambda v:evaluate(v)[1],lo,hi,xtol=1e-10,maxiter=200));reason='derivative_root'
    loss,gradient=evaluate(t);start,_=evaluate(1.);uniform,_=evaluate(0.)
    kkt=(gradient>=-1e-8 if t==lo else gradient<=1e-8 if t==hi else abs(gradient)<=1e-8)
    valid=bool(t>0 and np.isfinite(loss) and loss<=min(start,uniform)+1e-12 and kkt)
    return dict(status='converged' if valid else 'invalid_noninformative_link',temperature=t,
        conditional_native_crossentropy=loss,temperature1_crossentropy=start,uniform_crossentropy=uniform,
        derivative=gradient,KKT_verified=bool(kkt),solution=reason,actual_neural_repetitions_created=0,
        conditions_are_not_independent_repetitions=True)


def neural_nll(ratios,choices,weights,temperature):
    x=np.asarray(ratios,float);y=np.asarray(choices,int);w=np.asarray(weights,float);w=w/w.sum()
    p=x if temperature is None else np.exp(temperature*x-logsumexp(temperature*x,axis=1,keepdims=True))
    return float(-np.sum(w*np.log(np.maximum(p[np.arange(len(y)),y],EPS))))


def loss_gradient(weights,phi,counts,prior,alpha,lengths,temperature):
    w=np.asarray(weights).reshape(prior.shape);raw=np.asarray(phi)@w
    s=np.sum(np.maximum(raw,0.)*lengths[None,:,None],axis=1);q=proportions(s)
    logits=temperature*q;lp=logits-logsumexp(logits,axis=1,keepdims=True);p=np.exp(lp)
    delta=w-prior;value=-float(np.sum(counts*lp))+alpha*float(np.sum(delta*delta))
    dq=temperature*(counts.sum(1,keepdims=True)*p-counts)
    ds=(dq-(dq*q).sum(1,keepdims=True))/(s.sum(1,keepdims=True)+counts.shape[1]*EPS)
    dz=ds[:,None,:]*lengths[None,:,None]*(raw>0)
    gradient=np.asarray(phi).reshape(-1,phi.shape[2]).T@dz.reshape(-1,counts.shape[1])+2*alpha*delta
    return value,gradient


def fit_head(phi,counts,prior,warm,alpha,lengths,temperature,*,seconds=60.):
    ids=np.flatnonzero(counts.sum(1)>0);x=np.asarray(phi[ids]);c=np.asarray(counts[ids]);c=c/c.sum()
    tick=time.monotonic();cpu=time.process_time();first,_=loss_gradient(warm,x,c,prior,alpha,lengths,temperature);calls=0
    last=np.asarray(warm).copy()
    def objective(flat):
        nonlocal calls,last
        if time.monotonic()-tick>=seconds:raise TimeoutError('Native-link head attempt watchdog')
        calls+=1;v,g=loss_gradient(flat,x,c,prior,alpha,lengths,temperature);last=flat.reshape(prior.shape).copy();return v,g.ravel()
    try:
        r=minimize(objective,np.asarray(warm).ravel(),jac=True,method='L-BFGS-B',
            options=dict(maxiter=2000,maxls=50,ftol=1e-14,gtol=1e-7))
        w=r.x.reshape(prior.shape);v,g=loss_gradient(w,x,c,prior,alpha,lengths,temperature);norm=float(np.abs(g).max())
        valid=bool(r.success and np.isfinite(w).all() and np.isfinite(v) and v<=first+1e-12 and norm<=1e-4)
        return dict(status='converged' if valid else 'invalid_nonconverged_or_worse',solver_success=bool(r.success),
            initial_loss=first,loss=v,gradient_inf=norm,iterations=int(r.nit),evaluations=calls,message=str(r.message),
            wall_seconds=time.monotonic()-tick,process_seconds=time.process_time()-cpu),w
    except TimeoutError as exc:
        value,gradient=loss_gradient(last,x,c,prior,alpha,lengths,temperature)
        return dict(status='deadline',solver_success=False,initial_loss=first,loss=value,
            gradient_inf=float(np.abs(gradient).max()),evaluations=calls,error=str(exc),
            wall_seconds=time.monotonic()-tick,process_seconds=time.process_time()-cpu),last
