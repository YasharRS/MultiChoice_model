"""Fit frozen-spike connector weights through a calibrated native response.

Only the supervised loss uses conditional probabilities. The Wang program
receives relu(phi @ W) times one FROZEN visual-TRAIN physical-rate scale.
"""
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

EPS=1e-9


def physical_summary(phi,weights,lengths,scale_hz):
    x=np.asarray(phi,float);w=np.asarray(weights,float)
    raw=(x.reshape(-1,x.shape[-1])@w).reshape(x.shape[:2]+(w.shape[1],))
    rates=np.maximum(raw,0)*scale_hz
    full=np.sum(rates*lengths[None,:,None],axis=1)
    early=np.sum(rates[:,:5]*lengths[None,:5,None],axis=1)
    return raw,full,early


def response_logits(full,early,coefficients):
    b=np.asarray(coefficients,float);k=full.shape[1]
    q=lambda s:(s+EPS)/(s.sum(1,keepdims=True)+k*EPS)-1/k
    qf,qe=q(full),q(early);a=np.log1p(full.sum(1,keepdims=True)/(40*k))
    return b[0]*qf if len(b)==1 else b[0]*qf+(b[1]+b[2]*a)*qe


def probabilities(phi,weights,lengths,scale_hz,coefficients):
    _,full,early=physical_summary(phi,weights,np.asarray(lengths),scale_hz)
    logits=response_logits(full,early,coefficients)
    return np.exp(logits-logsumexp(logits,axis=1,keepdims=True))


def loss_gradient(weights,phi,counts,prior,alpha,lengths,scale_hz,coefficients):
    x=np.asarray(phi,float);w=np.asarray(weights,float).reshape(prior.shape);d=np.asarray(lengths,float);b=np.asarray(coefficients,float)
    raw,full,early=physical_summary(x,w,d,scale_hz);k=counts.shape[1]
    df=full.sum(1,keepdims=True)+k*EPS;de=early.sum(1,keepdims=True)+k*EPS
    pf=(full+EPS)/df;pe=(early+EPS)/de;a=np.log1p(full.sum(1,keepdims=True)/(40*k))
    logits=b[0]*(pf-1/k)
    if len(b)==3:logits+=(b[1]+b[2]*a)*(pe-1/k)
    lp=logits-logsumexp(logits,axis=1,keepdims=True);res=counts.sum(1,keepdims=True)*np.exp(lp)-counts
    gf=b[0]*res;dsf=(gf-(gf*pf).sum(1,keepdims=True))/df
    dse=np.zeros_like(dsf)
    if len(b)==3:
        ge=(b[1]+b[2]*a)*res;dse=(ge-(ge*pe).sum(1,keepdims=True))/de
        dsf+=b[2]*(res*(pe-1/k)).sum(1,keepdims=True)/(40*k+full.sum(1,keepdims=True))
    dz=dsf[:,None,:]*d[None,:,None]
    dz[:,:5]+=dse[:,None,:]*d[None,:5,None]
    dz*=scale_hz*(raw>0)
    delta=w-prior
    value=-float(np.sum(counts*lp))+alpha*float(np.sum(delta**2))
    gradient=x.reshape(-1,x.shape[2]).T@dz.reshape(-1,k)+2*alpha*delta
    return value,gradient


def fit(phi,counts,prior,start,alpha,lengths,scale_hz,coefficients,*,seconds=180.,progress=None):
    x=np.asarray(phi);c=np.asarray(counts,float);w0=np.asarray(start,float);p=np.asarray(prior,float);d=np.asarray(lengths,float);b=np.asarray(coefficients,float)
    if (x.ndim!=3 or x.shape[1]!=30 or c.shape!=(len(x),p.shape[1]) or p.shape!=w0.shape or p.shape[0]!=x.shape[2]
            or d.shape!=(30,) or np.any(d<=0) or not np.isclose(d.sum(),1.) or b.shape not in [(1,),(3,)]
            or np.any(b<0) or np.any(c<0) or c.sum()<=0 or alpha<=0 or scale_hz<=0
            or not all(np.isfinite(v).all() for v in [x,c,p,w0,d,b]) or not np.isfinite([scale_hz,alpha,seconds]).all() or seconds<=0):
        raise ValueError('Aligned finite frozen features, ownTRAIN counts and fixed physical scale required')
    ids=np.flatnonzero(c.sum(1)>0);x=np.asarray(x[ids],float);c=c[ids].copy();c/=c.sum()
    tick=time.monotonic();cpu=time.process_time();first,_=loss_gradient(w0,x,c,p,alpha,d,scale_hz,b);calls=0;last=w0.copy();last_save=tick
    def objective(flat):
        nonlocal calls,last,last_save
        if time.monotonic()-tick>=seconds:raise TimeoutError('Drive/time connector attempt watchdog')
        value,g=loss_gradient(flat,x,c,p,alpha,d,scale_hz,b);last=flat.reshape(p.shape).copy();calls+=1
        if progress and (calls==1 or time.monotonic()-last_save>=5):
            progress(dict(evaluations=calls,loss=value,gradient_inf=float(np.abs(g).max()),elapsed_seconds=time.monotonic()-tick),last)
            last_save=time.monotonic()
        return value,g.ravel()
    try:
        result=minimize(objective,w0.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=2000,maxls=50,ftol=1e-14,gtol=1e-7))
        last=result.x.reshape(p.shape);value,g=loss_gradient(last,x,c,p,alpha,d,scale_hz,b);norm=float(np.max(np.abs(g)))
        valid=bool(result.success and np.isfinite(last).all() and np.isfinite(value) and value<=first+1e-12 and norm<=1e-4)
        record=dict(status='converged' if valid else 'invalid_nonconverged_or_worse',solver_success=bool(result.success),loss=value,gradient_inf=norm,iterations=int(result.nit),message=str(result.message))
    except TimeoutError as exc:
        value,g=loss_gradient(last,x,c,p,alpha,d,scale_hz,b)
        record=dict(status='deadline',solver_success=False,loss=value,gradient_inf=float(np.abs(g).max()),message=str(exc))
    record.update(initial_loss=first,evaluations=calls,alpha=alpha,scale_hz=scale_hz,coefficients=b.tolist(),
        selected_TRAIN_images=len(ids),actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        empirical_conditional_link_only=True,held_human_outcomes_used=False)
    return record,last
