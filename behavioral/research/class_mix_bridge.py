"""Small post-ReLU evidence bridge; normalization is only a CPU loss diagnostic.

The sensory interface is raw evidence @ M. Nonnegative row-stochastic M fixes
the global scale, preserves zero/total evidence and mixes no temporal bins.
"""
import time
import numpy as np
from scipy.optimize import minimize

EPS=1e-9


def fractions(raw):
    raw=np.asarray(raw,dtype=np.float64);total=raw.sum(1,keepdims=True)
    return np.divide(raw,total,out=np.zeros_like(raw),where=total>0)


def loss_gradient(matrix,inputs,counts,alpha):
    k=counts.shape[1];m=np.asarray(matrix).reshape(k,k);p=fractions(inputs)
    c=np.asarray(counts,dtype=np.float64);c=c/c.sum()
    predicted=p@m;delta=m-np.eye(k)
    value=-float(np.sum(c*np.log(predicted+EPS)))+alpha*float(np.sum(delta*delta))
    gradient=-(p.T@(c/(predicted+EPS)))+2*alpha*delta
    return value,gradient


def kkt(matrix,gradient):
    errors=[]
    for row,g in zip(matrix,gradient):
        active=row>1e-8
        if not np.any(active):return float('inf')
        level=float(np.mean(g[active]))
        errors.extend(np.abs(g[active]-level))
        errors.extend(np.maximum(0.,level-g[~active]))
    return float(max(errors,default=0.))


def fit(inputs,counts,alpha,seconds=30.):
    inputs,counts=map(lambda a:np.asarray(a,dtype=np.float64),(inputs,counts))
    if (inputs.shape!=counts.shape or inputs.ndim!=2 or np.any(inputs<0) or np.any(counts<0)
            or counts.sum()<=0 or not all(np.isfinite(a).all() for a in (inputs,counts)) or alpha<=0):
        raise ValueError('Aligned finite ownTRAIN evidence and fractional target counts required')
    k=inputs.shape[1];start=time.monotonic();warm=.99*np.eye(k)+.01/k
    initial=loss_gradient(warm,inputs,counts,alpha)[0]
    reference=loss_gradient(np.eye(k),inputs,counts,alpha)[0]
    def fun(flat):
        if time.monotonic()-start>seconds:raise TimeoutError('Class-mix fit operational watchdog')
        value,gradient=loss_gradient(flat,inputs,counts,alpha);return value,gradient.ravel()
    constraint=np.kron(np.eye(k),np.ones((1,k)))
    try:
        solved=minimize(fun,warm.ravel(),jac=True,method='SLSQP',bounds=[(0.,None)]*(k*k),
            constraints=[dict(type='eq',fun=lambda a:constraint@a-1.,jac=lambda a:constraint)],
            options=dict(ftol=1e-12,maxiter=1000))
        m=solved.x.reshape(k,k);value,g=loss_gradient(m,inputs,counts,alpha)
        residual=kkt(m,g);feas=float(np.max(np.abs(m.sum(1)-1.)))
        valid=bool(solved.success and np.isfinite(m).all() and m.min()>=0 and feas<=1e-9
            and np.isfinite(value) and value<=min(initial,reference)+1e-12 and residual<=1e-5)
        return dict(status='converged' if valid else 'invalid_nonconverged_or_worse',alpha=alpha,
            initial_loss=initial,identity_loss=reference,loss=value,solver_success=bool(solved.success),
            message=str(solved.message),iterations=int(solved.nit),kkt_residual=residual,
            row_sum_error=feas,minimum_weight=float(m.min()),wall_seconds=time.monotonic()-start),m
    except TimeoutError as exc:
        return dict(status='deadline',alpha=alpha,initial_loss=initial,identity_loss=reference,error=str(exc),
            wall_seconds=time.monotonic()-start),None


def crossentropy(matrix,inputs,counts):
    p=fractions(inputs)@matrix
    return -float(np.sum(counts*np.log(p+EPS))/counts.sum())


def apply(evidence,matrix):
    e,m=np.asarray(evidence),np.asarray(matrix)
    if e.ndim!=3 or m.shape!=(e.shape[2],e.shape[2]) or np.any(m<0) or np.any(e<0):
        raise ValueError('Nonnegative N/time/class evidence and KxK bridge required')
    if not np.allclose(m.sum(1),1.,rtol=0,atol=1e-9):raise ValueError('Global bridge-scale constraint failed')
    result=e@m
    np.testing.assert_allclose(result.sum(2),e.sum(2),rtol=0,atol=1e-8)
    return result
