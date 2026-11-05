"""Small class-shared input family; proposal learning is not a Wang fit.

A regularized TRAIN response-matrix regression supplies a fixed direction.
Its strength, common gain and ordered temporal tilt require actual native
objective measurements. No probabilities, image IDs or noise labels are inputs
to the sensory transform. The identity reproduces its unchanged parent input.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize


def objective(C,M,H,rho):
    residual=M@C-H
    return (float(np.square(residual).sum()/len(M)+rho*np.square(C-np.eye(len(C))).sum()),
        2*M.T@residual/len(M)+2*rho*(C-np.eye(len(C))))


def certificate(C,gradient,diagonal_floor=.5):
    C,gradient=np.asarray(C,float),np.asarray(gradient,float);k=len(C)
    lower=np.eye(k)*diagonal_floor
    primal=max(float(np.abs(C.sum(1)-1).max()),float(np.maximum(lower-C,0).max()),float(np.maximum(C-1,0).max()))
    residual=0.;duals=[]
    for row,g,lo in zip(C,gradient,lower):
        low=row<=lo+1e-8;high=row>=1-1e-8;free=~(low|high)
        if free.any():dual=float(-g[free].mean())
        else:
            left=float((-g[low]).max()) if low.any() else -np.inf
            right=float((-g[high]).min()) if high.any() else np.inf
            dual=float(np.clip(0,left,right)) if left<=right else .5*(left+right)
        r=g+dual;duals.append(dual)
        residual=max(residual,float(np.abs(r[free]).max()) if free.any() else 0.,
            float(np.maximum(-r[low],0).max()) if low.any() else 0.,
            float(np.maximum(r[high],0).max()) if high.any() else 0.)
    return dict(primal_inf=primal,KKT_inf=residual,row_equality_duals=duals,
        valid=bool(primal<=1e-9 and residual<=1e-5))


def fit_direction(M,H,*,rho=.01,diagonal_floor=.5):
    M,H=np.asarray(M,float),np.asarray(H,float)
    if (M.ndim!=2 or M.shape!=H.shape or M.shape[1] not in (3,4)
            or not np.isfinite(M).all() or not np.isfinite(H).all() or np.any(M<0) or np.any(H<0)
            or np.any(M.sum(1)>1+1e-12) or not np.allclose(H.sum(1),1,rtol=0,atol=1e-12)
            or rho<=0 or diagonal_floor!=.5):
        raise ValueError('Complete nonnegative TRAIN class-response masses required')
    k=M.shape[1];identity=np.eye(k);lower=(identity*diagonal_floor).ravel();A=np.zeros((k,k*k))
    for i in range(k):A[i,i*k:(i+1)*k]=1
    def fun(x):return objective(x.reshape(k,k),M,H,rho)[0]
    def jac(x):return objective(x.reshape(k,k),M,H,rho)[1].ravel()
    result=minimize(fun,identity.ravel(),jac=jac,method='SLSQP',bounds=list(zip(lower,np.ones(k*k))),
        constraints=[dict(type='eq',fun=lambda x:A@x-1,jac=lambda x:A)],options=dict(ftol=1e-12,maxiter=1000))
    C=result.x.reshape(k,k);loss,gradient=objective(C,M,H,rho);proof=certificate(C,gradient,diagonal_floor)
    if (not result.success or not np.isfinite(C).all() or np.any(C<0) or loss>fun(identity.ravel())+1e-12 or not proof['valid']):
        raise ValueError('Invalid constrained direction; preserve attempt, no native promotion')
    deficit=1-np.diag(C);active=deficit>1e-12
    maximum=min(4.,float(np.min((1-diagonal_floor)/deficit[active]))) if active.any() else 0.
    return dict(matrix=C,maximum_direction_strength=maximum,objective=loss,identity_objective=fun(identity.ravel()),
        gradient=gradient,certificate=proof,solver_success=bool(result.success),solver_message=str(result.message),
        iterations=int(result.nit),rho=rho,diagonal_floor=diagonal_floor,
        status='valid_proposal_direction_not_a_native_fit')


def operator(C,maximum_strength,mix):
    C=np.asarray(C,float);k=len(C)
    if (C.shape!=(k,k) or k not in (3,4) or not np.isfinite(C).all() or np.any(C<0)
            or not np.allclose(C.sum(1),1,rtol=0,atol=1e-9)
            or not np.isfinite([maximum_strength,mix]).all() or not 0<=maximum_strength<=4 or not 0<=mix<=1):
        raise ValueError('Finite fixed class-shared weights and bounded strength required')
    B=np.eye(k)+mix*maximum_strength*(C-np.eye(k))
    if np.any(B<0) or np.any(np.diag(B)<.5-1e-12):raise ValueError('Class semantics/nonnegative connection bound exceeded')
    return B


def transform(evidence,C,maximum_strength,*,mix,gain,temporal_tilt):
    e=np.asarray(evidence);k=len(C)
    if (e.dtype!=np.float64 or e.ndim!=3 or e.shape[1:]!=(30,k) or not np.isfinite(e).all() or np.any(e<0)
            or not np.isfinite([gain,temporal_tilt]).all() or not .5<=gain<=1.25 or not -.5<=temporal_tilt<=.5):
        raise ValueError('Raw float64 ordered nonnegative evidence and bounded common settings required')
    B=operator(C,maximum_strength,mix)
    if mix==0 and gain==1 and temporal_tilt==0:return e.copy()
    weights=1+temporal_tilt*np.linspace(-1,1,30)
    return (e@B)*weights[None,:,None]*gain
