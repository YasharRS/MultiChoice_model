"""Convex scalar fitting of finite mixtures of ACTUAL native component choices.

Matrices are marginal response probabilities, not fabricated neural paths.
Persistent-person and independently redrawn-trial mixtures have identical
pooled marginals; this loss cannot identify their temporal persistence.
"""
import numpy as np
from scipy.special import rel_entr
from .population_gain_plan import population_weights

GUARDS=('choice_jsd','accuracy_mae','max_response_bias','tie_fraction','timeout_fraction')


def checked(matrix,k):
    m=np.asarray(matrix,float)
    if (m.shape!=(5*k,k+2) or not np.isfinite(m).all() or np.min(m)<-1e-14
            or not np.allclose(m.sum(1),1.,rtol=0,atol=1e-12)):
        raise ValueError('Every original class/noise response probability including ties/timeouts is required')
    return m


def metrics(human,matrix,k):
    h,m=checked(human,k),checked(matrix,k);mid=(m+h)/2
    label=np.tile(np.arange(k),5);idx=np.arange(5*k)
    return dict(choice_jsd=float(np.mean(np.sum(.5*rel_entr(h,mid)+.5*rel_entr(m,mid),axis=1))/np.log(2)),
                accuracy_mae=float(np.mean(abs(m[idx,label]-h[idx,label]))),
                max_response_bias=float(np.max(abs((m[:,:k]-h[:,:k]).mean(0)))),
                tie_fraction=float(m[:,k].mean()),timeout_fraction=float(m[:,k+1].mean()))


def mixture(components,family,lam,k):
    weights=population_weights(family,lam)
    if not all(g in components for g in weights):raise ValueError('Missing real native component, no interpolation/extrapolation of trajectories')
    return checked(sum(w*checked(components[g],k) for g,w in weights.items()),k)


def objective(human,matrix,k,margins):
    r=metrics(human,matrix,k)
    if not all(np.isfinite(margins[n]) and margins[n]>0 for n in ('choice_jsd','accuracy')):
        raise ValueError('Original positive TRAIN human-human choice scales required')
    return .5*(r['choice_jsd']/margins['choice_jsd']+r['accuracy_mae']/margins['accuracy'])


def subgradient(human,reference,direction,lam,k,margins):
    """Exact convex objective subgradient, including accuracy-MAE kinks."""
    h,base=checked(human,k),checked(reference,k)
    d=np.asarray(direction,float);m=base+lam*d
    terms=np.zeros_like(m);active=(d!=0)&(m>0)
    terms[active]=.5*d[active]*np.log2(2*m[active]/(m[active]+h[active]))
    zero=(d!=0)&(m<=0)
    terms[zero&(h==0)]=.5*d[zero&(h==0)]
    terms[zero&(h>0)]=-np.sign(d[zero&(h>0)])*np.inf
    js=float(terms.sum()/len(h))
    idx=np.arange(5*k);labels=np.tile(np.arange(k),5)
    residual=m[idx,labels]-h[idx,labels];slope=d[idx,labels]
    kink=abs(residual)<=1e-14
    center=float(np.sum(np.sign(residual[~kink])*slope[~kink])/len(h))
    radius=float(np.sum(abs(slope[kink]))/len(h))
    return (.5*(js/margins['choice_jsd']+(center-radius)/margins['accuracy']),
            .5*(js/margins['choice_jsd']+(center+radius)/margins['accuracy']))


def fit_lambda(human,components,family,k,margins):
    """One global optimum of the registered one-parameter convex choice loss."""
    h=checked(human,k);base=mixture(components,family,0.,k)
    end=mixture(components,family,1.,k);d=end-base;trace=[]
    def interval(x):
        low,high=subgradient(h,base,d,x,k,margins)
        trace.append(dict(lam=float(x),gradient_low=float(low) if np.isfinite(low) else str(low),
                          gradient_high=float(high) if np.isfinite(high) else str(high)))
        return low,high
    if interval(0.)[1]>=0:point=0.
    elif interval(1.)[0]<=0:point=1.
    else:
        left,right=0.,1.
        for _ in range(128):
            point=(left+right)/2;low,high=interval(point)
            if low<=0<=high or right-left<1e-14:break
            if low>0:right=point
            elif high<0:left=point
            else:raise ValueError('Non-finite convex derivative interval')
    # Evaluate all accuracy kinks and both endpoints as an independent guard
    # against numerical root placement at a nonsmooth point.
    idx=np.arange(5*k);labels=np.tile(np.arange(k),5);slope=d[idx,labels]
    candidates=[point,0.,1.]
    for residual,v in zip(base[idx,labels]-h[idx,labels],slope):
        if v and 0<=-residual/v<=1:candidates.append(float(-residual/v))
    scores=[(objective(h,(1-x)*base+x*end,k,margins),x) for x in candidates]
    loss,point=min(scores)
    low,high=subgradient(h,base,d,point,k,margins)
    tol=1e-7
    stationary=(high>=-tol if point==0 else low<=tol if point==1 else low<=tol and high>=-tol)
    initial=objective(h,base,k,margins)
    valid=bool(np.isfinite(loss) and stationary and loss<=initial+1e-12)
    return dict(status='converged' if valid else 'invalid_numerical_certificate',family=family,lam=point,
                objective=loss,initial_objective=initial,convex_stationary=bool(stationary),
                subgradient=[float(low) if np.isfinite(low) else str(low),float(high) if np.isfinite(high) else str(high)],
                mixture_weights={str(g):w for g,w in population_weights(family,point).items()},
                trace=trace,evaluations=len(trace)+len(scores),max_iterations=128,
                raw_native_components=len(components),creates_neural_trajectories=False)
