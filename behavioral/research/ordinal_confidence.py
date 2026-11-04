"""Ordered confidence reports from real native decisions, with fixed raw bins.

This is an empirical report layer, not a neural equation or learning rule.
No latent intercept is fitted: ordered cutpoints identify its location.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.special import expit,logit,ndtr
from scipy.optimize import minimize,nnls
from behavioral.pilot.observation import balanced_weights
from .pooled_observation import endpoint_valid,_native_group
from .mean_confidence_transfer import scales


def bin_index(values,levels):
    if levels not in (3,5):raise ValueError('Only the two preregistered ordinal resolutions')
    a=np.asarray(values,float)
    if not np.isfinite(a).all() or np.any(a<0) or np.any(a>100):raise ValueError('Original confidence must be in0--100; never impute')
    return np.searchsorted(np.linspace(0,100,levels+1)[1:-1],a,side='right')


def human_histogram(target,levels):
    rows=[r for r in target.rows if endpoint_valid(r,'C')];w=balanced_weights(rows,True)
    bins=bin_index([r['confidence_0_100'] for r in rows],levels);index={g:i for i,g in enumerate(target.groups)}
    hist=np.zeros((len(index),levels));representatives=[];empty=[]
    for r,weight,b in zip(rows,w,bins):hist[index[float(r['noise_level']),int(r['true_label_vision'])],b]+=weight
    total=hist.sum(1)
    if np.any(total<=0):raise ValueError('A missing observed group has no valid confidence score')
    hist/=total[:,None]
    for b in range(levels):
        take=bins==b
        if take.any():representatives.append(float(np.average([r['confidence_0_100'] for r,t in zip(rows,take) if t],weights=w[take])))
        else:representatives.append((b+.5)*100/levels);empty.append(b)
    return hist,np.asarray(representatives),empty


def native_mass(native):
    group,w,total=_native_group(native)
    if np.any(total<=0):raise ValueError('No fabricated confidence for an entirely missing native condition')
    mass=np.zeros((len(total),len(group)));mass[group,np.arange(len(group))]=w/total[group]
    return mass


def features(native,scale):
    return (np.column_stack((native.log_gap,native.log_latency))-scale['mean'])/scale['rms']


def probabilities(theta,x,levels,derivatives=False):
    t=np.asarray(theta,float);x=np.asarray(x,float)
    if t.shape!=(levels+1,) or np.any(np.diff(t[2:])<0):raise ValueError('Ordered cutpoints and two native covariates required')
    z=t[2:][None,:]-x@t[:2,None];cdf=expit(z);pdf=cdf*(1-cdf)
    p=np.diff(np.column_stack((np.zeros(len(x)),cdf,np.ones(len(x)))),axis=1)
    if not derivatives:return p
    jac=np.zeros((len(x),levels,len(t)))
    d=np.diff(np.column_stack((np.zeros(len(x)),-pdf,np.zeros(len(x)))),axis=1)
    jac[:,:,:2]=d[:,:,None]*x[:,None,:]
    for j in range(levels-1):jac[:,j,2+j]=pdf[:,j];jac[:,j+1,2+j]=-pdf[:,j]
    return p,jac


def loss_gradient(theta,x,mass,target,levels):
    p,jac=probabilities(theta,x,levels,True);pred=mass@p
    value=-float(np.mean(np.sum(target*np.log(pred+1e-12),axis=1)))+.005*float(np.sum(np.asarray(theta)[:2]**2))
    factor=-target/(pred+1e-12)/len(target)
    grad=np.einsum('gc,gn,ncp->p',factor,mass,jac,optimize=True);grad[:2]+=.01*np.asarray(theta)[:2]
    return value,grad


def kkt(theta,gradient,bounds):
    t=np.asarray(theta);active=[]
    for i,(lo,hi) in enumerate(bounds):
        if t[i]-lo<=1e-6:active.append(np.eye(len(t))[i])
        if hi-t[i]<=1e-6:active.append(-np.eye(len(t))[i])
    for i in range(2,len(t)-1):
        if t[i+1]-t[i]-1e-4<=1e-6:
            a=np.zeros(len(t));a[i]=-1;a[i+1]=1;active.append(a)
    if not active:return float(np.max(np.abs(gradient)))
    a=np.asarray(active).T;lam=nnls(a,gradient)[0]
    return float(np.max(np.abs(gradient-a@lam)))


def fit(target,native,levels,*,seconds=120.,max_nfev=2000):
    if target.groups!=native.groups:raise ValueError('Human/native class-noise alignment differs')
    hist,reps,empty=human_histogram(target,levels);mass=native_mass(native);scale=scales(native);x=features(native,scale)
    cumulative=hist.mean(0).cumsum()[:-1];cuts=logit(np.clip(cumulative,.001,.999))
    cuts=np.maximum.accumulate(cuts+np.arange(levels-1)*.001)
    bounds=np.array([[0.,5.],[-5.,0.]]+[[-10.,10.]]*(levels-1));attempts=[]
    for number,beta in enumerate(([0.,0.],[1.,-1.],[.5,-.5])):
        start=np.r_[beta,cuts];initial=loss_gradient(start,x,mass,hist,levels)[0];tick=time.monotonic();cpu=time.process_time();calls=0
        def objective(t):
            nonlocal calls
            calls+=1
            if calls>max_nfev or time.monotonic()-tick>seconds:raise TimeoutError('Ordinal operational attempt watchdog')
            return loss_gradient(t,x,mass,hist,levels)
        a=np.zeros((levels-2,len(start)))
        for j in range(levels-2):a[j,j+2]=-1;a[j,j+3]=1
        try:
            solved=minimize(objective,start,jac=True,method='SLSQP',bounds=bounds,
                constraints=[dict(type='ineq',fun=lambda t:a@t-1e-4,jac=lambda t:a)],
                options=dict(ftol=1e-12,maxiter=500))
            value,grad=loss_gradient(solved.x,x,mass,hist,levels);residual=kkt(solved.x,grad,bounds)
            valid=bool(solved.success and np.isfinite(solved.x).all() and np.isfinite(value) and value<=initial+1e-10
                and np.all(a@solved.x>=1e-4-1e-9) and np.all(solved.x>=bounds[:,0]-1e-9) and np.all(solved.x<=bounds[:,1]+1e-9) and residual<=1e-4)
            rec=dict(status='converged' if valid else 'invalid_nonconverged_or_regressed',theta=solved.x.tolist(),loss=value,
                solver_success=bool(solved.success),KKT_inf=residual,message=str(solved.message))
        except Exception as exc:rec=dict(status='failed_attempt',theta=None,loss=None,error=type(exc).__name__+': '+str(exc))
        rec.update(start=number,initial_theta=start.tolist(),initial_loss=initial,evaluations=calls,
            actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick);attempts.append(rec)
    valid=[a for a in attempts if a['status']=='converged'];best=min(valid,key=lambda a:(a['loss'],a['start'])) if valid else None
    return dict(status='converged' if best else 'invalid_no_converged_attempt',family='ordinal_logistic',levels=levels,
        theta=best['theta'] if best else None,scales=scale,representatives=reps.tolist(),empty_TRAIN_bins_using_fixed_midpoints=empty,
        attempts=attempts,selected_start=best['start'] if best else None,latent_intercept=0.,latent_noise_scale=1.,
        confidence_boundaries=np.linspace(0,100,levels+1).tolist(),choice_or_neural_time_changed=False)


def prediction(native,model):
    if model['status']!='converged':raise ValueError('Invalid ordinal fit has no valid prediction')
    p=native_mass(native)@probabilities(model['theta'],features(native,model['scales']),model['levels'])
    return p,p@np.asarray(model['representatives'])


def numeric_bin_probabilities(native,model,levels):
    """Analytic numeric M1 report CDF; never threshold a mean prediction."""
    if model['status']!='converged' or model['family']!='M1':raise ValueError('Valid matched numeric baseline required')
    t=np.asarray(model['theta']);x=features(native,model['scales']);mu=t[0]+t[1]*x[:,0]+t[2]*x[:,1]
    edges=logit(np.linspace(0,1,levels+1)[1:-1])
    cdf=ndtr((edges[None,:]-mu[:,None])/t[-1]) if t[-1]>1e-12 else (mu[:,None]<=edges[None,:]).astype(float)
    return native_mass(native)@np.diff(np.column_stack((np.zeros(len(mu)),cdf,np.ones(len(mu)))),axis=1)


def ranked_score(observed,predicted):
    h=np.cumsum(observed,axis=1)[:,:-1];p=np.cumsum(predicted,axis=1)[:,:-1]
    return float(np.mean((h-p)**2+h*(1-h)))
