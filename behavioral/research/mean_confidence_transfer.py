"""A separately identified confidence control for the current mean endpoints.

M0 changes calibration geometry of the gap. M1 adds one native-latency term.
Native choices and the existing empirical DT/RT mapping are never changed.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from behavioral.pilot.observation import balanced_weights,quadrature
from .pooled_observation import _native_group,_mae,endpoint_valid

BOUNDS={'M0':np.array([[-10.,10.],[0.,5.],[0.,3.]]),
        'M1':np.array([[-10.,10.],[0.,5.],[-5.,0.],[0.,3.]])}


def scales(native):
    if not len(native.valid_indices):raise ValueError('No unique native decisions; no synthetic confidence')
    x=np.column_stack((native.log_gap,native.log_latency));w=native.weights[native.valid_indices]
    mean=np.average(x,axis=0,weights=w);rms=np.sqrt(np.average((x-mean)**2,axis=0,weights=w))
    return dict(mean=mean.tolist(),rms=np.maximum(rms,1e-12).tolist(),constant=(rms<1e-12).tolist(),
        learned_on='corresponding confidence TRAIN native paths only',features=['log1p_gapHz','log_native_latency_seconds'],
        zero_latency_guard_seconds=.0001)


def point_predictions(native,model):
    family=model['family'];theta=np.asarray(model['theta'],float);bounds=BOUNDS[family]
    if theta.shape!=(len(bounds),) or not np.isfinite(theta).all() or np.any(theta<bounds[:,0]-1e-12) or np.any(theta>bounds[:,1]+1e-12):
        raise ValueError('Confidence parameters outside registered bounds')
    s=model['scales'];x=(np.column_stack((native.log_gap,native.log_latency))-s['mean'])/s['rms']
    linear=theta[0]+theta[1]*x[:,0]
    if family=='M1':linear+=theta[2]*x[:,1]
    return (100*expit(linear[:,None]+theta[-1]*quadrature(0)[None,:,2])).mean(axis=1)


class Support:
    def __init__(self,native,scale):
        group,w,total=_native_group(native);self.total=total;self.scale=scale
        x=(np.column_stack((native.log_gap,native.log_latency))-scale['mean'])/scale['rms']
        self.x,inverse=np.unique(x,axis=0,return_inverse=True);n=len(self.x)
        mass=np.bincount(group*n+inverse,weights=w,minlength=len(total)*n).reshape(len(total),n)
        self.mass=np.divide(mass,total[:,None],out=np.zeros_like(mass),where=total[:,None]>0)
        self.z=quadrature(0)[None,:,2]

    def predict(self,theta,family):
        t=np.asarray(theta,float);linear=t[0]+t[1]*self.x[:,0]
        if family=='M1':linear+=t[2]*self.x[:,1]
        points=(100*expit(linear[:,None]+t[-1]*self.z)).mean(axis=1)
        value=self.mass@points;value[self.total==0]=np.nan;return value


def starts(target,native,family,scale,m0=None):
    rows=[r for r in target.rows if endpoint_valid(r,'C')];w=balanced_weights(rows,True)
    c=np.array([r['confidence_0_100'] for r in rows],float);lc=logit(np.clip(c/100,1e-6,1-1e-6))
    mean=float(np.average(lc,weights=w));variance=float(np.average((lc-mean)**2,weights=w))
    gap_variance=float(scale['rms'][0]**2)
    moment=[mean,scale['rms'][0],np.sqrt(max(0.,variance-gap_variance))]
    constant=[float(logit(np.clip(np.average(c,weights=w)/100,1e-6,1-1e-6))),0.,0.]
    neutral=[0.,1.,1.]
    values=[moment,constant,neutral]
    if family=='M1':
        values=[[t[0],t[1],0.,t[2]] for t in values]
        if m0 is not None and m0['status']=='converged':values[0]=[m0['theta'][0],m0['theta'][1],0.,m0['theta'][2]]
        values[2][2]=-1.
    bounds=BOUNDS[family]
    return [np.clip(t,bounds[:,0],bounds[:,1]) for t in values]


def fit(target,native,family,*,attempt_seconds=120.,max_nfev=2000,m0=None,progress=None):
    if target.groups!=native.groups:raise ValueError('Confidence condition alignment changed')
    started=time.monotonic();scale=scales(native);support=Support(native,scale);attempts=[]
    for number,start in enumerate(starts(target,native,family,scale,m0)):
        tick=time.monotonic();cpu=time.process_time();calls=0;last=tick;deadline=tick+attempt_seconds
        initial=_mae(target.means['C'],support.predict(start,family),target.norms['C'])['standardized']
        def objective(t):
            nonlocal calls,last
            if time.monotonic()>deadline:raise TimeoutError('Registered confidence attempt watchdog')
            calls+=1
            if progress and time.monotonic()-last>=5:
                progress(dict(family=family,start=number,evaluations=calls,phase='fit_confidence_exact_pair_support'));last=time.monotonic()
            return _mae(target.means['C'],support.predict(t,family),target.norms['C'])['standardized']
        try:
            result=minimize(objective,start,method='Powell',bounds=BOUNDS[family],
                options=dict(maxfev=max_nfev,maxiter=60,xtol=1e-4,ftol=1e-5))
            t=np.asarray(result.x);bounds=BOUNDS[family]
            valid=bool(result.success and np.isfinite(t).all() and np.isfinite(result.fun)
                and np.all(t>=bounds[:,0]-1e-12) and np.all(t<=bounds[:,1]+1e-12) and result.fun<=initial+1e-8)
            record=dict(status='converged' if valid else 'nonconverged_or_regressed',solver_success=bool(result.success),
                theta=t.tolist(),objective=float(result.fun),message=str(result.message))
        except Exception as exc:
            record=dict(status='failed_attempt',solver_success=False,theta=None,objective=None,message=type(exc).__name__+': '+str(exc))
        record.update(start=number,initial_theta=start.tolist(),initial_objective=float(initial),evaluations=calls,
            actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
        attempts.append(record)
        if progress:progress(dict(phase='confidence_attempt_terminal',family=family,start=number,status=record['status'],evaluations=calls))
    valid=[a for a in attempts if a['status']=='converged']
    chosen=min(valid,key=lambda a:(a['objective'],a['start'])) if valid else None
    return dict(status='converged' if chosen else 'no_valid_converged_fit',family=family,scales=scale,
        theta=chosen['theta'] if chosen else None,objective=chosen['objective'] if chosen else None,
        selected_start=chosen['start'] if chosen else None,attempts=attempts,wall_seconds=time.monotonic()-started,
        native_valid_paths=len(native.valid_indices),unique_feature_pairs=len(support.x),
        no_binning_or_rounding=True,observation_quadrature_points=64,quadrature_is_not_native_repetition=True,
        nuisance_dispersion_not_identified_from_means=True,held_evaluation_performed=False)


def means(native,model):
    if model['status']!='converged':raise ValueError('Invalid confidence fit has no valid prediction')
    return Support(native,model['scales']).predict(model['theta'],model['family'])


def select(inner_scores,tolerance=.001):
    if any(len(inner_scores.get(k,[]))!=3 or not np.isfinite(inner_scores[k]).all() for k in ('M0','M1')):
        return 'old_gap'
    return 'M1' if np.mean(inner_scores['M1'])<np.mean(inner_scores['M0'])-tolerance else 'M0'
