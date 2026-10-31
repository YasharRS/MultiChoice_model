"""Confidence-only coordinate fits on fixed neural choices and report times.

The old seven-parameter observation model is unchanged. H1 adds a nonnegative
penalty for log neural elapsed time; it never uses a human trial's RT or DT.
"""
import time
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import qmc
from behavioral.pilot.observation import BOUNDS,predict as legacy_predict,quadrature,summary_distance
from .fast_observation import weighted_quantile
from .calibration import fit_histogram

KINDS=('parametric','histogram','gap_time')
EXTENDED_BOUNDS=np.vstack([BOUNDS,[0.,5.]])
VALID=('converged','valid_deterministic_mapping')


def identifiability(native):
    x=np.column_stack([np.ones(len(native.log_gap)),native.log_gap,-native.log_latency])
    rank=int(np.linalg.matrix_rank(x)) if len(x) else 0
    return dict(design_rank=rank,columns=3,log_latency_range=float(np.ptp(native.log_latency)) if len(x) else 0.,
        eligible=rank==3,interpretation='Design rank only; does not prove all summary-fit parameters are identifiable')


def confidence_values(theta,native,confidence):
    theta=np.asarray(theta,float)
    if theta.shape!=(8,) or not np.isfinite(theta).all() or np.any(theta<EXTENDED_BOUNDS[:,0]-1e-12) or np.any(theta>EXTENDED_BOUNDS[:,1]+1e-12):
        raise ValueError('Extended observation parameters outside registered bounds')
    kind=confidence['kind']
    if kind=='histogram':
        c=np.interp(np.expm1(native.log_gap),confidence['x'],confidence['y'])
        result=np.broadcast_to(c[:,None],(len(c),64)).copy()
    elif kind in ('parametric','gap_time'):
        latent=theta[4]+theta[5]*native.log_gap[:,None]
        if kind=='gap_time':latent=latent-theta[7]*native.log_latency[:,None]
        result=100*expit(latent+theta[6]*quadrature()[None,:,2])
    else:raise ValueError('Unknown confidence family')
    if kind!='gap_time' and theta[7]!=0:raise ValueError('Only H1 may carry a neural-time coefficient')
    return result


def predict(theta,native,confidence):
    values=confidence_values(theta,native,confidence)
    result=legacy_predict(np.asarray(theta)[:7],native);result['C']=values
    return result


class Engine:
    def __init__(self,target,native,time_theta,confidence):
        self.target,self.native,self.confidence=target,native,confidence
        self.time_theta=np.asarray(time_theta,float).copy()
        if self.time_theta.shape!=(7,):raise ValueError('A fixed legacy seven-parameter TRAIN initialization is required')
        base=legacy_predict(self.time_theta,native);self.continuous={};self.weights={}
        for group,ids in native.group_indices.items():
            if len(ids):
                w=np.repeat(native.weights[native.valid_indices[ids]]/64,64);self.weights[group]=w
                self.continuous[group]={key:weighted_quantile(base[key][ids].ravel(),w) for key in ('DT','RT')}

    def score(self,theta):
        if not np.array_equal(np.asarray(theta)[:4],self.time_theta[:4]):raise ValueError('Confidence fitting cannot change report-time parameters')
        values=confidence_values(theta,self.native,self.confidence);continuous={}
        for group,time_values in self.continuous.items():
            ids=self.native.group_indices[group]
            continuous[group]=dict(time_values,C=weighted_quantile(values[ids].ravel(),self.weights[group]))
        out=summary_distance(self.target,self.native.groups,self.native.matrix,continuous)
        out.update(time_quantile=(out['DT_quantile']+out['RT_quantile'])/2,native_paths=len(self.native.rows),unique_neural_responses=len(self.native.valid_indices))
        return out


def score(target,native,calibration):
    return Engine(target,native,np.asarray(calibration['theta'])[:7],calibration['confidence']).score(calibration['theta'])


def fit(target,native,kind,base_theta,*,deadline=None,progress=None):
    if kind not in KINDS:raise ValueError('Unknown registered confidence family')
    if not len(native.valid_indices):return dict(status='no_unique_native_responses')
    rank=identifiability(native)
    if kind=='gap_time' and not rank['eligible']:return dict(status='ineligible_nonidentifiable_time',identifiability=rank)
    initial=np.r_[np.asarray(base_theta,float),0.]
    confidence=fit_histogram(target,native) if kind=='histogram' else dict(kind=kind)
    engine=Engine(target,native,initial[:7],confidence)
    template=dict(schema='fixed_time_confidence_calibration_v1',theta=initial.tolist(),confidence=confidence,
        time_parameters_fixed=True,identifiability=rank,new_neural_trials=0)
    initial_score=engine.score(initial)
    if kind=='histogram':
        return dict(template,status='valid_deterministic_mapping',attempts=[],training=initial_score,
            estimator='TRAIN quantile mapping; no iterative confidence optimization')
    indices=np.array([4,5,6,7] if kind=='gap_time' else [4,5,6]);bounds=EXTENDED_BOUNDS[indices]
    jitter=qmc.Sobol(len(indices),scramble=True,seed=0).random_base2(1)-.5
    starts=[initial[indices],*[np.clip(initial[indices]+j*.2*(bounds[:,1]-bounds[:,0]),bounds[:,0],bounds[:,1]) for j in jitter]]
    attempts=[]
    for i,start in enumerate(starts):
        end=min(time.monotonic()+120,deadline if deadline is not None else float('inf'));last=0;calls=0
        def objective(values):
            nonlocal last,calls
            if time.monotonic()>=end:raise TimeoutError('Confidence-only fitting attempt budget')
            theta=initial.copy();theta[indices]=values;calls+=1
            value=engine.score(theta)['confidence_quantile']
            if progress and time.monotonic()-last>10:progress(dict(attempt=i,evaluations=calls,confidence_objective=value));last=time.monotonic()
            return value
        try:
            first=objective(start)
            result=minimize(objective,start,method='Powell',bounds=bounds,options=dict(maxfev=2000,xtol=1e-3,ftol=1e-4))
            accepted=bool(result.success and np.isfinite(result.fun) and result.fun<=first+1e-10)
            theta=initial.copy();theta[indices]=result.x
            attempts.append(dict(status='converged' if accepted else 'rejected_or_nonconverged',accepted=accepted,
                evaluations=int(result.nfev),start_objective=float(first),diagnostic_objective=float(result.fun),theta=theta.tolist() if accepted else None))
        except TimeoutError:attempts.append(dict(status='timed_out',accepted=False,evaluations=calls))
    valid=[a for a in attempts if a['accepted'] and a['diagnostic_objective']<=initial_score['confidence_quantile']+1e-10]
    if not valid:return dict(status='no_converged_nonregressing_confidence_fit',attempts=attempts,identifiability=rank)
    best=min(valid,key=lambda a:a['diagnostic_objective'])
    return dict(template,status='converged',theta=best['theta'],training=engine.score(best['theta']),attempts=attempts,
        parent_confidence_objective=initial_score['confidence_quantile'],optimized_coordinates=indices.tolist(),
        objective='Confidence coordinate of unchanged total; choice/time contributions are constant')
