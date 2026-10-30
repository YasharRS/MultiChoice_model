"""Exact registered observation summaries with a uniform-weight quantile kernel.

Complete native repetitions have equal within-condition weights. Select only
the needed order statistics, retaining the reference implementation's exact
floating-point CDF and interpolation. Unequal or zero weights use the original
implementation. This changes computation, not the observation model or loss.
"""
from __future__ import annotations
from functools import lru_cache
import time
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc
from behavioral.pilot.observation import (
    QUANTILES, BOUNDS, moments, parameter_report,
    weighted_quantile as reference_quantile, predict, summary_distance)
from .calibration import fit_histogram


@lru_cache(maxsize=128)
def uniform_cdf(size, weight):
    weights=np.full(size,weight,dtype=float)
    result=(np.cumsum(weights)-.5*weights)/weights.sum()
    result.flags.writeable=False
    return result


def weighted_quantile(values,weights,quantiles=QUANTILES):
    values=np.asarray(values,dtype=float).ravel()
    weights=np.asarray(weights,dtype=float).ravel()
    q=np.asarray(quantiles,dtype=float)
    if (values.shape!=weights.shape or not len(values) or not q.size or
            not np.isfinite(values).all() or not np.isfinite(weights).all() or
            weights[0]<=0 or not np.isfinite(weights.sum()) or not np.all(weights==weights[0])):
        return reference_quantile(values,weights,q)
    cdf=uniform_cdf(len(values),float(weights[0]))
    upper=np.searchsorted(cdf,q,side='left')
    needed=np.unique(np.clip(np.r_[np.ravel(upper)-1,np.ravel(upper)],0,len(values)-1))
    partitioned=np.partition(values,needed)
    return np.interp(q,cdf[needed],partitioned[needed])


def predicted_quantiles(native,theta,confidence):
    prediction=predict(theta,native)
    if confidence['kind']=='histogram':
        values=np.interp(np.expm1(native.log_gap),confidence['x'],confidence['y'])
        prediction['C']=np.broadcast_to(values[:,None],(len(values),64))
    elif confidence['kind']!='parametric':
        raise ValueError('Unknown confidence calibration')
    result={}
    for group,ids in native.group_indices.items():
        if len(ids):
            weights=np.repeat(native.weights[native.valid_indices[ids]]/64,64)
            result[group]={key:weighted_quantile(value[ids].ravel(),weights)
                          for key,value in prediction.items()}
    return result


def score(target,native,calibration):
    value=summary_distance(target,native.groups,native.matrix,
        predicted_quantiles(native,calibration['theta'],calibration['confidence']))
    value.update(native_paths=len(native.rows),unique_neural_responses=len(native.valid_indices),
                 time_quantile=(value['DT_quantile']+value['RT_quantile'])/2)
    return value


class ScoringCache:
    """Cache separable report summaries during coordinate searches, exactly."""
    def __init__(self,target,native,confidence):
        self.target=target;self.native=native;self.confidence=confidence
        self.time_key=None;self.confidence_key=None
        self.time_quantiles={};self.confidence_quantiles={}

    def score(self,theta):
        theta=np.asarray(theta,dtype=float)
        if (theta.shape!=(7,) or not np.isfinite(theta).all() or
                np.any(theta<BOUNDS[:,0]-1e-12) or np.any(theta>BOUNDS[:,1]+1e-12)):
            raise ValueError('Observation parameters outside registered bounds')
        time_key=tuple(theta[:4]);confidence_key=tuple(theta[4:]) if self.confidence['kind']=='parametric' else ('histogram',)
        change_time=time_key!=self.time_key;change_confidence=confidence_key!=self.confidence_key
        if change_time or change_confidence:
            prediction=predict(theta,self.native)
            if self.confidence['kind']=='histogram':
                c=np.interp(np.expm1(self.native.log_gap),self.confidence['x'],self.confidence['y'])
                prediction['C']=np.broadcast_to(c[:,None],prediction['C'].shape)
            elif self.confidence['kind']!='parametric':raise ValueError('Unknown confidence calibration')
            for group,ids in self.native.group_indices.items():
                if not len(ids):continue
                weights=np.repeat(self.native.weights[self.native.valid_indices[ids]]/64,64)
                if change_time:
                    self.time_quantiles[group]={key:weighted_quantile(prediction[key][ids].ravel(),weights) for key in ('DT','RT')}
                if change_confidence:
                    self.confidence_quantiles[group]=weighted_quantile(prediction['C'][ids].ravel(),weights)
            self.time_key=time_key;self.confidence_key=confidence_key
        continuous={group:dict(values,C=self.confidence_quantiles[group]) for group,values in self.time_quantiles.items()}
        result=summary_distance(self.target,self.native.groups,self.native.matrix,continuous)
        result.update(native_paths=len(self.native.rows),unique_neural_responses=len(self.native.valid_indices),
            time_quantile=(result['DT_quantile']+result['RT_quantile'])/2)
        return result


def fit(target,native,kind,*,refine=False,deadline=None,progress=None):
    """Same bounded Powell protocol; only the exact quantile kernel is faster."""
    if kind not in ('histogram','parametric'):raise ValueError(kind)
    initial=moments(target,native)
    confidence=fit_histogram(target,native) if kind=='histogram' else dict(kind='parametric')
    template=dict(theta=initial.tolist(),confidence=confidence,parameters=parameter_report(initial))
    if not refine:
        template.update(status='moment_coarse_only',training=score(target,native,template))
        return template
    engine=ScoringCache(target,native,confidence)
    size=4 if kind=='histogram' else 7;bounds=BOUNDS[:size]
    jitter=qmc.Sobol(size,scramble=True,seed=0).random_base2(1)-.5
    starts=[initial[:size],*[np.clip(initial[:size]+j*.2*(bounds[:,1]-bounds[:,0]),
        bounds[:,0],bounds[:,1]) for j in jitter]]
    attempts=[]
    for index,start in enumerate(starts):
        end=min(time.monotonic()+120,deadline if deadline is not None else float('inf'))
        last=0;calls=0
        def objective(values):
            nonlocal calls,last
            now=time.monotonic()
            if now>=end:raise TimeoutError('Bounded calibration attempt')
            theta=initial.copy();theta[:size]=values;calls+=1
            value=engine.score(theta)['total']
            if progress and now-last>10:
                progress(dict(attempt=index,evaluations=calls,objective=value));last=now
            return value
        try:
            start_loss=objective(start)
            result=minimize(objective,start,method='Powell',bounds=bounds,
                options=dict(maxfev=2000,xtol=1e-3,ftol=1e-4))
            accepted=bool(result.success and np.isfinite(result.fun) and result.fun<=start_loss+1e-10)
            theta=initial.copy();theta[:size]=result.x
            attempts.append(dict(status='converged' if accepted else
                'rejected_regression' if result.success else 'nonconverged',
                accepted=accepted,evaluations=int(result.nfev),
                start_objective=float(start_loss),diagnostic_objective=float(result.fun),
                theta=theta.tolist() if accepted else None))
        except TimeoutError:
            attempts.append(dict(status='timed_out',accepted=False,evaluations=calls))
    valid=[attempt for attempt in attempts if attempt['accepted']]
    if not valid:return dict(status='no_converged_fit',attempts=attempts)
    best=min(valid,key=lambda attempt:attempt['diagnostic_objective'])
    template.update(status='converged',theta=best['theta'],
        parameters=parameter_report(best['theta']),attempts=attempts)
    template['training']=score(target,native,template)
    return template
