"""Same pooled confidence objective evaluated on exact unique neural gap values.

No binning, rounding, probability fitting or change in the seven-parameter
observer. Native repeated paths keep their original weights. The original
observation module stays immutable so all earlier result hashes remain valid.
"""
from __future__ import annotations
from copy import deepcopy
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from behavioral.pilot.observation import BOUNDS,quadrature,parameter_report
from .pooled_observation import _native_group,_mae,initial_theta,score


class ConfidenceSupport:
    def __init__(self,native):
        group,weights,total=_native_group(native)
        self.gaps,inverse=np.unique(native.log_gap,return_inverse=True)
        self.total=total;self.native_points=len(inverse);self.z=quadrature(0)[None,:,2]
        count=len(self.gaps)
        mass=np.bincount(group*count+inverse,weights=weights,minlength=len(total)*count).reshape(len(total),count)
        self.mass=np.divide(mass,total[:,None],out=np.zeros_like(mass),where=total[:,None]>0)

    def predict(self,values):
        values=np.asarray(values,dtype=float)
        if values.shape!=(3,) or not np.isfinite(values).all():raise ValueError('Three finite confidence parameters required')
        point=(100*expit(values[0]+values[1]*self.gaps[:,None]+values[2]*self.z)).mean(axis=1)
        prediction=self.mass@point
        prediction[self.total==0]=np.nan
        return prediction


def fit_parametric(target,native,time_calibration,*,deadline,max_nfev=2000,progress=None):
    """Reuse this TRAIN's converged mean-time fit; fit only the unchanged C map."""
    started=time.monotonic()
    if time_calibration.get('status')!='converged' or time_calibration.get('confidence',{}).get('kind')!='histogram':
        raise ValueError('A converged same-TRAIN mean-time/histogram calibration is required')
    replay=score(target,native,time_calibration)
    if replay!=time_calibration['training']:raise ValueError('Time calibration belongs to another TRAIN/native set')
    support=ConfidenceSupport(native)
    if not support.native_points:raise ValueError('No unique neural choices; never synthesize confidence')
    initial=initial_theta(target,native);theta=np.asarray(time_calibration['theta'],float).copy()
    np.testing.assert_array_equal(theta[4:],initial[4:])
    confidence={'kind':'parametric'};original=score(target,native,dict(theta=initial,confidence=confidence))
    start=theta[4:].copy();start_value=_mae(target.means['C'],support.predict(start),target.norms['C'])['standardized']
    calls=0;last=time.monotonic()
    def objective(values):
        nonlocal calls,last
        if time.monotonic()>=deadline:raise TimeoutError('Retained parametric-confidence deadline')
        calls+=1
        if progress and time.monotonic()-last>5:
            progress(dict(stage='confidence_exact_support',evaluations=calls,unique_gaps=len(support.gaps)));last=time.monotonic()
        return _mae(target.means['C'],support.predict(values),target.norms['C'])['standardized']
    fit=minimize(objective,start,method='Powell',bounds=BOUNDS[4:],
        options=dict(maxfev=int(max_nfev),maxiter=60,xtol=1e-4,ftol=1e-5))
    accepted=bool(fit.success and np.isfinite(fit.fun) and fit.fun<=start_value+1e-8)
    attempt=dict(status='converged' if accepted else 'nonconverged_or_regressed',evaluations=calls,message=str(fit.message),
        start_objective=float(start_value),objective=float(fit.fun))
    if not accepted:return dict(status='confidence_fit_failed',confidence_attempt=attempt,wall_seconds=time.monotonic()-started)
    theta[4:]=fit.x;result=deepcopy(time_calibration)
    result.update(status='converged',theta=theta.tolist(),confidence=confidence,parameters=parameter_report(theta),
        confidence_attempt=attempt,training=score(target,native,dict(theta=theta,confidence=confidence)),
        fitted_free_parameters=5,wall_seconds=time.monotonic()-started,
        computational_backend=dict(kind='exact_unique_gap_support_v1',native_valid_points=support.native_points,
            unique_gap_values=len(support.gaps),rounding_or_binning=False,original_native_weights_preserved=True,
            same_Sobol_integration_points=64,integration_points_are_not_native_repeats=True,
            mean_time_calibration_reused=True))
    if (result['training']['total']>original['total']+1e-8
            or abs(result['training']['confidence_standardized']-float(fit.fun))>1e-9):
        raise ValueError('Original objective replay regressed or differs from exact-support objective')
    return result
