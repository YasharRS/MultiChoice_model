"""Prospective empirical response-clock calibration with a nonnegative offset.

This separate family is not adopted by any current fit. Its first seven
coordinates, conditional response distributions and losses come from the
preserved observation model. Coordinate eight is t0_s in [0,2] seconds.

L is a modeled latency relative to modeled sensory onset, not a measured
display duration or a human response time. A fixed audited cue_delay_s moves
the predicted time to the experimental response-timer origin AFTER the neural
latency has been rescaled and its existing report variability applied::

    DT = t0_s + max(exp(old_log_DT) - cue_delay_s, EPSILON_S)
    RT = DT + exp(mu_completion + sigma_completion * z_completion)

Confidence is unchanged. The64 fixed Sobol integration points are not neural
repetitions. No physiological nondecision-time inference follows from t0_s.
In particular,t0_s,time scale and the assumed neural evidence window are not
separately identified merely by fitting pooled human summaries.

Zero offset plus zero clock correction delegates to the old implementations
verbatim,including tiny positive legacy times below EPSILON_S. Any new fit
must first register its bounds,fixed cue correction/provenance and comparison
protocol. Three-class cue timing is not inferred from four-class recordings.
This module contains no optimizer and never loads or selects human data.
"""
from __future__ import annotations

import numpy as np
from behavioral.pilot import observation as legacy
from behavioral.research import fast_observation as fast_legacy

SCHEMA='prospective_empirical_offset_observation_v1'
PARAMETERS=(*legacy.PARAMETERS,'t0_s')
T0_BOUNDS_S=(0.,2.)
EPSILON_S=.0001
BOUNDS=np.vstack((legacy.BOUNDS,np.asarray(T0_BOUNDS_S,dtype=float)))
BOUNDS.flags.writeable=False

IDENTIFIABILITY_WARNING=(
    'The nonnegative offset is empirical report calibration,not a physiological '
    'nondecision-time estimate. Offset,time scale and assumed evidence-window '
    'duration can trade off; pooled-summary fitting or noiseless synthetic '
    'recovery does not establish their separate human identifiability. A constant '
    'native latency makes additive offset and time scale non-identifiable.')


def _parameters(theta):
    raw=np.asarray(theta)
    if raw.dtype.kind not in 'fiu':
        raise ValueError('Eight real numeric observation parameters required')
    theta=raw.astype(float,copy=False)
    if (theta.shape!=(8,) or not np.isfinite(theta).all()
            or np.any(theta[:7]<legacy.BOUNDS[:,0]-1e-12)
            or np.any(theta[:7]>legacy.BOUNDS[:,1]+1e-12)
            or not T0_BOUNDS_S[0]<=theta[7]<=T0_BOUNDS_S[1]):
        raise ValueError('Eight observation parameters within the prospective bounds required')
    return theta


def from_legacy(theta):
    """Embed an already specified seven-vector without fitting a parameter."""
    theta=np.asarray(theta,dtype=float)
    if theta.shape!=(7,):raise ValueError('Seven legacy observation parameters required')
    return _parameters(np.r_[theta,0.])


def _cue_delay(value,n):
    raw=np.asarray(value)
    if (raw.dtype.kind not in 'fiu' or raw.ndim>1 or
            (raw.ndim==1 and raw.shape!=(n,))):
        raise ValueError('Cue delay must be seconds as a scalar or one value per valid native path')
    delay=raw.astype(float,copy=False)
    if not np.isfinite(delay).all() or np.any(delay<0):
        raise ValueError('Cue delay must be finite,nonnegative seconds')
    return np.broadcast_to(delay,(n,))


def _arguments(theta,native,cue_delay_s):
    theta=_parameters(theta)
    delay=_cue_delay(cue_delay_s,len(native.valid_indices))
    zero=bool(theta[7]==0. and np.all(delay==0.))
    return theta,delay,zero


def predict(theta,native,*,cue_delay_s=0.,seed=0):
    """Return old-compatible log(DT),log(RT),C arrays(valid paths,64).

    cue_delay_s is fixed observation-clock information,not an eighth fitted
    latency parameter. A vector follows native.valid_indices order; it cannot
    vary across the64 observation integration points. Unknown timing defaults
    to no imposed correction; it is never silently assigned106ms.
    """
    theta,delay,zero=_arguments(theta,native,cue_delay_s)
    old=legacy.predict(theta[:7],native,seed=seed)
    if zero:return old
    elapsed=np.maximum(np.exp(old['DT'])-delay[:,None],EPSILON_S)
    logdt=np.log(theta[7]+elapsed)
    z=legacy.quadrature(seed)
    logrt=np.logaddexp(logdt,theta[2]+theta[3]*z[None,:,1])
    # Use exactly the old completion draws and old confidence output. Do not
    # recover completion by subtracting two potentially close predicted times.
    return dict(DT=logdt,RT=logrt,C=old['C'])


def native_quantiles(native,theta,*,cue_delay_s=0.):
    """Reference weighted summaries; only the prospective time law differs."""
    theta,_,zero=_arguments(theta,native,cue_delay_s)
    if zero:return legacy.native_quantiles(native,theta[:7])
    prediction=predict(theta,native,cue_delay_s=cue_delay_s)
    result={}
    for group,ids in native.group_indices.items():
        if len(ids):
            weights=np.repeat(native.weights[native.valid_indices[ids]]/64,64)
            result[group]={name:legacy.weighted_quantile(value[ids].ravel(),weights)
                for name,value in prediction.items()}
    return result


def loss(target,native,theta,details=False,*,cue_delay_s=0.):
    """The unchanged choice/time/confidence summary objective; no optimizer."""
    theta,_,zero=_arguments(theta,native,cue_delay_s)
    if zero:return legacy.loss(target,native,theta[:7],details=details)
    result=legacy.summary_distance(target,native.groups,native.matrix,
        native_quantiles(native,theta,cue_delay_s=cue_delay_s))
    if not details:return result['total']
    return dict(**result,native_paths=len(native.rows),unique_native_responses=len(native.valid_indices),
        observation_integration_points=64,integration_points_are_not_native_repetitions=True,
        time_error_cap=None,missing_response_group_penalty=1.)


def predicted_quantiles(native,theta,confidence,*,cue_delay_s=0.):
    """Fast-kernel interface for a future paired parametric/histogram control.

    A histogram mapping must already have been calibrated on the permitted
    training partition. This function only applies it; it never estimates one.
    """
    theta,_,zero=_arguments(theta,native,cue_delay_s)
    if zero:return fast_legacy.predicted_quantiles(native,theta[:7],confidence)
    prediction=predict(theta,native,cue_delay_s=cue_delay_s)
    if confidence['kind']=='histogram':
        values=np.interp(np.expm1(native.log_gap),confidence['x'],confidence['y'])
        prediction['C']=np.broadcast_to(values[:,None],(len(values),64))
    elif confidence['kind']!='parametric':raise ValueError('Unknown confidence calibration')
    result={}
    for group,ids in native.group_indices.items():
        if len(ids):
            weights=np.repeat(native.weights[native.valid_indices[ids]]/64,64)
            result[group]={name:fast_legacy.weighted_quantile(value[ids].ravel(),weights)
                for name,value in prediction.items()}
    return result


def score(target,native,calibration,*,cue_delay_s=0.):
    """Same balanced losses/counts as the old fast score,no new fit acceptance."""
    theta,_,zero=_arguments(calibration['theta'],native,cue_delay_s)
    if zero:
        return fast_legacy.score(target,native,dict(calibration,theta=theta[:7]))
    result=legacy.summary_distance(target,native.groups,native.matrix,
        predicted_quantiles(native,theta,calibration['confidence'],cue_delay_s=cue_delay_s))
    result.update(native_paths=len(native.rows),unique_neural_responses=len(native.valid_indices),
        time_quantile=(result['DT_quantile']+result['RT_quantile'])/2)
    return result


def family_spec():
    """Prospective bounds/semantics to bind in a future registered comparison."""
    return dict(schema=SCHEMA,status='prospective_not_adopted',parameter_order=list(PARAMETERS),
        bounds=BOUNDS.tolist(),t0_unit='seconds',cue_delay_unit='seconds',epsilon_s=EPSILON_S,
        cue_delay_default_s=0.,cue_delay_is_fitted=False,
        correction_order='Rescale native latency and apply existing report variability,then subtract audited cue delay,protect positivity,then add empirical offset',
        neural_latency_origin='Modeled sensory onset; assumed neural embedding,not experimental display duration',
        observed_time_origin='Recorded response timer; its relation to image onset requires session/task provenance',
        three_class_cue_delay_known=False,automatic_cross_task_timing_assignment=False,
        registration_required_before_fit=True,extra_report_parameters=1,
        observation_integration_points=64,integration_points_are_not_native_repetitions=True,
        confidence_mapping_changed=False,physiological_nondecision_time_claim=False,
        identifiability_warning=IDENTIFIABILITY_WARNING)


def parameter_report(theta,*,cue_delay_s=0.,cue_delay_source=None):
    """Describe a supplied vector without estimating or validating a human fit."""
    theta=_parameters(theta);raw=np.asarray(cue_delay_s)
    _cue_delay(cue_delay_s,1 if raw.ndim==0 else len(raw))
    result=legacy.parameter_report(theta[:7])
    result.update(vector=theta.tolist(),order=list(PARAMETERS),t0_s=float(theta[7]),
        cue_delay_s=float(raw) if raw.ndim==0 else raw.astype(float).tolist(),
        cue_delay_source=cue_delay_source,
        cue_delay_provenance_status='unspecified_no_timing_inference' if cue_delay_source is None else 'caller_supplied_requires_audit',
        interpretation='Prospective empirical report-clock calibration; not a physiological nondecision-time or synaptic estimate',
        family=family_spec(),identifiability_warning=IDENTIFIABILITY_WARNING)
    return result
