"""Registered H2: causal incoming chosen-evidence margin plus neural time.

This is an empirical sensory/report decoder, not a recurrent confidence signal.
It never consumes a human trial's time, confidence, true class or correctness.
"""
from dataclasses import replace
import numpy as np
from behavioral.research import timed_confidence

KIND='incoming_margin_time'


def chosen_margin(rates, boundaries_s, decision_s, choice):
    rates=np.asarray(rates,float);bounds=np.asarray(boundaries_s,float)
    if (rates.ndim!=2 or rates.shape[1]<2 or bounds.shape!=(len(rates)+1,)
            or not np.isfinite(rates).all() or np.any(rates<0)
            or not np.isfinite(bounds).all() or bounds[0]!=0 or np.any(np.diff(bounds)<=0)
            or not np.isfinite(decision_s) or decision_s<0
            or not isinstance(choice,(int,np.integer)) or not 0<=choice<rates.shape[1]):
        raise ValueError('Aligned nonnegative rates, causal clock and unique native choice required')
    durations=np.maximum(0,np.minimum(float(decision_s),bounds[1:])-bounds[:-1])
    integral=durations@rates
    return float(integral[choice]-np.max(np.delete(integral,choice)))


def training_scale(native):
    values=np.array([native.rows[i]['incoming_chosen_margin_hzs'] for i in native.valid_indices],float)
    if not len(values) or not np.isfinite(values).all():raise ValueError('Finite TRAIN native margins required')
    scale=float(np.quantile(np.abs(values),.95))
    if not np.isfinite(scale) or scale<=0:raise ValueError('No nonzero TRAIN input margin; H2 ineligible')
    return scale


def transformed(native,scale):
    if not np.isfinite(scale) or scale<=0:raise ValueError('Positive TRAIN-only margin scale required')
    values=np.array([native.rows[i]['incoming_chosen_margin_hzs'] for i in native.valid_indices],float)
    if not np.isfinite(values).all():raise ValueError('Invalid causal incoming margins')
    # Keep original rows, weights, choices and time axes exactly. The temporary
    # coordinate is consumed only by the confidence equation, never expm1/gap.
    return replace(native,log_gap=values/scale)


def internal(calibration):
    if calibration['confidence']['kind']!=KIND:raise ValueError('Explicit H2 predictor required')
    return dict(calibration,confidence=dict(kind='gap_time'))


def fit(target,native,time_theta,*,deadline=None,progress=None):
    try:scale=training_scale(native)
    except ValueError as exc:return dict(status='ineligible_input_margin',error=str(exc))
    result=timed_confidence.fit(target,transformed(native,scale),'gap_time',time_theta,deadline=deadline,progress=progress)
    result.update(schema='fixed_time_incoming_confidence_calibration_v1',
        feature=dict(kind=KIND,positive_abs_TRAIN_quantile=.95,scale_hzs=scale,units='Hz*s',
            true_class_used=False,human_trial_time_used=False,causal=True),
        required_predictor='behavioral.research.incoming_confidence')
    if result.get('status') in timed_confidence.VALID:result['confidence']=dict(kind=KIND)
    return result


def score(target,native,calibration):
    return timed_confidence.score(target,transformed(native,calibration['feature']['scale_hzs']),internal(calibration))


def predict(theta,native,calibration):
    cal=internal(calibration)
    return timed_confidence.predict(theta,transformed(native,calibration['feature']['scale_hzs']),cal['confidence'])
