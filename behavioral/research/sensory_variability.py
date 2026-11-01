"""Prospective class-pool-shared sensory variability, before native Poisson input.

These normalized evidence controls are NOT an exact reproduction of Roshan's
sigma=4 stage: units, truncation and temporal sharing are explicitly specified.
The Wang equations, background drive and native Poisson randomness are not
changed here. One draw is shared by all sensory-input neurons in a class pool.

For each ordered bin, sigma = relative_sigma * mean(evidence across classes).
Consequently an entirely zero bin receives zero additional sensory input.
Rectification changes the conditional input mean; a deterministic analytic
mean-matched condition separates that change from stochastic variability.
Image totals are never normalized to a constant.
"""
from __future__ import annotations

import hashlib
import json
import math
import numpy as np
from scipy.special import ndtr,ndtri

SCHEMA='population_shared_sensory_variability_v1'
STREAM_SCHEMA='population_shared_sensory_stream_v1'
CONDITIONS=('unchanged','mean_matched','bounded_normal_per_bin','bounded_normal_per_trial')
TASK_CLASSES={'3class':('cow','dog','horse'),'4class':('car','cow','cup','pear')}
TRUNCATION_LIMIT=3.
_ROOT_TWO_PI=math.sqrt(2*math.pi)
_CDF_LOW=float(ndtr(-TRUNCATION_LIMIT))
_CDF_HIGH=float(ndtr(TRUNCATION_LIMIT))
_MASS=_CDF_HIGH-_CDF_LOW
_PHI_BOUND=math.exp(-TRUNCATION_LIMIT**2/2)/_ROOT_TWO_PI
# This is a conditioned N(0,1), not a restandardized unit-variance variable.
INNOVATION_VARIANCE=1-2*TRUNCATION_LIMIT*_PHI_BOUND/_MASS


def _scalar(value,name,*,positive=False):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,float,np.integer,np.floating)):
        raise ValueError(name+' must be a finite numeric scalar')
    value=float(value)
    if not math.isfinite(value) or (value<=0 if positive else value<0):
        raise ValueError(name+(' must be positive and finite' if positive else ' must be nonnegative and finite'))
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _array_digest(value):
    value=np.asarray(value,dtype='<f8',order='C')
    digest=hashlib.sha256(json.dumps(list(value.shape),separators=(',',':')).encode())
    digest.update(value.tobytes(order='C'));return digest.hexdigest()


def specifications(relative_sigma=1.):
    """The four registered causal contrasts; amplitude is global within a task."""
    amplitude=_scalar(relative_sigma,'relative_sigma')
    return [dict(id=name,condition=name,relative_sigma=0. if name=='unchanged' else amplitude,
        truncation_limit=TRUNCATION_LIMIT,innovation_variance=INNOVATION_VARIANCE,
        innovation_restandardized=False,population_shared=True,
        temporal_sharing=('per_trial' if name=='bounded_normal_per_trial' else
                          'per_bin' if name=='bounded_normal_per_bin' else 'deterministic'),
        paper_replication=False) for name in CONDITIONS]


def trial_draws(*,task,source_id,noise_level,repeat,seed=0,class_order=None):
    """Thirty independent conditioned-normal draws per named class pool.

    The stream identity excludes condition and amplitude, giving common random
    numbers for competing conditions. Class names are stream identifiers only;
    no true label, response, correctness or behavioral outcome is an input.
    Renumbering class-pool columns with their names permutes the same streams.
    Neither the image's pixels nor future evidence bins affect these draws.
    """
    if task not in TASK_CLASSES:raise ValueError('Explicit 3class or4class task required')
    classes=tuple(TASK_CLASSES[task] if class_order is None else class_order)
    if len(classes)!=len(TASK_CLASSES[task]) or set(classes)!=set(TASK_CLASSES[task]):
        raise ValueError('Class order must be a permutation of the actual task classes')
    if not isinstance(source_id,str) or not source_id or source_id.strip()!=source_id:
        raise ValueError('A stable nonempty source identity is required')
    if isinstance(repeat,(bool,np.bool_)) or not isinstance(repeat,(int,np.integer)) or repeat<0:
        raise ValueError('Repeat must be a nonnegative integer')
    if isinstance(seed,(bool,np.bool_)) or not isinstance(seed,(int,np.integer)) or seed<0:
        raise ValueError('Root seed must be a nonnegative integer')
    level=_scalar(noise_level,'noise_level')
    if level>1:raise ValueError('Noise fraction must be between zero and one')
    identity=dict(schema=STREAM_SCHEMA,task=task,source_id=source_id,
        noise_level=format(level,'.12g'),repeat=int(repeat),seed=int(seed))
    columns=[];pool_keys=[]
    for name in classes:
        key=_digest(dict(identity,class_pool=name));pool_keys.append(key)
        generator=np.random.Generator(np.random.PCG64(int(key,16)))
        uniform=generator.random(30)
        # Inverse-CDF sampling, not clipping unbounded Gaussian outliers.
        columns.append(ndtri(_CDF_LOW+uniform*_MASS))
    result=np.column_stack(columns)
    if result.shape!=(30,len(classes)) or not np.isfinite(result).all() or np.any(np.abs(result)>TRUNCATION_LIMIT):
        raise ValueError('Invalid bounded-normal innovations')
    return result,dict(identity,trial_key_sha256=_digest(identity),class_order=list(classes),
        pool_stream_sha256=pool_keys,base_innovations_sha256=_array_digest(result))


def mean_rectified(mu,sigma):
    """E[max(mu + sigma*Z,0)], Z~N(0,1) conditional on |Z|<=3.

    This is the marginal conditional mean for both temporal-sharing conditions.
    Independent tests integrate the truncated density rather than this formula.
    """
    mu,sigma=np.broadcast_arrays(np.asarray(mu,dtype=np.float64),np.asarray(sigma,dtype=np.float64))
    if not np.isfinite(mu).all() or not np.isfinite(sigma).all() or np.any(mu<0) or np.any(sigma<0):
        raise ValueError('Nonnegative finite location and scale required')
    result=mu.copy()
    # If mu>=3sigma every bounded draw is nonnegative and its mean is exactly mu.
    active=(sigma>0)&(mu<TRUNCATION_LIMIT*sigma)
    if np.any(active):
        m,s=mu[active],sigma[active];lower=np.maximum(-TRUNCATION_LIMIT,-m/s)
        phi=np.exp(-lower**2/2)/_ROOT_TWO_PI
        result[active]=(m*(_CDF_HIGH-ndtr(lower))+s*(phi-_PHI_BOUND))/_MASS
    if not np.isfinite(result).all() or np.any(result<0):
        raise ValueError('Expected rectified evidence overflowed')
    return result


def validate_rates(evidence,gain_hz,dt_ms=.1):
    """Reject an invalid physical rate; never cap upper rates/probabilities."""
    gain=_scalar(gain_hz,'gain_hz',positive=True);dt=_scalar(dt_ms,'dt_ms',positive=True)
    evidence=np.asarray(evidence,dtype=np.float64)
    if not evidence.size or not np.isfinite(evidence).all() or np.any(evidence<0):
        raise ValueError('Finite nonnegative sensory evidence required')
    try:
        with np.errstate(over='raise',invalid='raise'):
            rates=evidence*gain;probabilities=rates*(dt/1000.)
    except FloatingPointError as exc:raise ValueError('Physical sensory rates overflowed') from exc
    if np.any(probabilities>1):
        raise ValueError('Sensory probability exceeds one source event per integration step')
    return dict(gain_hz=gain,dt_ms=dt,max_rate_hz=float(rates.max()),
        max_probability_per_step=float(probabilities.max()),upper_rate_clipping=False)


def transform(evidence,condition,*,task,source_id,noise_level,repeat,gain_hz,
              relative_sigma=1.,seed=0,dt_ms=.1,class_order=None):
    """Return (30,K) evidence plus a small replayable audit record.

    The array is a separate float64 copy. ``unchanged`` preserves its values
    exactly. For per-trial sharing, the first innovation row is broadcast over
    all30 bins while sigma still follows the causal current-bin evidence mean.
    """
    if condition not in CONDITIONS:raise ValueError('Unknown sensory-variability condition')
    if task not in TASK_CLASSES:raise ValueError('Explicit 3class or4class task required')
    e=np.array(evidence,dtype=np.float64,order='C',copy=True)
    if e.shape!=(30,len(TASK_CLASSES[task])) or not np.isfinite(e).all() or np.any(e<0):
        raise ValueError('Nonnegative finite ordered (30,K) evidence required')
    amplitude=_scalar(relative_sigma,'relative_sigma')
    innovations,key=trial_draws(task=task,source_id=source_id,noise_level=noise_level,
        repeat=repeat,seed=seed,class_order=class_order)
    effective=0. if condition=='unchanged' else amplitude
    try:
        with np.errstate(over='raise',invalid='raise'):
            sigma=effective*e.mean(axis=1,keepdims=True)
            expected=mean_rectified(e,sigma)
            if condition=='unchanged':result=e.copy()
            elif condition=='mean_matched':result=expected.copy()
            else:
                used=innovations[:1] if condition=='bounded_normal_per_trial' else innovations
                result=np.maximum(e+sigma*used,0.)
    except FloatingPointError as exc:raise ValueError('Sensory variability overflowed') from exc
    rates=validate_rates(result,gain_hz,dt_ms)
    if not np.array_equal(result[e.sum(axis=1)==0],e[e.sum(axis=1)==0]):
        raise ValueError('Zero evidence acquired additional sensory input')
    stream=dict(key);stream['stream_schema']=stream.pop('schema')
    audit=dict(schema=SCHEMA,condition=condition,relative_sigma=effective,**stream,
        distribution='N(0,1) conditional on abs(Z)<=3; no restandardization',
        truncation_limit=TRUNCATION_LIMIT,innovation_variance=INNOVATION_VARIANCE,
        temporal_sharing=('per_trial' if condition=='bounded_normal_per_trial' else
                          'per_bin' if condition=='bounded_normal_per_bin' else 'deterministic'),
        innovations_used=condition in ('bounded_normal_per_bin','bounded_normal_per_trial'),
        input_sha256=_array_digest(e),output_sha256=_array_digest(result),
        expected_rectified_mean_sha256=_array_digest(expected),
        original_mean_total_evidence=float(e.sum(axis=1).mean()),
        conditional_expected_mean_total_evidence=float(expected.sum(axis=1).mean()),
        realized_mean_total_evidence=float(result.sum(axis=1).mean()),
        population_shared=True,image_total_normalization=False,zero_evidence_remains_zero=True,
        native_neuronal_equations_modified=False,paper_replication=False,
        paper_distinction='Normalized evidence-relative variance control; not Roshan raw-count sigma4 reproduction',
        **rates)
    return np.ascontiguousarray(result),audit
