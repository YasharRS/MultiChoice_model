"""Explicit activation thresholds for future noisy-learning comparisons.

These values are neuron firing thresholds, not Wang decision rates. They do
not change convolution weights. Missing settings retain historical defaults.
"""
import math
from numbers import Real

FIELDS=('conv1_t','conv2_t','conv3_t')


def normalize_initial_settings(settings):
    if settings is None:return None
    if not isinstance(settings,dict) or set(settings)!=set(FIELDS):
        raise ValueError('All three firing thresholds must be specified explicitly')
    if any(isinstance(v,bool) or not isinstance(v,Real) or not math.isfinite(v) or v<=0 for v in settings.values()):
        raise ValueError('Finite positive firing thresholds are required; zero cannot manufacture spikes')
    return {name:float(settings[name]) for name in FIELDS}


def configure_training_thresholds(model,settings):
    selected=normalize_initial_settings(settings)
    current={name:float(getattr(model,name)) for name in FIELDS}
    if selected is None:return current
    # Validate the whole configuration before changing a model attribute.
    for name in FIELDS:setattr(model,name,selected[name])
    return dict(selected)
