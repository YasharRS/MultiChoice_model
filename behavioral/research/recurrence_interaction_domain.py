"""Prospective three-dimensional recurrence interaction, fixed protected heads.

The K3 anchor is the actual Goal33 trial11 circuit, not the original default.
Only within-pool strength, inhibitory strength and NMDA conductance are free.
"""
from dataclasses import replace
import hashlib
import json

import numpy as np

from decision.synaptic_precision import SynapticCircuit

ORDER = ('w_plus', 'inhibition_scale', 'nmda_conductance_scale')
HEADS = {
    '3class': '9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591',
    '4class': '03ab44a8d98c7a2e80d1847a450060a20842b4130fb01264c744c8b1fd7bc14c',
}
SUPPORT = {
    '3class': 'c7a195f91c4bb112ed11280be60c8cbda40eaffb62c1cc2a8e6d403e74f8477d',
    '4class': 'be3b98d268aff6b11d5a1eccb38d41fc5f9d0de5d9e9ae627181dbc58e418c76',
}
TRAIN_IMAGES = {'3class': 420, '4class': 560}
CONFIDENCE = {'3class': 'M1', '4class': 'parametric'}


def anchor(task):
    if task not in HEADS:
        raise ValueError('Exactly the protected K3/K4 task is required')
    if task == '4class':
        return SynapticCircuit()
    return SynapticCircuit(tau_nmda_ms=100.64713821411132,
        background_scale=0.9996754301786422,
        excitatory_tau_ms=19.486701097488403,
        nmda_conductance_scale=0.9953058230876922,
        inhibitory_tau_ms=10.026269855499267,
        gaba_decay_ms=4.886333732604981)


def bounds(task):
    center = anchor(task).nmda_conductance_scale
    return np.array([[1.5, 1.7], [.94, 1.06], [center*.94, center*1.06]], dtype=np.float64)


def circuit(task, unit):
    u = np.asarray(unit, dtype=np.float64)
    if u.shape != (3,) or not np.isfinite(u).all() or np.any((u < 0) | (u > 1)):
        raise ValueError('Exactly three finite coordinates in [0,1] are required')
    # The midpoint must reproduce the anchor byte-for-byte, including derived
    # w_minus; arithmetic through rounded endpoints can shift a final bit.
    b = bounds(task)
    center = anchor(task)
    values = b[:, 0] + u*(b[:, 1]-b[:, 0])
    values = [getattr(center, name) if v == .5 else float(x)
              for name, v, x in zip(ORDER, u, values)]
    return replace(center, **dict(zip(ORDER, values)))


def coordinates(task, parameters):
    p = parameters if isinstance(parameters, SynapticCircuit) else SynapticCircuit.from_dict(parameters)
    expected = replace(anchor(task), **{name: getattr(p, name) for name in ORDER})
    if p.to_dict() != expected.to_dict():
        raise ValueError('A fixed protected intrinsic parameter changed')
    b = bounds(task)
    u = (np.array([getattr(p, name) for name in ORDER])-b[:, 0])/(b[:, 1]-b[:, 0])
    for i, name in enumerate(ORDER):
        if getattr(p, name) == getattr(anchor(task), name):
            u[i] = .5
    if not np.isfinite(u).all() or np.any((u < 0) | (u > 1)):
        raise ValueError('Outside the registered recurrence interaction domain')
    return u


def key(task, context, unit):
    if context != 'source_0':
        raise ValueError('Original source0 ownTRAIN context required')
    value = dict(task=task, context=context, parameters=circuit(task, unit).to_dict())
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def anchor_signature(task):
    value = dict(task=task, head=HEADS[task], support=SUPPORT[task], circuit=anchor(task).to_dict(),
                 gain=16. if task == '3class' else 8., contrast=.25 if task == '3class' else 1.,
                 input_ms=[50., 1050.], dt_ms=.1, neurons=2000,
                 confidence=CONFIDENCE[task])
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
