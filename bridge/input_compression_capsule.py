"""Task-wide deterministic compression of sensory contrast, not classification.

The frozen 30-bin evidence, its mapping and the recurrent circuit are retained.
Compression preserves per-bin class totals at fixed gain_fraction; changing the
separate global gain_fraction is explicit. No label, outcome, noise-dependent
normalization, random sensory draw or artificial spike enters this operation.
"""
from __future__ import annotations
from copy import deepcopy
import math
import numpy as np


def checked_spec(spec):
    if not isinstance(spec, dict) or set(spec) != {'contrast_fraction', 'gain_fraction'}:
        raise ValueError('Explicit task-wide contrast_fraction and gain_fraction required')
    for value in spec.values():
        if type(value) not in (float, int) or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError('Compression fractions must be finite and in (0,1]')
    return {name: float(spec[name]) for name in ('contrast_fraction', 'gain_fraction')}


def transform(evidence, spec):
    spec = checked_spec(spec)
    e = np.asarray(evidence, np.float64)
    if e.ndim != 2 or e.shape[0] != 30 or e.shape[1] not in (3, 4) or not np.isfinite(e).all() or np.any(e < 0):
        raise ValueError('Ordered finite nonnegative 30-bin class evidence required')
    c, g = spec['contrast_fraction'], spec['gain_fraction']
    if c == 1. and g == 1.:
        return e.copy()  # Bit-exact old-input replay; no extra rounding.
    return g * (c * e + (1. - c) * e.mean(axis=1, keepdims=True))


class InputCompressionCapsule:
    def __init__(self, base, setting):
        self.base = base; self.setting = deepcopy(setting)
        self.spec = checked_spec(setting['input_compression']); self.audits = []
        orders = {'3class': ('cow', 'dog', 'horse'), '4class': ('car', 'cow', 'cup', 'pear')}
        if base.task not in orders or tuple(base.classes) != orders[base.task]:
            raise ValueError('Exact frozen task/class order required')
        if (base.task not in ('3class', '4class') or setting.get('evidence_case') != 'causal-kernel'
                or setting.get('window_ms') != 1000. or setting.get('contrast') != 1.
                or setting.get('gain') != {'3class': 16., '4class': 8.}[base.task]):
            raise ValueError('Registered full current input clock/mapping and base gain required')

    def __getattr__(self, name):
        return getattr(self.base, name)

    def evidence(self, name, item):
        if name != self.setting['evidence_case']:
            raise ValueError('Wrong frozen evidence case')
        original = self.base.evidence(name, item); output = transform(original, self.spec)
        gain = self.base.gain_hz(name, self.setting['gain'])
        maximum_rate = float(output.max() * gain)
        if maximum_rate * .0001 > 1.:
            raise ValueError('Compressed sensory rate exceeds the physical Poisson probability domain')
        error = float(np.max(np.abs(output.sum(1) - self.spec['gain_fraction'] * original.sum(1))))
        if not np.allclose(output.sum(1), self.spec['gain_fraction'] * original.sum(1), rtol=1e-12, atol=1e-12):
            raise ValueError('Unexpected change in per-bin total input')
        self.audits.append(dict(source_id=item['source_id'], split=item['split'], index=item['index'],
            repeat=item['repeat'], original_mapping_sha256=self.base.cases[name]['mapping_sha256'],
            maximum_rate_hz=maximum_rate, per_bin_total_absolute_error=error,
            effective_gain=self.setting['gain'] * self.spec['gain_fraction'],
            transformation='gain_fraction*(contrast_fraction*e+(1-contrast_fraction)*mean_classes(e))',
            class_or_noise_specific_parameters=False, new_random_sensory_noise=False))
        return output


def batch_input(capsule, batch, cfg):
    from behavioral.research.connector_gpu import batch_input as original_batch_input
    if cfg.dt_ms != .1 or cfg.duration_ms != 3000. or cfg.stim_on_ms != 50. or cfg.batch_size != 20:
        raise ValueError('Validated native clock and twenty full isolated circuits required')
    wrapped = InputCompressionCapsule(capsule, batch['setting'])
    e, gain, valid, parameters, schedule = original_batch_input(wrapped, batch, cfg)
    audits = []; pending = iter(wrapped.audits)
    for slot, item in enumerate(batch['items']):
        if item is None:
            continue
        if 'control' in item:
            audits.append(dict(slot=slot, control=item['control'], input_compression_applied=False,
                interpretation='Known direct circuit drive; nominal40Hz control bypasses sensory compression'))
        else:
            audits.append(dict(next(pending), slot=slot, input_compression_applied=True))
    return e, gain, valid, parameters, schedule, dict(spec=wrapped.spec, trials=audits,
        original_mapping_sha256=capsule.cases[batch['setting']['evidence_case']]['mapping_sha256'],
        neural_equations_changed=False, background_changed=False, image_normalization=False,
        deterministic_class_symmetric_transform=True)
