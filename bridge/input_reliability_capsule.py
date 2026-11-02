"""Causal evidence accumulation or TRAIN-scaled population noise.

Only the declared sensory input changes. Full Wang dynamics and frozen visual
evidence are unchanged. The 1,000ms embedding is assumed neural time, not the
historical display duration. The noise amplitude uses the existing TRAIN q95
unit, not the instantaneous image/bin mean. No per-image normalization occurs.
"""
from __future__ import annotations
from copy import deepcopy
import numpy as np
from behavioral.research.sensory_variability import trial_draws, mean_rectified, validate_rates, _array_digest

CONDITIONS = ('unchanged', 'cumulative', 'ramp', 'absolute_trial', 'absolute_mean')


def checked_spec(spec):
    if not isinstance(spec, dict) or set(spec) != {'condition', 'absolute_sigma'}:
        raise ValueError('Explicit condition and absolute_sigma required')
    condition, sigma = spec['condition'], spec['absolute_sigma']
    if condition not in CONDITIONS or type(sigma) not in (int, float) or not np.isfinite(sigma):
        raise ValueError('Unknown or nonfinite sensory condition')
    if sigma != (1. if condition.startswith('absolute_') else 0.):
        raise ValueError('Only the registered zero/one TRAIN-q95 scale is allowed')
    return dict(condition=condition, absolute_sigma=float(sigma))


def transform(evidence, spec, item, task, classes, train_scale):
    spec = checked_spec(spec); e = np.asarray(evidence, dtype=np.float64)
    if type(train_scale) not in (int, float) or not np.isfinite(train_scale) or train_scale <= 0:
        raise ValueError('Fixed positive visual TRAIN q95 scale required')
    if e.shape != (30, len(classes)) or len(classes) not in (3, 4) or not np.isfinite(e).all() or np.any(e < 0):
        raise ValueError('Finite nonnegative ordered (30,K) frozen evidence required')
    condition = spec['condition']; stream = None
    if condition == 'unchanged':
        out = e.copy()
    elif condition in ('cumulative', 'ramp'):
        # Integer integration steps reproduce the native .1ms grid exactly.
        lengths = np.diff(np.rint(np.linspace(0, 10000, 31)).astype(np.int64)) / 10000.
        out = np.cumsum(e * lengths[:, None], axis=0) if condition == 'cumulative' else e * np.cumsum(lengths)[:, None]
    else:
        # Entirely empty bins stay empty; noise on a nonempty bin can activate
        # a currently silent competitor. This is declared sensory noise.
        sigma = spec['absolute_sigma'] * train_scale * (e.sum(axis=1, keepdims=True) > 0)
        if condition == 'absolute_mean':
            out = mean_rectified(e, sigma)
        else:
            draws, stream = trial_draws(task=task, source_id=item['source_id'], noise_level=item['noise_level'],
                repeat=item['repeat'], seed=0, class_order=classes)
            out = np.maximum(e + sigma * draws[:1], 0.)
    if not np.isfinite(out).all() or np.any(out < 0) or not np.any(e) and np.any(out):
        raise ValueError('Invalid or manufactured zero-input response')
    return np.ascontiguousarray(out), dict(condition=condition, absolute_sigma=spec['absolute_sigma'],
        input_sha256=_array_digest(e), output_sha256=_array_digest(out), stream=stream,
        noise_units='Frozen visual TRAIN positive-q95 units', fixed_TRAIN_positive_q95=train_scale, class_or_noise_specific_parameters=False,
        temporal_transform='Cumulative integral / full fixed1000ms, not elapsed-time mean' if condition == 'cumulative' else condition,
        memory_can_persist_after_a_nonzero_bin=condition == 'cumulative',
        future_bins_used=False, image_total_normalization=False, neural_equations_changed=False)


class InputReliabilityCapsule:
    def __init__(self, base, setting):
        self.base = base; self.setting = deepcopy(setting); self.spec = checked_spec(setting['input_reliability']); self.audits = []
        orders = {'3class': ('cow', 'dog', 'horse'), '4class': ('car', 'cow', 'cup', 'pear')}
        if tuple(base.classes) != orders.get(base.task) or setting.get('evidence_case') != 'causal-kernel':
            raise ValueError('Exact fixed task, class order and evidence mapping required')
        if setting.get('window_ms') != 1000. or setting.get('contrast') != 1. or setting.get('gain') != {'3class': 16., '4class': 8.}[base.task]:
            raise ValueError('Preserve current reference sensory clock/gain')

    def __getattr__(self, name):
        return getattr(self.base, name)

    def evidence(self, name, item):
        if name != self.setting['evidence_case']:
            raise ValueError('Wrong frozen case')
        output, audit = transform(self.base.evidence(name, item), self.spec, item, self.base.task, self.base.classes,
            self.base.cases[name]['positive_scale95'])
        audit.update(source_id=item['source_id'], split=item['split'], index=item['index'], repeat=item['repeat'],
            original_mapping_sha256=self.base.cases[name]['mapping_sha256'], **validate_rates(output, self.base.gain_hz(name, self.setting['gain'])))
        self.audits.append(audit)
        return output


def batch_input(capsule, batch, cfg):
    from behavioral.research.connector_gpu import batch_input as original_batch_input
    if cfg.dt_ms != .1 or cfg.duration_ms != 3000. or cfg.stim_on_ms != 50. or cfg.batch_size != 20:
        raise ValueError('Preserve the validated native clock and twenty complete isolated circuits')
    wrapped = InputReliabilityCapsule(capsule, batch['setting'])
    e, gain, valid, parameters, schedule = original_batch_input(wrapped, batch, cfg)
    audits = []; pending = iter(wrapped.audits)
    for slot, item in enumerate(batch['items']):
        if item is None:
            continue
        if 'control' in item:
            audits.append(dict(slot=slot, control=item['control'], input_reliability_applied=False))
        else:
            audits.append(dict(next(pending), slot=slot, input_reliability_applied=True))
    return e, gain, valid, parameters, schedule, dict(spec=wrapped.spec, trials=audits,
        original_mapping_sha256=capsule.cases[batch['setting']['evidence_case']]['mapping_sha256'],
        neural_equations_changed=False, background_changed=False, image_normalization=False,
        full2000neuron_circuits_retained=True, zero_trajectory_stays_zero=True)
