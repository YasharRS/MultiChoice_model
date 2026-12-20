"""Explicit NMDA decay/amplitude control on the full retained Wang circuit.

Isolated-gate area matching is a new modeling control, not a claim that network
firing, NMDA current or steady-state charge is preserved. Nonlinear saturation,
voltage dependence and recurrence still evolve in each actual neuron.
"""
from dataclasses import dataclass, fields
import math
import numpy as np
from .extended import (ExtendedCircuit as BaseCircuit, ExtendedNetwork as BaseNetwork,
                       apply_values, parameter_vectors_extended)
from .tunable import TunableNetwork


def impulse_summary(tau_ms, *, dt_ms=.1, horizon_ms=10000.):
    """Single delayed presynaptic event, original simultaneous Euler s/x gates.

The common0.5ms synaptic delay merely shifts both responses. Time zero here is
the event's arrival. Sum the pre-update gate as in the retained population sum.
This isolated diagnostic is not an artificial input to the decision circuit.
"""
    if (not all(math.isfinite(v) for v in (tau_ms, dt_ms, horizon_ms))
            or not 20 <= tau_ms <= 300 or dt_ms != .1 or horizon_ms != 10000.):
        raise ValueError('Registered isolated-gate integration domain required')
    s, x, area, moment, peak = 0., 1., 0., 0., 0.
    for tick in range(round(horizon_ms/dt_ms)):
        area += s*dt_ms
        moment += tick*dt_ms*s*dt_ms
        peak = max(peak, s)
        old_s, old_x = s, x
        s = old_s + dt_ms*(-old_s/tau_ms + .5*old_x*(1.-old_s))
        x = old_x - dt_ms*old_x/2.
        if not 0 <= s <= 1 or x < 0:
            raise ValueError('Original nonlinear gate integration left its physical range')
    if area <= 0 or s > 1e-12:
        raise ValueError('Insufficient isolated-response integration horizon')
    return dict(area_ms=area, centroid_ms=moment/area, peak_gate=peak, final_gate=s,
                dt_ms=dt_ms, horizon_ms=horizon_ms)


def charge_matched_scale(tau_ms):
    reference, varied = impulse_summary(100.), impulse_summary(tau_ms)
    return reference['area_ms']/varied['area_ms']


@dataclass(frozen=True)
class ExtendedCircuit(BaseCircuit):
    nmda_conductance_scale: float = 1.

    def __post_init__(self):
        super().__post_init__()
        if (not math.isfinite(self.nmda_conductance_scale)
                or not .25 <= self.nmda_conductance_scale <= 2.):
            raise ValueError('NMDA conductance outside the registered amplitude envelope')


def parameter_vectors(config, parameters):
    rows = [parameters]*config.batch_size if isinstance(parameters, ExtendedCircuit) else list(parameters)
    if len(rows) != config.batch_size or any(not isinstance(p, ExtendedCircuit) for p in rows):
        raise ValueError('One NMDA parameter set per isolated replica required')
    result = parameter_vectors_extended(config, rows)
    result['nmda_e'] = np.repeat([p.nmda_conductance_scale for p in rows], config.n_e).astype(np.float64)
    result['nmda_i'] = np.repeat([p.nmda_conductance_scale for p in rows], config.n_i).astype(np.float64)
    return result


def apply_amplitude(model, parameters):
    values = parameter_vectors(model.config, parameters)
    model.E.fit_nmda_conductance = values['nmda_e']
    model.I.fit_nmda_conductance = values['nmda_i']
    model.parameter_metadata = values['metadata']


@dataclass
class ChargeNetwork(BaseNetwork):
    def run_args(self, stimulus_rates_hz, parameters=None):
        result = super().run_args(stimulus_rates_hz, parameters)
        if parameters is not None:
            values = parameter_vectors(self.config, parameters)
            result.update({self.E.fit_nmda_conductance: values['nmda_e'],
                           self.I.fit_nmda_conductance: values['nmda_i']})
        return result

    def set_parameters(self, parameters):
        super().set_parameters(parameters)
        apply_amplitude(self, parameters)


def build_extended_network(config, parameters=None, **kwargs):
    import brian2 as br
    from .nmda_conductance_graph import build_nmda_graph
    parameters = ExtendedCircuit() if parameters is None else parameters
    if not isinstance(parameters, ExtendedCircuit):
        raise TypeError('NMDA-amplitude ExtendedCircuit required')
    base = build_nmda_graph(config, parameters=parameters.core(), **kwargs)
    model = ChargeNetwork(**{f.name: getattr(base, f.name) for f in fields(TunableNetwork)})
    if model.implementation == 'dense':
        for name in ('ampa_ee', 'nmda_ee'):
            syn = model.objects[name]
            weights, target = np.asarray(syn.w[:]).copy(), np.asarray(syn.j[:])
            weights[target < config.n_choices*config.pool_size] *= parameters.selective_recurrence_scale
            syn.w = weights
        # Independent dense implementation scales explicit synaptic weights;
        # the population implementation multiplies linked sums per target cell.
        for name in ('nmda_ee', 'nmda_ei'):
            syn = model.objects[name]
            syn.w = np.asarray(syn.w[:]).copy()*parameters.nmda_conductance_scale
        model.E.tau = parameters.excitatory_tau_ms*br.ms
        model.parameter_metadata = [parameters.to_dict()]
    else:
        apply_values(model, parameters)
    apply_amplitude(model, parameters)
    return model
