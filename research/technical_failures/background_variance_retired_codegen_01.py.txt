"""Mean-preserving background shot-noise control in the full Wang graph.

This is a new physical model control, not a change to sensory evidence.  For
each background source, eta multiplies the external AMPA jump and divides its
event rate.  Expected conductance input per time step is unchanged.  Because
the original native PoissonGroup uses one Bernoulli event per dt, its exact
variance multiplier is (eta - p0)/(1 - p0), not eta.  Recurrent dynamics and the
independent background event source of every E/I neuron are retained.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import numpy as np

from .extended import (ExtendedCircuit, ExtendedNetwork, build_extended_network,
                       parameter_vectors_extended)


@dataclass(frozen=True)
class BackgroundVarianceCircuit(ExtendedCircuit):
    background_jump_scale: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if not 1.0 <= self.background_jump_scale <= 2.0:
            raise ValueError("Background jump scale must be in the registered [1,2] envelope")

    def extended(self):
        return ExtendedCircuit(**{f.name: getattr(self, f.name)
                                  for f in fields(ExtendedCircuit)})

    @classmethod
    def from_dict(cls, value):
        return cls(**{f.name: value.get(f.name, f.default) for f in fields(cls)})


def parameter_vectors_background_variance(config, parameters):
    rows = ([parameters] * config.batch_size
            if isinstance(parameters, BackgroundVarianceCircuit) else list(parameters))
    if len(rows) != config.batch_size or not all(
            isinstance(p, BackgroundVarianceCircuit) for p in rows):
        raise ValueError("One validated background variance circuit per replica is required")
    values = parameter_vectors_extended(config, [p.extended() for p in rows])
    for label, count, jump in (("background_e", config.n_e, 2.1 / 25),
                               ("background_i", config.n_i, 1.62 / 20)):
        eta = np.repeat([p.background_jump_scale for p in rows], count).astype(np.float64)
        reference_hz = values[label + "_hz"].copy()
        p0 = reference_hz * config.dt_ms / 1000
        values[label + "_hz"] = reference_hz / eta
        values[label + "_jump"] = jump * eta
        values[label + "_mean_step"] = jump * p0
        values[label + "_variance_step"] = jump ** 2 * p0 * (eta - p0)
        if (not np.isfinite(values[label + "_jump"]).all()
                or np.any(values[label + "_hz"] * config.dt_ms / 1000 > 1)):
            raise ValueError("Background event probability exceeds the native generator domain")
    values["metadata"] = [p.to_dict() for p in rows]
    return values


@dataclass
class BackgroundVarianceNetwork(ExtendedNetwork):
    # Standalone devices retain weak owner proxies for queued connect objects.
    # Keep replaced Synapses alive for code generation, outside the active
    # Network: retaining them must never re-enable the old AMPA arrivals.
    retired_connections: tuple = ()

    def run_args(self, stimulus_rates_hz, parameters=None):
        import brian2 as br
        if parameters is None:
            return super().run_args(stimulus_rates_hz)
        if self.implementation != "population_exact":
            raise ValueError("Rebuild dense reference for changed parameters")
        rows = ([parameters] * self.config.batch_size
                if isinstance(parameters, BackgroundVarianceCircuit) else list(parameters))
        values = parameter_vectors_background_variance(self.config, rows)
        arguments = super().run_args(stimulus_rates_hz, [p.extended() for p in rows])
        for label in ("background_e", "background_i"):
            source = self.objects[label]
            if hasattr(source, "rates"):
                # Brian VariableView equality returns an array.  Reuse the
                # exact existing key rather than inserting a fresh rates view
                # with the same hash, which invokes ambiguous array equality.
                key = next(key for key in arguments
                           if getattr(key, "group_name", None) == source.name
                           and getattr(key, "name", None) == "rates")
                arguments[key] = values[label + "_hz"] * br.Hz
            arguments[self.objects[label + "_connection"].w] = values[label + "_jump"]
        self.parameter_metadata = values["metadata"]
        return arguments

    def set_parameters(self, parameters):
        if self.backend != "numpy" or self.implementation != "population_exact":
            raise ValueError("Use standalone run arguments or rebuild dense fixtures")
        rows = ([parameters] * self.config.batch_size
                if isinstance(parameters, BackgroundVarianceCircuit) else list(parameters))
        values = parameter_vectors_background_variance(self.config, rows)
        super().set_parameters([p.extended() for p in rows])
        _apply_background(self, values)


def _apply_background(model, values):
    import brian2 as br
    for label in ("background_e", "background_i"):
        if hasattr(model.objects[label], "rates"):
            model.objects[label].rates = values[label + "_hz"] * br.Hz
        model.objects[label + "_connection"].w = values[label + "_jump"]
    model.parameter_metadata = values["metadata"]


def build_background_variance_network(config, parameters=None, **kwargs):
    import brian2 as br
    parameters = BackgroundVarianceCircuit() if parameters is None else parameters
    if not isinstance(parameters, BackgroundVarianceCircuit):
        raise TypeError("BackgroundVarianceCircuit required")
    base = build_extended_network(config, parameters=parameters.extended(), **kwargs)
    model = BackgroundVarianceNetwork(**{f.name: getattr(base, f.name)
                                         for f in fields(ExtendedNetwork)})
    for label, target in (("background_e", model.E), ("background_i", model.I)):
        original = model.objects[label + "_connection"]
        model.network.remove(original)
        model.retired_connections += (original,)
        # Keep background arrivals ordered before the original sensory pathway,
        # as in the literal-jump graph, without editing the immutable base code.
        synapse = br.Synapses(model.objects[label], target, model="w : 1 (constant)",
                              on_pre="gea_post += w",
                              name="wang_external0_" + label + "*")
        synapse.connect(j="i")
        model.objects[label + "_connection"] = synapse
        model.network.add(synapse)
    values = parameter_vectors_background_variance(config, parameters)
    _apply_background(model, values)
    model.schedule = dict(model.schedule,
                          background_control="eta*jump, rate/eta; unchanged mean; independent sources",
                          background_external_delay_ms=0.0)
    return model
