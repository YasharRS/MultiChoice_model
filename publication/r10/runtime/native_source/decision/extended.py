"""Two additional intrinsic Wang parameters using the same full neural graph.

Selective recurrent gain scales both within- and between-pool AMPA/NMDA input
to selective excitatory cells. Other postsynaptic groups retain the original
couplings. Excitatory membrane tau changes the actual E voltage equation.
Neither parameter changes the number of neurons, dt, refractory rules or delays.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict,fields
import math
import numpy as np
from .tunable import CircuitParameters,TunableNetwork,build_tunable_network,parameter_vectors
from .model import WangNetwork


@dataclass(frozen=True)
class ExtendedCircuit(CircuitParameters):
    selective_recurrence_scale:float=1.
    excitatory_tau_ms:float=20.

    def __post_init__(self):
        super().__post_init__()
        if not .2<=self.selective_recurrence_scale<=1.5 or not 5<=self.excitatory_tau_ms<=60:
            raise ValueError('Extended Wang parameters outside declared physical envelope')

    def core(self):return CircuitParameters(**{f.name:getattr(self,f.name) for f in fields(CircuitParameters)})

    def to_dict(self):
        return dict(asdict(self),w_minus=self.w_minus,effective_w_plus=self.w_plus*self.selective_recurrence_scale,
                    effective_w_minus=self.w_minus*self.selective_recurrence_scale)

    @classmethod
    def from_dict(cls,value):return cls(**{f.name:value.get(f.name,f.default) for f in fields(cls)})


def parameter_vectors_extended(config,parameters):
    rows=[parameters]*config.batch_size if isinstance(parameters,ExtendedCircuit) else list(parameters)
    if len(rows)!=config.batch_size or not all(isinstance(p,ExtendedCircuit) for p in rows):raise ValueError('One extended circuit per isolated replica required')
    result=parameter_vectors(config,[p.core() for p in rows]);scale=np.repeat([p.selective_recurrence_scale for p in rows],config.n_e)
    result['wp']*=scale;result['wm']*=scale
    result['excitatory_tau_ms']=np.repeat([p.excitatory_tau_ms for p in rows],config.n_e).astype(float)
    result['metadata']=[p.to_dict() for p in rows];return result


def apply_values(model,parameters):
    import brian2 as br
    v=parameter_vectors_extended(model.config,parameters)
    model.E.fit_wp=v['wp'];model.E.fit_wm=v['wm'];model.E.fit_tau_nmda=v['tau_nmda_ms']*br.ms
    model.E.fit_inhibition=v['inhibition_e'];model.I.fit_inhibition=v['inhibition_i'];model.E.tau=v['excitatory_tau_ms']*br.ms
    for name in ('background_e','background_i'):
        if hasattr(model.objects[name],'rates'):model.objects[name].rates=v[name+'_hz']*br.Hz
    model.parameter_metadata=v['metadata']


@dataclass
class ExtendedNetwork(TunableNetwork):
    def run_args(self,stimulus_rates_hz,parameters=None):
        import brian2 as br
        arguments=WangNetwork.run_args(self,stimulus_rates_hz)
        if parameters is None:return arguments
        if self.implementation!='population_exact':raise ValueError('Dense reference graphs must be rebuilt for different parameters')
        v=parameter_vectors_extended(self.config,parameters);self.parameter_metadata=v['metadata']
        arguments.update({self.E.fit_wp:v['wp'],self.E.fit_wm:v['wm'],self.E.fit_tau_nmda:v['tau_nmda_ms']*br.ms,
            self.E.fit_inhibition:v['inhibition_e'],self.I.fit_inhibition:v['inhibition_i'],self.E.tau:v['excitatory_tau_ms']*br.ms})
        for name in ('background_e','background_i'):
            if hasattr(self.objects[name],'rates'):arguments[self.objects[name].rates]=v[name+'_hz']*br.Hz
        return arguments

    def set_parameters(self,parameters):
        if self.backend!='numpy' or self.implementation!='population_exact':raise ValueError('Use standalone run arguments or rebuild dense fixtures')
        apply_values(self,parameters)


def build_extended_network(config,parameters=None,**kwargs):
    import brian2 as br
    parameters=ExtendedCircuit() if parameters is None else parameters
    if not isinstance(parameters,ExtendedCircuit):raise TypeError('ExtendedCircuit required')
    base=build_tunable_network(config,parameters=parameters.core(),**kwargs)
    model=ExtendedNetwork(**{f.name:getattr(base,f.name) for f in fields(TunableNetwork)})
    if model.implementation=='dense':
        # Dense synaptic references independently implement the same selective
        # postsynaptic scaling, rather than reusing the population reduction.
        for name in ('ampa_ee','nmda_ee'):
            syn=model.objects[name];weights=np.asarray(syn.w[:]).copy();target=np.asarray(syn.j[:])
            weights[target<config.n_choices*config.pool_size]*=parameters.selective_recurrence_scale;syn.w=weights
        model.E.tau=parameters.excitatory_tau_ms*br.ms;model.parameter_metadata=[parameters.to_dict()]
    else:apply_values(model,parameters)
    return model
