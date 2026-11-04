"""Full-neuron sensory shot-noise and inhibitory/synaptic-time parameters.

Sensory mean matching is explicit in mean_matched_schedule. run_args accepts
already physical rates and never silently divides them again. Background drive,
recurrent arrivals, clock, refractory state and nonlinear NMDA remain retained.
"""
from dataclasses import dataclass,fields
import math
import numpy as np
from .config import WangConfig
from .inputs import RateSchedule
from .nmda_charge import (ExtendedCircuit as ParentCircuit,ChargeNetwork,
    parameter_vectors as parent_vectors,apply_amplitude)
from .extended import apply_values
from .tunable import TunableNetwork


@dataclass(frozen=True)
class SynapticCircuit(ParentCircuit):
    inhibitory_tau_ms:float=10.
    ampa_decay_ms:float=2.
    gaba_decay_ms:float=5.
    sensory_event_scale:float=1.

    def __post_init__(self):
        super().__post_init__()
        for key,lo,hi in (('inhibitory_tau_ms',5.,20.),('ampa_decay_ms',1.,4.),
                          ('gaba_decay_ms',2.5,10.),('sensory_event_scale',.5,3.)):
            value=getattr(self,key)
            if not math.isfinite(value) or not lo<=value<=hi:
                raise ValueError('Synaptic parameter outside registered envelope: '+key)


def rows_for(config,parameters):
    rows=[parameters]*config.batch_size if isinstance(parameters,SynapticCircuit) else list(parameters)
    if len(rows)!=config.batch_size or any(not isinstance(p,SynapticCircuit) for p in rows):
        raise ValueError('One validated synaptic parameter set per isolated replica required')
    return rows


def parameter_vectors(config,parameters):
    rows=rows_for(config,parameters);value=parent_vectors(config,rows)
    for key in ('ampa_decay_ms','gaba_decay_ms','sensory_event_scale'):
        for suffix,n in (('e',config.n_e),('i',config.n_i)):
            value[key+'_'+suffix]=np.repeat([getattr(p,key) for p in rows],n).astype(np.float64)
    value['inhibitory_tau_ms']=np.repeat([p.inhibitory_tau_ms for p in rows],config.n_i).astype(np.float64)
    return value


def mean_matched_schedule(reference,config,parameters):
    """Preserve expected isolated sensory AMPA area, never normalize an image."""
    if not isinstance(config,WangConfig):raise TypeError('WangConfig required')
    schedule=reference if isinstance(reference,RateSchedule) else RateSchedule(reference)
    values=np.asarray(schedule.rates_hz,dtype=np.float64)
    if values.ndim!=3 or values.shape[1:]!=(config.batch_size,config.n_choices):
        raise ValueError('Sensory reference must have ordered (time,replica,choice) shape')
    rows=rows_for(config,parameters)
    divisors=np.array([p.sensory_event_scale*p.ampa_decay_ms/2. for p in rows])
    physical=values/divisors[None,:,None]
    if not np.isfinite(physical).all() or np.any(physical<0) or np.any(physical*config.dt_ms/1000.>1):
        raise ValueError('Mean-matched native sensory probability outside physical domain; no clipping')
    return RateSchedule(physical,dt_ms=schedule.dt_ms)


def apply_synaptic(model,parameters):
    import brian2 as br
    values=parameter_vectors(model.config,parameters)
    for suffix,group in (('e',model.E),('i',model.I)):
        group.fit_tau_ampa=values['ampa_decay_ms_'+suffix]*br.ms
        group.fit_tau_gaba=values['gaba_decay_ms_'+suffix]*br.ms
        group.fit_sensory_jump=values['sensory_event_scale_'+suffix]
    model.I.tau=values['inhibitory_tau_ms']*br.ms
    model.parameter_metadata=values['metadata']


@dataclass
class SynapticNetwork(ChargeNetwork):
    def run_args(self,physical_rates_hz,parameters=None):
        import brian2 as br
        arguments=super().run_args(physical_rates_hz,parameters)
        if parameters is not None:
            values=parameter_vectors(self.config,parameters)
            for suffix,group in (('e',self.E),('i',self.I)):
                arguments[group.fit_tau_ampa]=values['ampa_decay_ms_'+suffix]*br.ms
                arguments[group.fit_tau_gaba]=values['gaba_decay_ms_'+suffix]*br.ms
                arguments[group.fit_sensory_jump]=values['sensory_event_scale_'+suffix]
            arguments[self.I.tau]=values['inhibitory_tau_ms']*br.ms
        return arguments

    def set_parameters(self,parameters):
        super().set_parameters(parameters)
        apply_synaptic(self,parameters)


def build_synaptic_network(config,parameters=None,**kwargs):
    import brian2 as br
    from .synaptic_precision_graph import build_synaptic_graph
    parameters=SynapticCircuit() if parameters is None else parameters
    if not isinstance(parameters,SynapticCircuit):raise TypeError('SynapticCircuit required')
    base=build_synaptic_graph(config,parameters=parameters.core(),**kwargs)
    model=SynapticNetwork(**{f.name:getattr(base,f.name) for f in fields(TunableNetwork)})
    if model.implementation=='dense':
        # Independent explicit synapses receive static physical weights; no
        # population-sum multiplication substitutes for their dense currents.
        for name in ('ampa_ee','nmda_ee'):
            syn=model.objects[name];weights=np.asarray(syn.w[:]).copy();target=np.asarray(syn.j[:])
            weights[target<config.n_choices*config.pool_size]*=parameters.selective_recurrence_scale
            syn.w=weights
        for name in ('nmda_ee','nmda_ei'):
            syn=model.objects[name];syn.w=np.asarray(syn.w[:]).copy()*parameters.nmda_conductance_scale
        model.E.tau=parameters.excitatory_tau_ms*br.ms
    else:
        apply_values(model,parameters)
    apply_amplitude(model,parameters);apply_synaptic(model,parameters)
    return model
