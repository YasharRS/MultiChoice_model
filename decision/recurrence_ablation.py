"""An explicit control, not a lighter replacement for the fitted Wang model.

Zero switches remove every recurrent E->E/E->I AMPA/NMDA and I->E/I->I
GABA contribution. All 2000 neurons, external drives, individual NMDA states,
Euler clock, delays and refractory behavior remain. Latent presynaptic states
can still update but have exactly zero influence on other neurons when off.
Behavioral utility and fair control tuning are not established by this module.
"""
from dataclasses import dataclass,fields
import math
import numpy as np
from .nmda_charge import ExtendedCircuit as ChargeCircuit,ChargeNetwork,apply_amplitude
from .extended import apply_values
from .tunable import TunableNetwork


@dataclass(frozen=True)
class RecurrenceCircuit(ChargeCircuit):
    recurrent_E_switch:float=1.
    recurrent_I_switch:float=1.

    def __post_init__(self):
        super().__post_init__()
        if any(not math.isfinite(v) or v not in (0.,1.) for v in (self.recurrent_E_switch,self.recurrent_I_switch)):
            raise ValueError('Binary recurrent transmission switches, not a reduced nonzero coefficient')

    def to_dict(self):
        value=super().to_dict()
        value.update(recurrence_disabled=self.recurrent_E_switch==0. and self.recurrent_I_switch==0.,
            net_recurrent_E_w_plus=self.w_plus*self.selective_recurrence_scale*self.recurrent_E_switch,
            net_recurrent_E_w_minus=self.w_minus*self.selective_recurrence_scale*self.recurrent_E_switch)
        return value

    @classmethod
    def from_dict(cls,value):
        names={f.name for f in fields(cls)}
        allowed=names|{'w_minus','effective_w_plus','effective_w_minus','recurrence_disabled',
                       'net_recurrent_E_w_plus','net_recurrent_E_w_minus'}
        if set(value)-allowed:raise ValueError('Unknown ablation parameter')
        result=cls(**{f.name:value.get(f.name,f.default) for f in fields(cls)})
        if value!=result.to_dict():raise ValueError('Complete canonical ablation identity required')
        return result


def switches(config,parameters):
    rows=[parameters]*config.batch_size if type(parameters) is RecurrenceCircuit else list(parameters)
    if len(rows)!=config.batch_size or any(type(p) is not RecurrenceCircuit for p in rows):
        raise TypeError('One explicit ablation circuit per independent replica')
    repeat=lambda name,n:np.repeat([getattr(p,name) for p in rows],n).astype(np.float64)
    return dict(Ee=repeat('recurrent_E_switch',config.n_e),Ei=repeat('recurrent_E_switch',config.n_i),
                Ie=repeat('recurrent_I_switch',config.n_e),Ii=repeat('recurrent_I_switch',config.n_i))


def apply_switches(model,parameters):
    value=switches(model.config,parameters)
    model.E.fit_recurrent_E=value['Ee'];model.I.fit_recurrent_E=value['Ei']
    model.E.fit_recurrent_I=value['Ie'];model.I.fit_recurrent_I=value['Ii']


@dataclass
class RecurrenceNetwork(ChargeNetwork):
    def run_args(self,stimulus_rates_hz,parameters=None):
        args=super().run_args(stimulus_rates_hz,parameters)
        if parameters is not None:
            value=switches(self.config,parameters)
            args.update({self.E.fit_recurrent_E:value['Ee'],self.I.fit_recurrent_E:value['Ei'],
                         self.E.fit_recurrent_I:value['Ie'],self.I.fit_recurrent_I:value['Ii']})
        return args

    def set_parameters(self,parameters):
        super().set_parameters(parameters)
        apply_switches(self,parameters)


def build_recurrence_network(config,parameters=None,**kwargs):
    from .recurrence_ablation_graph import build_recurrence_graph
    import brian2 as br
    p=RecurrenceCircuit() if parameters is None else parameters
    if type(p) is not RecurrenceCircuit:raise TypeError('Explicit RecurrenceCircuit required')
    base=build_recurrence_graph(config,parameters=p.core(),**kwargs)
    model=RecurrenceNetwork(**{f.name:getattr(base,f.name) for f in fields(TunableNetwork)})
    if model.implementation=='dense':
        # Independent dense reference: explicit E->E/E->I weights become zero.
        for name in ('ampa_ee','nmda_ee'):
            syn=model.objects[name];weights=np.asarray(syn.w[:]).copy();target=np.asarray(syn.j[:])
            weights[target<config.n_choices*config.pool_size]*=p.selective_recurrence_scale
            syn.w=weights
        for name in ('ampa_ee','ampa_ei','nmda_ee','nmda_ei'):
            syn=model.objects[name];scale=p.recurrent_E_switch
            if name.startswith('nmda_'):scale*=p.nmda_conductance_scale
            syn.w=np.asarray(syn.w[:]).copy()*scale
        model.E.tau=p.excitatory_tau_ms*br.ms;model.parameter_metadata=[p.to_dict()]
    else:apply_values(model,p)
    apply_amplitude(model,p);apply_switches(model,p)
    return model
