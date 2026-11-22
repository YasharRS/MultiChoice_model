"""Full-size Wang variant with explicit, runtime-selectable intrinsic parameters.

The reference implementation in model.py is preserved. This separate variant
retains its full connectivity, update order, refractory behavior and integration
scheme. Dense fixtures and the original default implementation independently
validate the parameterized population reductions before any human optimization.
"""
from dataclasses import dataclass,asdict
import math
from pathlib import Path
from .config import WangConfig
from .inputs import RateSchedule
from .model import WangNetwork,_rate_array

@dataclass(frozen=True)
class CircuitParameters:
    w_plus: float = 1.6
    inhibition_scale: float = 1.
    tau_nmda_ms: float = 100.
    background_scale: float = 1.

    def __post_init__(self):
        if not all(math.isfinite(v) for v in asdict(self).values()):raise ValueError("Nonfinite circuit parameter")
        if not 1<=self.w_plus<=3 or not .25<=self.inhibition_scale<=2 or not 20<=self.tau_nmda_ms<=300 or not 0<=self.background_scale<=2:
            raise ValueError("Circuit parameters outside the declared physical/safety envelope")

    @property
    def w_minus(self):return 1.-.15*(self.w_plus-1.)/.85

    def to_dict(self):return dict(asdict(self),w_minus=self.w_minus)

    @classmethod
    def from_dict(cls,value):return cls(**{key:value[key] for key in cls.__dataclass_fields__})


def parameter_vectors(config,parameters):
    import numpy as np
    rows=[parameters]*config.batch_size if isinstance(parameters,CircuitParameters) else list(parameters)
    if len(rows)!=config.batch_size or any(not isinstance(p,CircuitParameters) for p in rows):raise ValueError("One validated parameter set per isolated replica required")
    vector=lambda key,n:np.repeat([getattr(p,key) for p in rows],n).astype(np.float64)
    e_rates=np.tile(np.where(np.arange(config.n_e)<config.n_choices*config.pool_size,2392.,2400.),config.batch_size)*vector('background_scale',config.n_e)
    i_rates=2400*vector('background_scale',config.n_i)
    if np.max(e_rates)*config.dt_ms/1000>1 or np.max(i_rates)*config.dt_ms/1000>1:raise ValueError("Background source probability exceeds one event/step")
    return dict(wp=vector('w_plus',config.n_e),wm=vector('w_minus',config.n_e),tau_nmda_ms=vector('tau_nmda_ms',config.n_e),
        inhibition_e=vector('inhibition_scale',config.n_e),inhibition_i=vector('inhibition_scale',config.n_i),
        background_e_hz=e_rates,background_i_hz=i_rates,metadata=[p.to_dict() for p in rows])


@dataclass
class TunableNetwork(WangNetwork):
    parameter_metadata: object = None

    def circuit_run_args(self,parameters):
        import brian2 as br
        if self.implementation!='population_exact':raise ValueError("Dense fixtures require rebuilding for new recurrent weights")
        v=parameter_vectors(self.config,parameters);self.parameter_metadata=v['metadata']
        result={self.E.fit_wp:v['wp'],self.E.fit_wm:v['wm'],self.E.fit_tau_nmda:v['tau_nmda_ms']*br.ms,
                self.E.fit_inhibition:v['inhibition_e'],self.I.fit_inhibition:v['inhibition_i']}
        for key in ('background_e','background_i'):
            obj=self.objects[key]
            if hasattr(obj,'rates'):result[obj.rates]=v[key+'_hz']*br.Hz
        return result

    def run_args(self,stimulus_rates_hz,parameters=None):
        result=super().run_args(stimulus_rates_hz)
        if parameters is not None:result.update(self.circuit_run_args(parameters))
        return result

    def set_parameters(self,parameters):
        """Runtime CPU validation only; standalone uses compiled run arguments."""
        if self.backend!='numpy':raise ValueError("Use run_args for standalone devices")
        v=parameter_vectors(self.config,parameters);self.parameter_metadata=v['metadata']
        self.E.fit_wp=v['wp'];self.E.fit_wm=v['wm']
        import brian2 as br
        self.E.fit_tau_nmda=v['tau_nmda_ms']*br.ms
        self.E.fit_inhibition=v['inhibition_e'];self.I.fit_inhibition=v['inhibition_i']
        for key in ('background_e','background_i'):
            if hasattr(self.objects[key],'rates'):self.objects[key].rates=v[key+'_hz']*br.Hz

    def collect(self):
        value=super().collect();value['metadata']['intrinsic_parameters']=self.parameter_metadata
        return value

def build_tunable_network(config, backend="numpy", stimulus_rates_hz=None, replay=None,
                  monitor_state=False, build_directory=None,
                  implementation="population_exact", parameters=None):
    """Build, but do not run, a K-choice full-spiking circuit.

    ``replay`` maps background_e/background_i/stimulus_e to (indices, times_ms).
    Indices address flattened E or I cells. Missing streams are empty. An
    explicitly supplied ``None`` stream uses its native Poisson input; timed
    validation uses this only for deterministic p=0/1 scheduled sensory pulses.
    ``monitor_state`` may be True for a small
    stratified sample, or {'e': indices, 'i': indices} for validation.
    """
    import numpy as np
    import brian2 as br
    parameters = CircuitParameters() if parameters is None else parameters
    if not isinstance(parameters, CircuitParameters):
        raise TypeError("Expected CircuitParameters")
    if not isinstance(config, WangConfig):
        raise TypeError("config must be WangConfig")
    if implementation not in ("population_exact", "dense"):
        raise ValueError("implementation must be population_exact or dense")
    if implementation == "dense" and config.batch_size != 1:
        raise ValueError("dense reference is restricted to one replica")
    if backend not in ("numpy", "cpp_standalone", "cuda_standalone"):
        raise ValueError("unsupported backend")
    if backend == "cuda_standalone":
        import brian2cuda  # noqa: F401 -- registers the device
    if backend == "numpy":
        br.set_device("runtime")
        br.prefs.codegen.target = "numpy"
    else:
        br.set_device(backend, build_on_run=False,
                      directory=str(Path(build_directory or "wang_build").resolve()))
    br.start_scope()
    br.defaultclock.dt = config.dt_ms * br.ms
    br.prefs.core.default_float_dtype = np.float64
    br.seed(config.seed)
    c = config
    b, k, ne, ni, p = c.batch_size, c.n_choices, c.n_e, c.n_i, c.pool_size
    n_e, n_i = b * ne, b * ni
    local_e = np.arange(n_e) % ne
    trial_e, trial_i = np.arange(n_e) // ne, np.arange(n_i) // ni
    pool_e = np.minimum(local_e // p, k)
    namespace = dict(VrevE=0 * br.mV, VrevI=-70 * br.mV, Vl=-70 * br.mV,
                     Vt=-50 * br.mV, Vr=-55 * br.mV,
                     tau_AMPA=2 * br.ms, tau_GABA=5 * br.ms,
                     tau_NMDA_decay=100 * br.ms, tau_NMDA_rise=2 * br.ms,
                     alpha_NMDA=0.5 * br.kHz, wp=parameters.w_plus, wm=parameters.w_minus,
                     ae=0.05 / 25, ai=0.04 / 20,
                     gie=1.3 / 25, gii=1.0 / 20,
                     nme=0.165 / 25, nmi=0.13 / 20,
                     stim_on=c.stim_on_ms * br.ms, stim_off=c.stim_off_ms * br.ms)
    common = '''
    dV/dt = (-gea*(V-VrevE) - gen*(V-VrevE)/(1+exp(-V/mV*0.062)/3.57) - gi*(V-VrevI) - (V-Vl))/tau : volt
    dgea/dt = -gea/tau_AMPA : 1
    dgi/dt = -gi/tau_GABA : 1
    tau : second (constant)
    trial_idx : integer (constant)
    raster_limit : integer (shared, constant)
    fit_inhibition : 1 (constant)
    '''
    e_extra = '''
    dspre/dt = -spre/fit_tau_nmda + alpha_NMDA*xpre*(1-spre) : 1
    dxpre/dt = -xpre/tau_NMDA_rise : 1
    pool_idx : integer (constant)
    selective : integer (constant)
    fit_wp : 1 (constant)
    fit_wm : 1 (constant)
    fit_tau_nmda : second (constant)
    '''
    if implementation == "population_exact":
        e_extra += '''
        nmda_total : 1 (linked)
        nmda_pool : 1 (linked)
        arrivals_e_total : integer (linked)
        arrivals_e_pool : integer (linked)
        arrivals_i : integer (linked)
        gen = nme*((1-selective)*nmda_total + selective*(fit_wm*nmda_total+(fit_wp-fit_wm)*nmda_pool)) : 1
        '''
        i_extra = '''
        nmda_total : 1 (linked)
        arrivals_e_total : integer (linked)
        arrivals_i : integer (linked)
        gen = nmi*nmda_total : 1
        '''
    else:
        e_extra += "gen : 1\n"
        i_extra = "gen : 1\n"
    raster_events = {} if monitor_state else {
        "raster_spike": "V > Vt and not_refractory and i < raster_limit"}
    E = br.NeuronGroup(n_e, common + e_extra, threshold="V > Vt", reset="V = Vr",
                       refractory=2 * br.ms, method="euler", namespace=namespace,
                       events=dict(raster_events), name="wang_e")
    I = br.NeuronGroup(n_i, common + i_extra, threshold="V > Vt", reset="V = Vr",
                       refractory=1 * br.ms, method="euler", namespace=namespace,
                       events=dict(raster_events), name="wang_i")
    E.tau, I.tau = 20 * br.ms, 10 * br.ms
    E.fit_wp, E.fit_wm = parameters.w_plus, parameters.w_minus
    E.fit_tau_nmda = parameters.tau_nmda_ms * br.ms
    E.fit_inhibition = I.fit_inhibition = parameters.inhibition_scale
    E.trial_idx, I.trial_idx = trial_e, trial_i
    E.raster_limit, I.raster_limit = ne, ni
    if not monitor_state:
        # Evaluate before the normal threshold operation changes refractory flags.
        E.set_event_schedule("raster_spike", when="before_thresholds")
        I.set_event_schedule("raster_spike", when="before_thresholds")
    E.pool_idx, E.selective = trial_e * (k + 1) + pool_e, (local_e < k*p).astype(int)
    E.V, I.V = "Vl + rand()*2*mV", "Vl + rand()*2*mV"
    objects = {"E": E, "I": I}
    def add(name, obj):
        objects[name] = obj
        return obj
    selfnmda = add("self_nmda", br.Synapses(E, E, on_pre="xpre_post += 1",
                                           delay=0.5*br.ms, name="wang_selfnmda*"))
    selfnmda.connect(j="i")
    if implementation == "population_exact":
        total = add("e_total", br.NeuronGroup(b, "nmda : 1\narrivals : integer", name="wang_etotal*"))
        pools = add("e_pools", br.NeuronGroup(b*(k+1), "nmda : 1\narrivals : integer", name="wang_epools*"))
        inhibitory = add("i_total", br.NeuronGroup(b, "arrivals : integer", name="wang_itotal*"))
        for label, helper, indices in (("total", total, trial_e),
                                        ("pool", pools, trial_e*(k+1)+pool_e)):
            syn = add("nmda_"+label, br.Synapses(E, helper,
                      "nmda_post = spre_pre : 1 (summed)", name="wang_nmdasum*"))
            syn.connect(i=np.arange(n_e), j=indices)
            # Sum old gates before the E state update, as the source start operation did.
            syn.summed_updaters["nmda_post"].when = "groups"
            syn.summed_updaters["nmda_post"].order = -2
            arrival = add("arrival_"+label, br.Synapses(E, helper,
                          on_pre="arrivals_post += 1", delay=0.5*br.ms,
                          name="wang_earrival*"))
            arrival.connect(i=np.arange(n_e), j=indices)
        ia = add("arrival_i", br.Synapses(I, inhibitory, on_pre="arrivals_post += 1",
                                         delay=0.5*br.ms, name="wang_iarrival*"))
        ia.connect(i=np.arange(n_i), j=trial_i)
        for helper in (total, pools, inhibitory):
            helper.run_regularly("arrivals = 0", when="before_synapses", order=-10)
        # Explicit immutable index arrays also allow StateMonitor/Subgroup to
        # resolve nested references to the linked gen subexpression.
        E.nmda_total = br.linked_var(total, "nmda", index=trial_e)
        E.nmda_pool = br.linked_var(pools, "nmda", index=trial_e*(k+1)+pool_e)
        E.arrivals_e_total = br.linked_var(total, "arrivals", index=trial_e)
        E.arrivals_e_pool = br.linked_var(pools, "arrivals", index=trial_e*(k+1)+pool_e)
        E.arrivals_i = br.linked_var(inhibitory, "arrivals", index=trial_e)
        I.nmda_total = br.linked_var(total, "nmda", index=trial_i)
        I.arrivals_e_total = br.linked_var(total, "arrivals", index=trial_i)
        I.arrivals_i = br.linked_var(inhibitory, "arrivals", index=trial_i)
        E.run_regularly("gea += ae*((1-selective)*arrivals_e_total + selective*(fit_wm*arrivals_e_total+(fit_wp-fit_wm)*arrivals_e_pool))\ngi += gie*fit_inhibition*arrivals_i",
                        when="after_synapses", order=0)
        I.run_regularly("gea += ai*arrivals_e_total\ngi += gii*fit_inhibition*arrivals_i",
                        when="after_synapses", order=0)
    else:
        weight = "int(j >= nsel) + int(j < nsel)*(wm + (wp-wm)*int(i//poolsize == j//poolsize))"
        dense_namespace = {**namespace, "nsel": k*p, "poolsize": p}
        for label, target, factor in (("ee", E, "ae"), ("ei", I, "ai")):
            expr = factor+"*("+weight+")" if target is E else factor
            syn = add("ampa_"+label, br.Synapses(E, target, "w : 1", on_pre="gea_post += w",
                      delay=0.5*br.ms, namespace=dense_namespace, name="wang_denseampa*"))
            syn.connect()
            syn.w = expr
            nmda = add("nmda_"+label, br.Synapses(E, target,
                       "w : 1\ngen_post = w*spre_pre : 1 (summed)",
                       namespace=dense_namespace, name="wang_densenmda*"))
            nmda.connect()
            nmda.w = "nme*("+weight+")" if target is E else "nmi"
            nmda.summed_updaters["gen_post"].when = "groups"
            nmda.summed_updaters["gen_post"].order = -2
        for label, target, factor in (("ie", E, "gie"), ("ii", I, "gii")):
            syn = add("gaba_"+label, br.Synapses(I, target, on_pre="gi_post += "+factor+"*fit_inhibition_post",
                      delay=0.5*br.ms, namespace=namespace, name="wang_densegaba*"))
            syn.connect()
    # TimedArray dimensions stay fixed across executable launches.
    rate_dt_ms = stimulus_rates_hz.dt_ms if isinstance(stimulus_rates_hz, RateSchedule) else c.duration_ms
    rates = br.TimedArray(_rate_array(c, stimulus_rates_hz)*br.Hz,
                         dt=rate_dt_ms*br.ms, name="wang_stimulus_rates")
    input_namespace = {"stimulus_rates": rates, "NE": ne, "NP": p, "K": k}
    replay = None if replay is None else dict(replay)
    if replay is not None and set(replay) - {"background_e", "background_i", "stimulus_e"}:
        raise ValueError("unknown replay stream")
    def source(label, n, native_rates):
        if replay is None or (label in replay and replay[label] is None):
            obj = br.PoissonGroup(n, rates=native_rates, namespace=input_namespace,
                                  name="wang_input_"+label)
        else:
            indices, times = replay.get(label, ([], []))
            indices, times = np.asarray(indices, dtype=np.int32), np.asarray(times, dtype=float)
            if indices.ndim != 1 or times.shape != indices.shape:
                raise ValueError("replay indices/times must be equal one-dimensional arrays")
            if np.any(indices < 0) or np.any(indices >= n) or not np.isfinite(times).all() or np.any(times < 0):
                raise ValueError("invalid replay indices or times")
            if label == "stimulus_e" and np.any(indices % ne >= k*p):
                raise ValueError("stimulus replay cannot address nonselective cells")
            obj = br.SpikeGeneratorGroup(n, indices, times*br.ms, name="wang_replay_"+label)
        return add(label, obj)
    bg_e = source("background_e", n_e, np.where(local_e < k*p, 2392., 2400.)*parameters.background_scale*br.Hz)
    bg_i = source("background_i", n_i, 2400*parameters.background_scale*br.Hz)
    stim = source("stimulus_e", n_e, "stimulus_rates(t, (i//NE)*(K+1) + int(clip((i%NE)//NP, 0, K)))")
    for label, src, target, expression in (
        ("background_e", bg_e, E, "gea_post += 2.1/25"),
        ("background_i", bg_i, I, "gea_post += 1.62/20"),
        ("stimulus_e", stim, E, "gea_post += (2.1/25)*int(t >= stim_on)*int(t < stim_off)")):
        syn = add(label+"_connection", br.Synapses(src, target, on_pre=expression,
                  namespace=namespace, name="wang_external*"))
        syn.connect(j="i")
    # Undelayed monitoring counts actual emitted spikes, never recurrent arrivals.
    counts = add("pool_count_group", br.NeuronGroup(b*k, "count : integer", name="wang_counts*"))
    counts.run_regularly("count = 0", when="before_synapses", order=-10)
    counter = add("pool_counter", br.Synapses(E, counts, on_pre="count_post += 1", name="wang_countsyn*"))
    indices = np.flatnonzero(local_e < k*p)
    counter.connect(i=indices, j=trial_e[indices]*k+pool_e[indices])
    monitors = {"pool_counts": br.StateMonitor(counts, "count", record=True,
                     when="after_synapses", order=50, name="wang_countmonitor*"),
                "excitatory_spikes": (br.SpikeMonitor(E, name="wang_espikes*") if monitor_state else
                    br.EventMonitor(E, "raster_spike", name="wang_espikes*")),
                "inhibitory_spikes": (br.SpikeMonitor(I, name="wang_ispikes*") if monitor_state else
                    br.EventMonitor(I, "raster_spike", name="wang_ispikes*"))}
    if monitor_state:
        if isinstance(monitor_state, dict):
            e_record, i_record = monitor_state.get("e", []), monitor_state.get("i", [])
        else:
            e_record = [t*ne+q*p+j for t in range(b) for q in range(k+1) for j in range(2)]
            i_record = [t*ni+j for t in range(b) for j in range(2)]
        monitors["excitatory_state"] = br.StateMonitor(E, ("V", "gea", "gi", "gen", "xpre", "spre"),
                record=e_record, when="end", name="wang_estate*")
        monitors["inhibitory_state"] = br.StateMonitor(I, ("V", "gea", "gi", "gen"),
                record=i_record, when="end", name="wang_istate*")
    network = br.Network(*objects.values(), *monitors.values())
    schedule = {"nmda_sum": "groups, order=-2: previous-step individual gates",
                "voltage": "groups, Euler; integrates during refractory",
                "spikes": "thresholds", "arrival_clear": "before_synapses, order=-10",
                "delayed_arrivals": "synapses, recurrent/self-NMDA delay 0.5 ms",
                "broadcast": "after_synapses, order=0",
                "monitor_counts": "after_synapses, order=50", "reset": "resets",
                "external_stimulus_delay_ms": 0.0}
    return TunableNetwork(c, network, E, I, monitors, rates, backend, implementation, schedule, objects, [parameters.to_dict()]*b)
