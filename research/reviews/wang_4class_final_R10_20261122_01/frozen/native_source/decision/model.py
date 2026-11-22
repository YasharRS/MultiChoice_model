"""Full Wang LIF neurons with exact homogeneous population reductions.

No mean-field approximation is used: every excitatory cell retains its own
nonlinear NMDA rise/decay gates and all cells retain voltage/refractory state.
The supplied script's voltage integrates during refractoriness.  Its malformed
positional Clock argument is deliberately interpreted by its effective Brian2
behaviour: stimulus gating and NMDA updates occur every integration step.

Standalone protocol: bundle.run(); brian2.device.build(run=False); then call
device.run(run_args=bundle.run_args(rates), results_directory=unique_path) for
each condition and bundle.collect().  Every executable launch starts afresh;
the fixed seed gives explicit common random numbers across conditions.
"""

from dataclasses import dataclass
from pathlib import Path
from .config import WangConfig
from .inputs import RateSchedule


def _rate_array(config, rates):
    import numpy as np
    if isinstance(rates, RateSchedule):
        return rates.packed(config)
    if rates is None:
        rates = np.full(config.n_choices, 40.0)
    rates = np.asarray(rates, dtype=np.float64)
    b, k = config.batch_size, config.n_choices
    if rates.shape == (k,):
        rates = np.broadcast_to(rates, (b, k))
    if rates.shape == (1, b * (k + 1)):
        full = rates.reshape(b, k + 1)
        if np.any(full[:, -1] != 0):
            raise ValueError("nonselective stimulus rate must be zero")
        rates = full[:, :k]
    if rates.shape != (b, k):
        raise ValueError(f"stimulus rates must have shape ({k},) or ({b}, {k})")
    if not np.isfinite(rates).all() or np.any(rates < 0):
        raise ValueError("stimulus rates must be finite and nonnegative")
    if np.any(rates * config.dt_ms / 1000.0 > 1):
        raise ValueError("stimulus probability exceeds one event per time step")
    return np.concatenate((rates, np.zeros((b, 1))), axis=1).reshape(1, -1).copy()


@dataclass
class WangNetwork:
    config: WangConfig
    network: object
    E: object
    I: object
    monitors: dict
    stimulus_rates: object
    backend: str
    implementation: str
    schedule: dict
    objects: dict

    def run(self, duration_ms=None, **kwargs):
        import brian2 as br
        duration = self.config.duration_ms if duration_ms is None else duration_ms
        self.network.run(duration * br.ms, **kwargs)
        return self

    def run_args(self, stimulus_rates_hz):
        import numpy as np
        import brian2 as br
        # TimedArray run arguments are dimension-checked by standalone devices.
        # Dimensionless zeros happen to pass Brian's zero exception, masking a
        # missing-unit bug until the next, nonzero stimulus condition.
        values = _rate_array(self.config, stimulus_rates_hz)
        expected = self.stimulus_rates.values.shape
        if values.shape != expected:
            # A timed executable can also run a constant input without changing
            # its compiled array geometry. A one-row executable cannot acquire
            # temporal resolution after compilation.
            if not isinstance(stimulus_rates_hz, RateSchedule) and values.shape[0] == 1 and values.shape[1:] == expected[1:]:
                values = np.broadcast_to(values, expected).copy()
            else:
                raise ValueError(f"Input shape {values.shape} differs from compiled TimedArray shape {expected}; build a new network")
        return {self.stimulus_rates: values * br.Hz}

    def collect(self):
        """Return dt-resolution counts; raster is trial 0 unless states requested."""
        import numpy as np
        import brian2 as br
        c = self.config
        monitor = self.monitors["pool_counts"]
        counts = np.asarray(monitor.count[:], dtype=np.uint32).reshape(
            c.batch_size, c.n_choices, -1)
        def raster(name, excitatory):
            mon = self.monitors[name]
            indices = np.asarray(mon.i[:], dtype=np.int32)
            n = c.n_e if excitatory else c.n_i
            return {"indices": indices, "times_ms": np.asarray(mon.t[:] / br.ms),
                    "trial_ids": indices // n,
                    "pool_ids": np.minimum((indices % n) // c.pool_size, c.n_choices) if excitatory
                    else np.full(indices.shape, -1, dtype=np.int32)}
        return {"time_ms": np.asarray(monitor.t[:] / br.ms), "pool_counts": counts,
                "raster": raster("excitatory_spikes", True),
                "raster_i": raster("inhibitory_spikes", False),
                "metadata": {**c.to_dict(), "backend": self.backend,
                             "implementation": self.implementation,
                             "schedule": self.schedule,
                             "random_policy": "independent replicas; fixed-seed CRN across conditions"}}


def build_network(config, backend="numpy", stimulus_rates_hz=None, replay=None,
                  monitor_state=False, build_directory=None,
                  implementation="population_exact"):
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
                     alpha_NMDA=0.5 * br.kHz, wp=c.w_plus, wm=c.w_minus,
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
    '''
    e_extra = '''
    dspre/dt = -spre/tau_NMDA_decay + alpha_NMDA*xpre*(1-spre) : 1
    dxpre/dt = -xpre/tau_NMDA_rise : 1
    pool_idx : integer (constant)
    selective : integer (constant)
    '''
    if implementation == "population_exact":
        e_extra += '''
        nmda_total : 1 (linked)
        nmda_pool : 1 (linked)
        arrivals_e_total : integer (linked)
        arrivals_e_pool : integer (linked)
        arrivals_i : integer (linked)
        gen = nme*((1-selective)*nmda_total + selective*(wm*nmda_total+(wp-wm)*nmda_pool)) : 1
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
        E.run_regularly("gea += ae*((1-selective)*arrivals_e_total + selective*(wm*arrivals_e_total+(wp-wm)*arrivals_e_pool))\ngi += gie*arrivals_i",
                        when="after_synapses", order=0)
        I.run_regularly("gea += ai*arrivals_e_total\ngi += gii*arrivals_i",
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
            syn = add("gaba_"+label, br.Synapses(I, target, on_pre="gi_post += "+factor,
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
    bg_e = source("background_e", n_e, np.where(local_e < k*p, 2392., 2400.)*br.Hz)
    bg_i = source("background_i", n_i, 2400*br.Hz)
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
    return WangNetwork(c, network, E, I, monitors, rates, backend, implementation, schedule, objects)
