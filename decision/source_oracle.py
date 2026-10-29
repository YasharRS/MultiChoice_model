"""Short deterministic oracle executing the supplied binary script's own graph.

The preserved source is not edited. Only its plotting/trial loop is excluded;
the test horizon, input event generators and initial voltages are controlled.
All original neuron/synapse equations and NetworkOperations execute unchanged.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

REFERENCE_SHA256 = "42be5fc57892f0bf4eff9eea729f91ed4dd6eaaf1b6112a09d07c97c1fdcc1ba"


def run_source_oracle(config, replay, initial_e, initial_i):
    import numpy as np
    import brian2 as br
    import matplotlib
    matplotlib.use("Agg")
    if config.n_choices != 2 or config.batch_size != 1:
        raise ValueError("The literal supplied-script oracle is binary and single-replica")
    path = Path(__file__).parent / "reference" / "wang-2002.py"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != REFERENCE_SHA256:
        raise ValueError("Supplied reference bytes changed")
    tree = ast.parse(data.decode("utf-8"), filename=str(path))
    body = []
    shortened = {"stim_on": config.stim_on_ms, "stim_off": config.stim_off_ms,
                 "runtime": config.duration_ms}
    for node in tree.body:
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and
                isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "store"):
            break
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in shortened:
                node = ast.copy_location(ast.parse(f"{name} = {shortened[name]!r} * ms").body[0], node)
        body.append(node)
    else:
        raise ValueError("Could not locate the supplied script's trial-loop boundary")
    br.set_device("runtime")
    br.prefs.codegen.target = "numpy"
    br.prefs.core.default_float_dtype = np.float64
    br.defaultclock.dt = config.dt_ms * br.ms
    br.seed(config.seed)
    # Four background groups, then two sensory groups, in the literal source.
    descriptors = [("background_e", 0, 240), ("background_e", 240, 480),
                   ("background_e", 480, 1600), ("background_i", 0, 400),
                   ("stimulus_e", 0, 240), ("stimulus_e", 240, 480)]
    calls = []
    original_poisson = br.PoissonGroup
    def replay_group(n, *args, **kwargs):
        index = len(calls)
        if index >= len(descriptors):
            raise ValueError("Unexpected additional reference input group")
        stream, low, high = descriptors[index]
        if int(n) != high-low:
            raise ValueError("Reference external population sizes changed")
        indices, times = replay[stream]
        indices, times = np.asarray(indices), np.asarray(times)
        selected = (indices >= low) & (indices < high)
        calls.append(stream)
        return br.SpikeGeneratorGroup(int(n), indices[selected]-low, times[selected]*br.ms,
                                      name=f"literal_replay_{index}")
    namespace = {"__name__": "wang_supplied_source_oracle"}
    try:
        br.PoissonGroup = replay_group
        exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(path), "exec"), namespace)
    finally:
        br.PoissonGroup = original_poisson
    if len(calls) != 6:
        raise ValueError("Missing reference input populations")
    E, I = namespace["decisionE"], namespace["decisionI"]
    E.V, I.V = np.asarray(initial_e)*br.mV, np.asarray(initial_i)*br.mV
    # Explicitly preserve all background connections omitted from the source's
    # advertised return dictionaries; top-level objects contain those too.
    objects, seen = [], set()
    for value in namespace.values():
        if isinstance(value, br.BrianObject) and not isinstance(value, br.Subgroup) and id(value) not in seen:
            objects.append(value)
            seen.add(id(value))
    e_indices = [q*240+j for q in range(3) for j in range(2)]
    i_indices = [0, 1]
    e_state = br.StateMonitor(E, ("V", "gea", "gi", "gen", "xpre", "spre"),
                              record=e_indices, when="end", name="literal_e_state")
    i_state = br.StateMonitor(I, ("V", "gea", "gi", "gen"),
                              record=i_indices, when="end", name="literal_i_state")
    e_spikes = br.SpikeMonitor(E, name="literal_e_spikes")
    i_spikes = br.SpikeMonitor(I, name="literal_i_spikes")
    network = br.Network(*objects, e_state, i_state, e_spikes, i_spikes)
    network.run(config.duration_ms * br.ms, namespace=namespace)
    ticks = round(config.duration_ms/config.dt_ms)
    counts = np.zeros((1, 2, ticks), dtype=np.uint32)
    indices = np.asarray(e_spikes.i[:], dtype=np.int32)
    spike_ticks = np.rint(np.asarray(e_spikes.t[:]/br.ms)/config.dt_ms).astype(int)
    keep = indices < 480
    np.add.at(counts[0], (indices[keep]//240, spike_ticks[keep]), 1)
    result = dict(pool_times_ms=np.arange(ticks)*config.dt_ms, pool_counts=counts)
    for prefix, spikes, state, records in (("e", e_spikes, e_state, e_indices), ("i", i_spikes, i_state, i_indices)):
        indices = np.asarray(spikes.i[:], dtype=np.int32)
        times = np.asarray(spikes.t[:]/br.ms, dtype=np.float64)
        order = np.lexsort((indices, times))
        result[prefix+"_spike_indices"] = indices[order]
        result[prefix+"_spike_times_ms"] = times[order]
        result[prefix+"_state_indices"] = np.asarray(records, dtype=np.int32)
        result[prefix+"_state_times_ms"] = np.asarray(state.t[:]/br.ms, dtype=np.float64)
        for name in ("V_mV", "gea", "gi", "gen", "xpre", "spre") if prefix == "e" else ("V_mV", "gea", "gi", "gen"):
            value = state.V[:]/br.mV if name == "V_mV" else getattr(state, name)[:]
            result[prefix+"_state_"+name] = np.asarray(value, dtype=np.float64).copy()
    return result
