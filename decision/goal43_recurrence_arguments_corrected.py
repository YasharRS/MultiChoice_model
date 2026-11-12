"""Exact protected t11 synaptic graph with an explicit recurrent ON/OFF arm."""

from dataclasses import fields
from hashlib import sha256
from pathlib import Path

import numpy as np

from .extended import apply_values
from .nmda_charge import apply_amplitude
from .synaptic_precision import SynapticCircuit, SynapticNetwork, apply_synaptic
from .tunable import TunableNetwork


GRAPH_SHA256 = "a951d389441ebc00aba7c6999364b6ec42f4ade922329d2f8906302404c077a3"
EDITS = (
    ("    fit_inhibition : 1 (constant)", "    recurrent_ampa : 1 (constant)\n    fit_inhibition : 1 (constant)"),
    ("gea += ae*((1-selective)*arrivals_e_total + selective*(fit_wm*arrivals_e_total+(fit_wp-fit_wm)*arrivals_e_pool))",
     "gea += recurrent_ampa*(ae*((1-selective)*arrivals_e_total + selective*(fit_wm*arrivals_e_total+(fit_wp-fit_wm)*arrivals_e_pool)))"),
    ("gea += ai*arrivals_e_total", "gea += recurrent_ampa*(ai*arrivals_e_total)"),
)
RECURRENCE_VARIABLES = ("recurrent_ampa", "fit_nmda_conductance", "fit_inhibition")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def switched_source(path):
    original = Path(path).read_bytes()
    require(sha256(original).hexdigest() == GRAPH_SHA256, "Protected t11 graph bytes changed")
    original = original.decode("utf-8-sig")
    modified = original
    for old, new in EDITS:
        require(modified.count(old) == 1, "Protected recurrent graph has unexpected structure")
        modified = modified.replace(old, new)
    restored = modified
    for old, new in reversed(EDITS):
        require(restored.count(new) == 1, "Cannot reverse exact switch edit")
        restored = restored.replace(new, old)
    require(restored == original, "Undeclared recurrence graph edit")
    return modified


def physical_switches(parameters, arm):
    require(type(parameters) is SynapticCircuit and arm in ("ON", "OFF"), "Exact t11 SynapticCircuit and arm required")
    if arm == "OFF":
        return dict.fromkeys(RECURRENCE_VARIABLES, 0.)
    return dict(recurrent_ampa=1., fit_nmda_conductance=parameters.nmda_conductance_scale,
                fit_inhibition=parameters.inhibition_scale)


class SwitchedNetwork(SynapticNetwork):
    def run_arm_args(self, physical_rates, parameters, arm):
        arguments = super().run_args(physical_rates, parameters)
        values = physical_switches(parameters, arm)
        # Brian's VariableView equality is elementwise. Use the exact inherited
        # keys when updating an existing argument, then add only the two new keys.
        for key, value in arguments.items():
            if key.name in ("fit_nmda_conductance", "fit_inhibition"):
                arguments[key] = np.full(np.shape(value), values[key.name], dtype=np.float64)
        for group in (self.E, self.I):
            arguments[group.recurrent_ampa] = np.full(len(group), values["recurrent_ampa"], dtype=np.float64)
        return arguments


def build(config, parameters, **options):
    """Build one exact population graph; use the same compiled graph for ON and OFF."""
    from . import synaptic_precision_graph as retained

    require(options.get("implementation", "population_exact") == "population_exact",
            "Goal43 only supports the validated population graph")
    physical_switches(parameters, "ON")
    path = Path(retained.__file__)
    source = switched_source(path)
    namespace = dict(__name__="decision.goal43_switched_graph", __package__="decision")
    exec(compile(source, str(path), "exec"), namespace)
    base = namespace["build_synaptic_graph"](config, parameters=parameters.core(), **options)
    model = SwitchedNetwork(**{field.name: getattr(base, field.name) for field in fields(TunableNetwork)})
    apply_values(model, parameters)
    apply_amplitude(model, parameters)
    apply_synaptic(model, parameters)
    for group in (model.E, model.I):
        group.recurrent_ampa = 1.
    return model


def expected_external_ampa(config, parameters, tape, snapshot, prefix):
    recorded = snapshot[prefix+"_state_indices"]
    times = snapshot[prefix+"_state_times_ms"]
    jumps = np.zeros((len(recorded), len(times)))
    streams = [("background_"+prefix, 2.1/25 if prefix == "e" else 1.62/20)]
    if prefix == "e":
        streams.append(("stimulus_e", (2.1/25)*parameters.sensory_event_scale))
    for name, size in streams:
        indices, ticks = tape[name]
        keep = np.isin(indices, recorded)
        if name == "stimulus_e":
            keep &= (ticks >= config.stim_on_ms) & (ticks < config.stim_off_ms)
        positions = np.rint(ticks[keep]/config.dt_ms).astype(int)
        by_cell = {value: row for row, value in enumerate(recorded)}
        rows = np.array([by_cell[value] for value in indices[keep]], dtype=int)
        np.add.at(jumps, (rows, positions), size)
    trace = np.zeros_like(jumps)
    trace[:, 0] = jumps[:, 0]
    for tick in range(1, trace.shape[1]):
        trace[:, tick] = trace[:, tick-1]*(1-config.dt_ms/parameters.ampa_decay_ms) + jumps[:, tick]
    return trace


def verify_switch_readback(receipt_path, parameters, arm, expected_sizes):
    import json

    path = Path(receipt_path)
    receipt = json.loads(path.read_text(encoding="utf-8"))
    ref = receipt["readback_payload"]
    payload = path.parent / ref["file_name"]
    require(ref["file_name"] == path.with_suffix(".readback.npz").name
            and payload.stat().st_size == ref["bytes"] and sha256(payload.read_bytes()).hexdigest() == ref["sha256"]
            and receipt["status"] == "device_run_completed_readback_verified"
            and all(row["passed"] for row in receipt["parameter_readback"]), "Actual CUDA parameter readback differs")
    values = physical_switches(parameters, arm)
    checks = {}
    with np.load(payload, allow_pickle=False) as data:
        for name, expected in values.items():
            matches = [data[key] for key in data.files if key.rsplit(".", 1)[-1] == name]
            require(sorted(value.size for value in matches) == sorted(expected_sizes)
                    and all(np.isfinite(value).all() and np.all(value == expected) for value in matches),
                    "Actual recurrent CUDA scale differs: "+name)
            checks[name] = expected
    return checks
