"""Verify the Brian2 recurrence argument repair without CUDA or human data."""

from argparse import ArgumentParser
import ast
from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path
import platform
from unittest.mock import patch

import numpy as np

from behavioral.research.goal43_t11_recurrence_gpu import config
from bridge.schedule import construct_schedule
from decision import goal43_recurrence as original
from decision import goal43_recurrence_arguments_corrected as corrected
from decision.config import WangConfig
from decision.inputs import RateSchedule
from decision.synaptic_precision import SynapticCircuit, SynapticNetwork, parameter_vectors
from decision.tunable import TunableNetwork
from decision.validation import deterministic_replay


ORIGINAL_SHA = "1d2ecf65f4e33b7c945fe40ebc9bd72347f7e17b8f52607934f3dcebce27b603"
CORRECTED_SHA = "341aa427759e93d4c7da31bbac77b7aa81b3138511a085f009be0615968a2ca6"
CIRCUIT = SynapticCircuit(tau_nmda_ms=100.64713821411132, background_scale=0.9996754301786422,
    excitatory_tau_ms=19.486701097488403, nmda_conductance_scale=0.9953058230876922,
    inhibitory_tau_ms=10.026269855499267, gaba_decay_ms=4.886333732604981)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def source_ref(module):
    path = Path(module.__file__).resolve()
    return dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest())


def without_method(path):
    raw = Path(path).read_bytes()
    tree = ast.parse(raw.decode("utf-8-sig"))
    cls, = (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SwitchedNetwork")
    method, = (node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "run_arm_args")
    lines = raw.splitlines(keepends=True)
    return b"".join(lines[:method.lineno-1]+lines[method.end_lineno:])


def verify_source():
    old, new = source_ref(original), source_ref(corrected)
    require(old["sha256"] == ORIGINAL_SHA and new["sha256"] == CORRECTED_SHA
            and without_method(old["path"]) == without_method(new["path"])
            and original.EDITS == corrected.EDITS and original.GRAPH_SHA256 == corrected.GRAPH_SHA256,
            "Corrective module must change only the frozen runtime argument method")
    return old, new


def array_sha(value):
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def expected_vectors(model, arm):
    import brian2 as br

    v = parameter_vectors(model.config, CIRCUIT)
    e, i = model.E.name, model.I.name
    names = {e+".fit_wp": v["wp"], e+".fit_wm": v["wm"], e+".fit_tau_nmda": v["tau_nmda_ms"]*br.ms,
             e+".tau": v["excitatory_tau_ms"]*br.ms, i+".tau": v["inhibitory_tau_ms"]*br.ms}
    for group, suffix in ((model.E, "e"), (model.I, "i")):
        names[group.name+".fit_tau_ampa"] = v["ampa_decay_ms_"+suffix]*br.ms
        names[group.name+".fit_tau_gaba"] = v["gaba_decay_ms_"+suffix]*br.ms
        names[group.name+".fit_sensory_jump"] = v["sensory_event_scale_"+suffix]
        for field, value in corrected.physical_switches(CIRCUIT, arm).items():
            names[group.name+"."+field] = np.full(len(group), value, dtype=np.float64)
        background = model.objects["background_"+suffix]
        if hasattr(background, "rates"):
            names[background.name+".rates"] = v["background_"+suffix+"_hz"]*br.Hz
    return names


def verify_geometry(batch_size):
    import brian2 as br
    from brian2.core.variables import VariableView
    from brian2.devices.cpp_standalone.device import CPPStandaloneDevice
    from brian2.input.timedarray import TimedArray

    require(br.__version__ == "2.10.1", "Exact Brian2 2.10.1 required for argument proof")
    if batch_size == 1:
        cfg = WangConfig(3, batch_size=1, duration_ms=10., stim_on_ms=1., stim_off_ms=9., seed=config().seed)
        tape, _, _ = deterministic_replay(cfg)
        schedule = RateSchedule(np.zeros((100, 1, 3)))
    else:
        require(batch_size == 20, "Only exact B1 fixture and B20 full graph are registered")
        cfg = config()
        tape = None
        rates = np.arange(20*30*3, dtype=np.float64).reshape(20,30,3)/10.
        schedule = RateSchedule(construct_schedule(rates, 1., offset_ms=1050.))
    model = corrected.build(cfg, CIRCUIT, stimulus_rates_hz=schedule, replay=tape, monitor_state=batch_size == 1)
    old_model = original.SwitchedNetwork(**{field.name:getattr(model, field.name) for field in fields(TunableNetwork)})
    errors = {}
    for arm in ("ON", "OFF"):
        try:
            old_model.run_arm_args(schedule, CIRCUIT, arm)
        except ValueError as error:
            require("truth value of an array" in str(error) and "ambiguous" in str(error), "Different old runtime failure")
            errors[arm] = str(error)
    require(set(errors) == {"ON", "OFF"}, "Unmodified runtime argument failure not reproduced")
    reference = SynapticNetwork.run_args(model, schedule, CIRCUIT)
    checker = CPPStandaloneDevice()
    report = {}
    for arm in ("ON", "OFF"):
        args = model.run_arm_args(schedule, CIRCUIT, arm)
        with patch.object(SynapticNetwork, "run_args", side_effect=lambda *_, **__: reference.copy()):
            preserved = model.run_arm_args(schedule, CIRCUIT, arm)
        keys = list(preserved)
        require(len(keys) == len(reference)+2 and all(a is b for a,b in zip(keys[:len(reference)],reference,strict=True))
                and all(key.name == "recurrent_ampa" for key in keys[-2:]), "Argument key identity or order changed")
        expected = expected_vectors(model, arm)
        found = {}
        packed_shape = None
        for key, argument in args.items():
            if isinstance(key, TimedArray):
                name, _, _, array = checker._prepare_timed_array_run_arg(key, argument)
                require(key is model.stimulus_rates and packed_shape is None and array.dtype == np.float64
                        and np.array_equal(array, schedule.packed(cfg)), "Exact official sensory TimedArray bytes differ")
                packed_shape = list(array.shape)
                sensory = dict(name=name, shape=packed_shape, sha256=array_sha(array), sent_to_executable=tape is None)
            else:
                require(isinstance(key, VariableView), "Unexpected runtime argument type")
                name, _, _, array = checker._prepare_variableview_run_arg(key, argument)
                require(name in expected and name not in found and array.dtype == np.float64
                        and np.array_equal(array, np.asarray(expected[name])), "Exact official vector differs: "+name)
                found[name] = dict(shape=list(array.shape), sha256=array_sha(array))
        require(set(found) == set(expected) and packed_shape == ([30000,80] if tape is None else [100,4]),
                "Official vector or TimedArray coverage changed")
        if tape is not None:
            del args[model.stimulus_rates]  # Exact production fixture path uses the explicit event tape.
            require(len(args) == len(found), "Unexpected replay TimedArray argument")
        report[arm] = dict(variable_views=found, sensory_TimedArray=sensory, inherited_key_identity_and_order=True)
    return dict(config=cfg.to_dict(), original_failures=errors, corrected=report, cuda_execution=False, human_access=False)


def main(output):
    import brian2 as br

    old, new = verify_source()
    proof = dict(schema="goal43_t11_recurrence_argument_repair_proof_v1", status="verified_exact_B1_B20_transport",
                 original_source=old, corrected_source=new, proof_source=source_ref(__import__(__name__,fromlist=["_"])),
                 unchanged_circuit_and_numeric_arguments=True, fixed_python_VariableView_dictionary_identity_only=True,
                 brian2=br.__version__, python=platform.python_version(), native_GPU_not_executed=True,
                 human_outcomes_opened=False, cases={f"B{n}":verify_geometry(n) for n in (1,20)})
    with Path(output).open("x", encoding="utf-8") as stream:
        json.dump(proof,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(proof["status"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
