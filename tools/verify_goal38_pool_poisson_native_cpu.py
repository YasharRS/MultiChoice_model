"""Verify the K3 pool-common event gate in the full Brian2 CPU graph."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile

import brian2 as br
import numpy as np

from behavioral.research.descriptive_native_contract import physical_parameters
from decision.config import WangConfig
from decision.goal38_pool_common_sensory import FORCE_EVENT, FORCE_QUIET, attach_modes, mode_table
from decision.inputs import RateSchedule
from decision.synaptic_precision import build_synaptic_network
from decision.validation import _snapshot
from tools.audit_goal38_k3_same_time_rivals import OUTPUT, ROOT, WORK, archive, checked, need, publish
from tools.kaggle_parallel_vision import now


CONFIG = WangConfig(3, batch_size=2, duration_ms=50., stim_on_ms=5., stim_off_ms=45., seed=2026110201)
QUIET_TICK, EVENT_TICK = 126, 127
TARGET_POOL = 1
RHO = 1 / (CONFIG.pool_size - 1)
INPUTS = {
    "protected_circuit": (WORK / "kaggle_parallel_vision/goal38-oracle-k3-20261111t063724z/source.zip",
                          "0ead57e600ebd90b8eeb3eccbd504bdca9dab602519bac667345c8de97d66015"),
    "archived_variability": (OUTPUT / "K3_t11_archived_repeat_disagreement_01.json",
                             "c21288a1a98a77a5bd04d38a1d1fb0cf30ac940b3615cdc28aabe95344a5f1ff"),
    "offline_moments": (OUTPUT / "K3_pool_poisson_fixture_01.json",
                        "8b1dd358e36370b9df4a09d07eafad2a4abd1d415d6608ccbdb2bf5e2af361e5"),
}
SOURCES = ("background_e", "background_i", "stimulus_e")


def schedule():
    values = np.zeros((500, 2, 3), dtype=np.float64)
    values[50:250] = [[320., 640., 0.], [40., 160., 480.]]
    values[250:450] = [[160., 320., 0.], [640., 40., 320.]]
    return RateSchedule(values, dt_ms=CONFIG.dt_ms)


def registration():
    inputs = {name: dict(path=str(path.resolve()), sha256=digest) for name, (path, digest) in INPUTS.items()}
    for ref in inputs.values():
        checked(ref)
    sources = ["decision/" + filename for filename in (
        "goal38_pool_common_sensory.py", "synaptic_precision_graph.py", "synaptic_precision.py",
        "config.py", "inputs.py", "validation.py")]
    return dict(
        schema="goal38_K3_pool_common_native_cpu_registration_v1", inputs=inputs,
        sources=[archive.bind(path) for path in [Path(__file__), *(ROOT / name for name in sources)]],
        config=CONFIG.to_dict(), schedule_sha256=schedule().sha256, rho="1/239",
        forced_ticks={"replica": 0, "pool": TARGET_POOL, "quiet": QUIET_TICK, "event": EVENT_TICK},
        scope="Synthetic CPU-only full-circuit transport and exact pairing. No human outcomes or behavioral paths.",
        gates=["Exact unwrapped and zero-mode sources, clocks, counts, rasters and sampled states.",
               "Exact background and non-target sensory events; forced 240-cell volley and forced quiet.",
               "Exact unaffected replica states and rasters; altered target excitatory AMPA conductance.",
               "Reproducible active candidate mode table with zero sensory events at zero rate."],
    )


def protected_physical(ref):
    with ZipFile(checked(ref)) as bundle:
        plan = json.loads(bundle.read("oracle_input/plan.json"))
    scope = plan["scope"]
    need(scope["task"] == "3class" and scope["full_neurons_per_replica"] == 2000
         and scope["dt_ms"] == CONFIG.dt_ms and scope["neural_seed"] == CONFIG.seed,
         "Expected the protected K3 t11 circuit and seed")
    return physical_parameters({"task": "3class", "batches": [{"setting": scope["original_parent_setting"]}]})


def run_case(physical, rates, modes):
    original_linked_var = br.linked_var

    def linked_var(*args, index=None, **kwargs):
        if sys.platform == "win32" and isinstance(index, np.ndarray) and index.dtype.kind in "iu":
            # NumPy can reuse intc storage with copy=False although Brian's
            # Windows dtype check rejects that scalar type.
            native_index = index.astype(int, copy=True)
            need(np.issubdtype(native_index.dtype, int) and np.array_equal(index, native_index),
                 "Brian Windows index adapter must preserve values")
            index = native_index
        return original_linked_var(*args, index=index, **kwargs)

    with patch.object(br, "linked_var", linked_var):
        model = build_synaptic_network(CONFIG, parameters=physical, backend="numpy",
                                       stimulus_rates_hz=rates, monitor_state=True)
    if modes is not None:
        attach_modes(model, rates, modes)
    monitors = {name: br.SpikeMonitor(model.objects[name], name=f"fixture_{name}") for name in SOURCES}
    model.network.add(*monitors.values())
    model.run()
    inputs = {name: (np.asarray(mon.i[:], dtype=np.int32).copy(),
                     np.asarray(mon.t[:] / br.ms, dtype=np.float64).copy()) for name, mon in monitors.items()}
    return inputs, _snapshot(model)


def identical(left, right):
    return all(np.array_equal(a, b) for a, b in zip(left, right, strict=True))


def replica_snapshot(snapshot, replica):
    selected = dict(snapshot, pool_counts=snapshot["pool_counts"][replica])
    for group, size in (("e", CONFIG.n_e), ("i", CONFIG.n_i)):
        spikes = snapshot[f"{group}_spike_indices"] // size == replica
        states = snapshot[f"{group}_state_indices"] // size == replica
        for key, value in snapshot.items():
            if key.startswith(f"{group}_spike_"):
                selected[key] = value[spikes]
            elif key.startswith(f"{group}_state_") and not key.endswith("_times_ms"):
                selected[key] = value[states]
    return selected


def targeted(stream):
    indices, time_ms = stream
    ticks = np.rint(time_ms / CONFIG.dt_ms).astype(np.int64)
    need(np.allclose(ticks * CONFIG.dt_ms, time_ms, rtol=0, atol=1e-10),
         "Source events left the integration clock")
    pool = (indices >= TARGET_POOL * CONFIG.pool_size) & (indices < (TARGET_POOL + 1) * CONFIG.pool_size)
    return pool & (ticks == QUIET_TICK), pool & (ticks == EVENT_TICK)


def compare(physical, rates):
    reference, reference_state = run_case(physical, rates, None)
    zero_modes = mode_table(CONFIG, rates, 0.)
    zero, zero_state = run_case(physical, rates, zero_modes)
    need(reference_state.keys() == zero_state.keys() and
         all(identical(reference[name], zero[name]) for name in SOURCES) and
         all(np.array_equal(value, zero_state[name]) for name, value in reference_state.items()),
         "Zero switch did not reproduce all native CPU streams, clocks and states exactly")
    modes = zero_modes.copy()
    modes[QUIET_TICK, TARGET_POOL] = FORCE_QUIET
    modes[EVENT_TICK, TARGET_POOL] = FORCE_EVENT
    active, active_state = run_case(physical, rates, modes)
    for name in ("background_e", "background_i"):
        need(identical(reference[name], active[name]), f"Intervention changed {name}")
    base_stimulus, stim = reference["stimulus_e"], active["stimulus_e"]
    base_quiet, base_event = targeted(base_stimulus)
    quiet, event = targeted(stim)
    need(base_quiet.any() and not quiet.any()
         and np.array_equal(stim[0][event], np.arange(240, 480)), "Forced sensory ticks failed")
    need(identical((v[~(base_quiet | base_event)] for v in base_stimulus),
                   (v[~(quiet | event)] for v in stim)), "Intervention changed non-target sensory events")
    unchanged, retained = (replica_snapshot(value, 1) for value in (reference_state, active_state))
    need(all(np.array_equal(value, retained[name]) for name, value in unchanged.items()),
         "Intervention reached the independent replica")
    cells = active_state["e_state_indices"] // CONFIG.pool_size == TARGET_POOL
    delta = active_state["e_state_gea"][cells] - reference_state["e_state_gea"][cells]
    need(cells.any() and np.any(delta[:, EVENT_TICK] > 0), "The target sensory event did not enter the circuit")
    candidate = mode_table(CONFIG, rates, RHO)
    candidate_codes = candidate.reshape(500, 2, 4)
    need(np.array_equal(candidate, mode_table(CONFIG, rates, RHO))
         and np.any(candidate != 0)
         and not np.any((candidate_codes[:, :, :-1] == FORCE_EVENT) & (rates.rates_hz == 0.)),
         "Active candidate schedule failed reproducibility or zero-input checks")
    return dict(zero_mode_exact=True, non_target_input_exact=True, unaffected_replica_exact=True,
                reference_target_quiet_tick_events=int(base_quiet.sum()),
                reference_target_event_tick_events=int(base_event.sum()),
                forced_quiet_tick_events=int(quiet.sum()), forced_volley_events=int(event.sum()),
                target_amplitude_change_at_event=float(delta[:, EVENT_TICK].max()),
                active_table_sha256=sha256(candidate.astype("<f8", copy=False).tobytes()).hexdigest(),
                active_table_switches=int(np.count_nonzero(candidate)),
                active_table_volleys=int(np.count_nonzero(candidate == FORCE_EVENT)),
                verified_source_event_counts={name: int(len(reference[name][0])) for name in SOURCES},
                compared_state_fields=sorted(reference_state))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--registration-sha256")
    args = parser.parse_args()
    cpu, start = time.process_time(), time.perf_counter()
    spec = registration()
    if args.registration is None:
        need(args.registration_sha256 is None, "Hash requires a registration")
        print(json.dumps(publish(args.output, dict(spec, registered_at=now()))))
        return
    ref = dict(path=str(args.registration.resolve()), sha256=args.registration_sha256)
    sealed = archive.read(checked(ref))
    need(sealed.pop("registered_at") and sealed == spec, "Sealed CPU fixture specification changed")
    need(not args.output.exists() and br.__version__ == "2.10.1", "Expected a fresh fixture on Brian2 2.10.1")
    result = dict(schema="goal38_K3_pool_common_native_cpu_v1", registration=ref, brian2=br.__version__,
                  numpy=np.__version__, native_gpu_paths=0, human_outcomes_read=False)
    try:
        result["measurements"] = compare(protected_physical(spec["inputs"]["protected_circuit"]), schedule())
        result["status"] = "verified_full_circuit_cpu_fixture"
    except Exception as error:
        result.update(status="failed_cpu_fixture", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        result.update(recorded_at=now(), process_seconds=time.process_time() - cpu,
                      wall_seconds=time.perf_counter() - start)
        print(json.dumps(publish(args.output, result)))


if __name__ == "__main__":
    main()
