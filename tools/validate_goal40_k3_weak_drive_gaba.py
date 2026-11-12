"""Prospective local paired weak-drive control on the protected K3 t11 circuit."""
from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.intrinsic_plan import control_evidence
from decision.inputs import RateSchedule
from decision.readout import causal_rates
from decision.synaptic_precision import build_synaptic_network
from tools.cpu_fit_slots import reserve
from tools.validate_goal40_k3_equal_area_gaba import (
    OUT, WORK, POLICY, WangConfig, bind, checked, circuit, protected, read, require, save_new,
)


SCHEMA = "goal40_k3_equal_area_gaba_weak_drive_control_v1"
AXIS_PROOF = OUT / "k3_equal_area_gaba_cpu_01.json"
AXIS_PROOF_SHA = "063252da576f3e5f3eef95855bbc17778e1c88e6c2c43900205a7016fd79a96d"
FACTORS = (1., .9, 1.1)
SMOKE_MS = 200.
MAX_PROJECTED_CPU_WALL_S = 360.
SOURCES = ("background_e", "background_i", "stimulus_e")


def protocol_slots():
    result = []
    for favored, rival, third in permutations(range(3)):
        rates = [0.] * 3
        rates[favored], rates[rival], rates[third] = 44., 42., 34.
        result.append(dict(kind="weak_pair", favored=favored, rival=rival, rates_hz=rates))
    for favored in range(3):
        rates = control_evidence(dict(control="preferred", preferred=favored), 3, 1.)[0]
        result.append(dict(kind="strong_preferred", favored=favored, rival=None, rates_hz=rates.tolist()))
    result.extend((dict(kind="equal", favored=None, rival=None, rates_hz=[40.] * 3),
                   dict(kind="blank", favored=None, rival=None, rates_hz=[0.] * 3)))
    return [dict(slot=i, **record) for i, record in enumerate(result)]


def setup():
    proof_ref = bind(AXIS_PROOF)
    proof = read(AXIS_PROOF)
    require(proof_ref["sha256"] == AXIS_PROOF_SHA and proof["status"] == "verified_technical_CPU_only",
            "Use the exact equal-area t11 technical proof")
    lock, _, archived, report_path, center = protected()
    conf = archived["config"]
    names = WangConfig.__dataclass_fields__
    cfg = replace(WangConfig(**{name: conf[name] for name in names}), batch_size=len(protocol_slots()))
    values = np.zeros((round(cfg.duration_ms / cfg.dt_ms), cfg.batch_size, cfg.n_choices))
    onset, offset = (round(ms / cfg.dt_ms) for ms in (cfg.stim_on_ms, cfg.stim_off_ms))
    values[onset:offset] = np.array([slot["rates_hz"] for slot in protocol_slots()])
    return proof_ref, lock, report_path, center, cfg, RateSchedule(values, cfg.dt_ms)


def register(output):
    proof, lock, report_path, center, cfg, sensory = setup()
    code = [bind(Path(__file__).resolve()), bind(Path(build_synaptic_network.__code__.co_filename).resolve()),
            bind(Path(apply_policy.__code__.co_filename).resolve())]
    return save_new(output, dict(
        schema=SCHEMA, status="sealed_before_weak_drive_measurement", sources=code, axis_proof=proof,
        exact_t11_archived_report=bind(report_path), protected_head_sha256=lock["frozen_head_sha256"],
        native_archived_config_is_20_replicas=True, local_config=cfg.to_dict(), causal_readout=POLICY,
        paired_slots=protocol_slots(), sensory_schedule_sha256=sensory.sha256,
        factor_order=list(FACTORS), parameters=[circuit(center, f).to_dict() for f in FACTORS],
        input_control="Six ordered weak pairs at 44/42/34 Hz with total 120 Hz, followed by the original 40-Hz-total-average strong controls for each pool, one equal 40 Hz per pool and one blank.",
        stream_policy="Same local backend, seed, identical source groups, fixed sensory rates and paired slots in all arms. Initial states and both per-cell and per-tick external counts must hash identically. Local PRNG and compact slot count do not establish CUDA/archive path equality.",
        completion_policy=dict(smoke_ms=SMOKE_MS, max_projected_cpu_wall_seconds=MAX_PROJECTED_CPU_WALL_S,
                               fallback="If projected CPU time exceeds allowance, keep first-center performance smoke without readout and exit."),
        analysis_policy="Describe actual causal choices, omissions and ties with locked readout. Compare weak pair favored/rival/other counts and strong, equal and blank controls to local center on the same streams. Small synthetic support and one seed cannot select a behavioral direction or qualify GPU submission.",
        native_image_paths=0, raw_human_rows_read=False, held_outcomes_read=False, GPU_execution=False))


def hash_arrays(*arrays):
    digest = sha256()
    for array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def start_arm(br, cfg, sensory, center, factor):
    model = build_synaptic_network(cfg, parameters=circuit(center, factor), backend="numpy",
                                   stimulus_rates_hz=sensory)
    initial = hash_arrays(np.asarray(model.E.V[:]), np.asarray(model.I.V[:]))
    monitors = {}
    for label in SOURCES:
        source = model.objects[label]
        monitors[label] = (br.SpikeMonitor(source, record=False),
                           br.PopulationRateMonitor(source))
        model.network.add(*monitors[label])
    return model, initial, monitors


def stream_counts(br, monitors):
    return {label: hash_arrays(np.asarray(count.count[:]), np.asarray(ticks.t[:] / br.ms),
                               np.asarray(ticks.rate[:] / br.Hz))
            for label, (count, ticks) in monitors.items()}


def outcome_brief(raw, cfg):
    values, clock = raw["pool_counts"], raw["time_ms"]
    require(values.shape == (cfg.batch_size, 3, round(cfg.duration_ms / cfg.dt_ms))
            and np.allclose(clock, np.arange(len(clock)) * cfg.dt_ms, rtol=0, atol=1e-8),
            "Local full trajectory geometry changed")
    rates = causal_rates(values, dt_ms=cfg.dt_ms, pool_size=cfg.pool_size, window_ms=50.)
    readout = apply_policy(rates, clock, POLICY, window_ms=1000.)
    mask = (clock >= cfg.stim_on_ms) & (clock < cfg.stim_off_ms)
    results = []
    for row in protocol_slots():
        i = row["slot"]
        choice = int(readout["choice"][i])
        tie, timeout = bool(readout["tie"][i]), bool(readout["timeout"][i])
        require(int(choice >= 0) + int(tie) + int(timeout) == 1, "Disjoint terminal outcomes required")
        results.append(dict(
            **row, choice=choice, tie=tie, timeout=timeout,
            latency_ms=float(readout["neural_latency_ms"][i]) if choice >= 0 else None,
            confidence_gap_hz=float(readout["confidence_rate_gap_hz"][i]) if choice >= 0 else None,
            preferred=choice >= 0 and choice == row["favored"],
            rival_choice=choice >= 0 and choice == row["rival"],
            during_stimulus_peak_hz=rates[i][:, mask].max(axis=-1).tolist()))
    weak = [row for row in results if row["kind"] == "weak_pair"]
    strong = [row for row in results if row["kind"] == "strong_preferred"]
    return dict(rows=results, weak_favored=sum(row["preferred"] for row in weak),
                weak_rival=sum(row["rival_choice"] for row in weak),
                weak_other=sum(row["choice"] >= 0 and not (row["preferred"] or row["rival_choice"]) for row in weak),
                weak_timeouts=sum(row["timeout"] for row in weak), weak_ties=sum(row["tie"] for row in weak),
                strong_correct=sum(row["preferred"] for row in strong))


def simulate(registration, digest, output):
    import brian2 as br

    started, cpu = perf_counter(), process_time()
    ref = bind(registration)
    registered = read(registration)
    require(ref["sha256"] == digest and registered["schema"] == SCHEMA
            and registered["status"] == "sealed_before_weak_drive_measurement"
            and registered["sources"][0] == bind(Path(__file__).resolve()), "Exact source-bound registration required")
    for source in registered["sources"]:
        checked(source)
    proof, lock, archive, center, cfg, sensory = setup()
    require(registered["axis_proof"] == proof and registered["exact_t11_archived_report"] == bind(archive)
            and registered["local_config"] == cfg.to_dict() and registered["paired_slots"] == protocol_slots()
            and registered["sensory_schedule_sha256"] == sensory.sha256
            and registered["parameters"] == [circuit(center, f).to_dict() for f in FACTORS]
            and registered["factor_order"] == list(FACTORS) and registered["causal_readout"] == POLICY,
            "Protected t11 protocol changed")
    arms, snapshots, projected = {}, {}, None
    with reserve(WORK / "cpu_fit_slots", timeout=120):
        for factor in FACTORS:
            begin = perf_counter()
            model, initial, monitors = start_arm(br, cfg, sensory, center, factor)
            if factor == 1.:
                tick = perf_counter()
                model.run(duration_ms=SMOKE_MS)
                smoke_s = perf_counter() - tick
                projected = smoke_s * cfg.duration_ms / SMOKE_MS * len(FACTORS)
                print(f"CPU smoke {smoke_s:.2f}s, projected three arms {projected:.1f}s", flush=True)
                if projected > MAX_PROJECTED_CPU_WALL_S:
                    return save_new(output, dict(
                        schema=SCHEMA, status="cpu_smoke_only", registration=ref,
                        local_config=cfg.to_dict(), smoke_ms=SMOKE_MS, smoke_wall_seconds=smoke_s,
                        projected_three_arms_wall_seconds=projected, exact_full_neuron_count=cfg.n_e + cfg.n_i,
                        pool_counts_sha256=hash_arrays(model.collect()["pool_counts"]),
                        external_stream_counts=stream_counts(br, monitors), readout_scored=False,
                        native_image_paths=0, held_outcomes_read=False, direction_selected=False,
                        elapsed_wall_seconds=perf_counter() - started, process_seconds=process_time() - cpu))
                model.run(duration_ms=cfg.duration_ms - SMOKE_MS)
            else:
                model.run()
            raw = model.collect()
            streams = stream_counts(br, monitors)
            if arms:
                require(arms["1.0"]["initial_voltage_sha256"] == initial
                        and arms["1.0"]["external_stream_counts"] == streams,
                        "Paired local initial or external streams differ")
            arms[str(factor)] = dict(factor=factor, initial_voltage_sha256=initial,
                external_stream_counts=streams, pool_counts_sha256=hash_arrays(raw["pool_counts"]),
                summary=outcome_brief(raw, cfg), simulation_wall_seconds=perf_counter() - begin)
            snapshots[f"pool_counts_{factor:g}"] = raw["pool_counts"].astype(np.uint16)
            snapshots["time_ms"] = raw["time_ms"]
            print(f"Finished f={factor:g}, {arms[str(factor)]['simulation_wall_seconds']:.1f}s", flush=True)
    raw_path = output.with_name(output.stem + "_raw_counts.npz")
    with raw_path.open("xb") as stream:
        np.savez_compressed(stream, **snapshots)
    weak = [row["slot"] for row in protocol_slots() if row["kind"] == "weak_pair"]
    center = arms["1.0"]["summary"]["rows"]
    change = {}
    for factor in (.9, 1.1):
        new = arms[str(factor)]["summary"]["rows"]
        change[str(factor)] = [i for i in weak if (center[i]["choice"], center[i]["tie"], center[i]["timeout"])
                              != (new[i]["choice"], new[i]["tie"], new[i]["timeout"])]
    return save_new(output, dict(
        schema=SCHEMA, status="measured_paired_local_weak_drive_controls", registration=ref,
        local_config=cfg.to_dict(), comparison=arms, changed_weak_slots=change, raw_counts=bind(raw_path),
        projected_three_arms_wall_seconds=projected, complete_arms=len(arms), local_full_neurons_per_replica=2000,
        paired_source_and_initial_summaries_identical=True, direction_selected=False,
        exact_archived_CUDA_replay=False, native_image_paths=0, held_outcomes_read=False, GPU_execution=False,
        elapsed_wall_seconds=perf_counter() - started, process_seconds=process_time() - cpu))


def main():
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    register_cmd, run_cmd = (actions.add_parser(name) for name in ("register", "simulate"))
    for cmd in (register_cmd, run_cmd):
        cmd.add_argument("--output", type=Path, required=True)
    run_cmd.add_argument("--registration", type=Path, required=True)
    run_cmd.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(register(args.output) if args.action == "register"
          else simulate(args.registration, args.sha256, args.output))


if __name__ == "__main__":
    main()
