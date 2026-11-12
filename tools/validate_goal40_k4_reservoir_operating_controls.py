"""Run the locked K4 reservoir operating controls with full local CPU circuits."""

from argparse import ArgumentParser
from hashlib import sha256
import gc
import json
import os
from pathlib import Path
from time import monotonic, process_time

for thread_env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[thread_env] = "1"

import numpy as np

from behavioral.research.case_locked_readout import apply_policy, validate_policy
from behavioral.research.control_eligibility import preferred_response
from decision.config import WangConfig
from decision.goal40_reciprocal_nmda_cuda import control_schedules
from decision.inputs import RateSchedule
from decision.readout import causal_rates
from decision.recurrence_ablation import build_recurrence_network
from tools.cpu_fit_slots import reserve
from tools.validate_goal40_k4_nmda_reservoir_algebra import OUT, ROOT, w0_identity


SCHEMA = "goal40_K4_reservoir_local_operating_controls_v1"
CONFIG = WangConfig(4, batch_size=20, seed=2026110201, stim_on_ms=50., stim_off_ms=1050.)
POLICY = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0.,
              dwell_ms=50., gate_fraction=0.)
ARMS = ("protected", "reservoir")
FRACTION = .25
PAIR = (2, 3)
CASES = ("background", "rotating", "weak_pair")
WATCHDOG_SECONDS = 2100.
ALGEBRA = OUT / "k4_nmda_reservoir_algebra_01.json"
ALGEBRA_SHA = "a3b6daad97376c4b3c170109796c6952eb90e72671a7b969a0a245e0723f8ae3"
GRAPH = ROOT / "decision/goal40_nmda_reservoir.py"
FIXTURE = OUT / "k4_nmda_reservoir_cpu_01/report.json"
FIXTURE_SHA = "c5034bb6ba43e5a4eee8a0736aea0084731efc781b06daaeaaba51538c1b1fae"
STREAMS = ("background_e", "background_i", "stimulus_e")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def binding(path):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest())


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def schedules():
    programs, preferred = control_schedules(CONFIG)
    weak = np.zeros_like(programs["background"].rates_hz)
    labels = np.asarray([-1, 2, 3, 2, 3] * 4)
    levels = np.tile([38., 38., 42., 42.], (CONFIG.batch_size, 1))
    for slot, label in enumerate(labels):
        if label >= 0:
            levels[slot, label] = 44.
            levels[slot, 5 - label] = 40.
    onset, end = (round(x / CONFIG.dt_ms) for x in (CONFIG.stim_on_ms, CONFIG.stim_off_ms))
    weak[onset:end] = levels
    require(np.all(levels.sum(axis=1) == 160.) and not weak[:onset].any() and not weak[end:].any(),
            "Weak control schedule failed exact total-rate or clock check")
    programs["weak_pair"] = RateSchedule(weak)
    return programs, dict(rotating=preferred, weak_pair=labels)


def registration():
    refs, archived_cfg, _, policy = w0_identity()
    require(archived_cfg == CONFIG and policy == POLICY, "Archived W0 configuration or readout changed")
    validate_policy(POLICY)
    programs, labels = schedules()
    algebra = binding(ALGEBRA)
    require(algebra["sha256"] == ALGEBRA_SHA and read(ALGEBRA)["status"] == "verified_algebra_only",
            "Exact reservoir algebra proof required")
    proof = binding(FIXTURE)
    require(proof["sha256"] == FIXTURE_SHA and read(FIXTURE)["status"] == "verified_CPU_fixture",
            "Exact passed reservoir CPU fixture required")
    return dict(
        schema=SCHEMA, status="locked_before_local_operating_controls", cpu_fixture=proof,
        source=binding(__file__), graph=binding(GRAPH), archived_W0=refs, reservoir_algebra=algebra,
        config=CONFIG.to_dict(), decision_readout=POLICY, arm_order=list(ARMS), case_order=list(CASES),
        pair=list(PAIR), mechanical_fraction=FRACTION, schedule_sha256={key: v.sha256 for key, v in programs.items()},
        preferred_slots={key: values.tolist() for key, values in labels.items()},
        background_rule="At most 1 of 20 non-timeouts in each arm.",
        strong_rule="Original nominal 40 Hz and .256 coherence, same rotating 20 slots, same preferred_response gate.",
        weak_rule="Use weak preferred 44 Hz, companion 40 Hz and each distractor 38 Hz. Equal pair uses 42/42/38/38 Hz. "
                  "Report choices and rejects, and both directional median companion peaks while drive is on. "
                  "Report companion crossings of the original 20 Hz threshold as physiological diagnostics.",
        random_policy="Use the same native CPU seed per condition, slot ordering and graph construction. "
                      "Compare initial voltages and complete per-source per-neuron input spike counts between arms. "
                      "Do not infer CUDA stochastic or byte parity from a CPU control.",
        scope="Synthetic operating controls at one mechanical point. Zero native image paths and zero human or held outcome reads.",
        maximum_wall_seconds=WATCHDOG_SECONDS, nonempty_weak_metrics_do_not_qualify_behavioral_fit=True)


def save_registration(path):
    require(path.resolve().parent == OUT.resolve(), "Use a fresh lock in the Goal40 work directory")
    write(path, registration())
    return binding(path)


def summarize(case, labels, raw):
    counts, clock = raw["pool_counts"], raw["time_ms"]
    require(counts.shape == (CONFIG.batch_size, 4, 30000) and clock.shape == (30000,),
            "Incomplete full-circuit native CPU bank")
    rates = causal_rates(counts, dt_ms=CONFIG.dt_ms, pool_size=CONFIG.pool_size)
    result = apply_policy(rates, clock, POLICY, window_ms=CONFIG.stim_off_ms - CONFIG.stim_on_ms)
    summary = dict(choices=result["choice"].tolist(), ties=int(result["tie"].sum()),
                   timeouts=int(result["timeout"].sum()))
    if case == "background":
        summary["crossings"] = int((~result["timeout"]).sum())
        summary["eligible"] = summary["crossings"] <= 1
        return summary
    preferred = labels[case]
    items = [dict(control="equal") if c < 0 else dict(control="preferred", preferred=int(c)) for c in preferred]
    if case == "rotating":
        summary["preferred"] = preferred_response(items, result["choice"], CONFIG.n_choices)
        summary["eligible"] = bool(summary["preferred"]["eligible"])
    during = (clock >= CONFIG.stim_on_ms) & (clock < CONFIG.stim_off_ms)
    summary["focal_by_preferred_slot"] = {}
    for lead in PAIR:
        idx = np.flatnonzero(preferred == lead)
        other = 5 - lead
        target_peak = rates[idx, lead][:, during].max(axis=1)
        companion_peak = rates[idx, other][:, during].max(axis=1)
        summary["focal_by_preferred_slot"][str(lead)] = dict(
            slots=idx.tolist(), target_peak_hz=target_peak.tolist(), companion_peak_hz=companion_peak.tolist(),
            median_companion_peak_hz=float(np.median(companion_peak)),
            companion_slots_above_20hz=int((companion_peak > POLICY["threshold_hz"]).sum()),
            correct=int((result["choice"][idx] == lead).sum()),
            companion_wins=int((result["choice"][idx] == other).sum()),
            timeouts=int(result["timeout"][idx].sum()))
    return summary


def simulate(builder, case, schedule, labels, emit, deadline):
    import brian2 as br
    from decision.runner import _array_payload

    model = builder(CONFIG, stimulus_rates_hz=schedule)
    initial_e = np.asarray(model.E.V[:] / br.mV)
    initial_i = np.asarray(model.I.V[:] / br.mV)
    input_monitors = {name: br.SpikeMonitor(model.objects[name], record=False, name="sealed_input_" + name)
                      for name in STREAMS}
    model.network.add(*input_monitors.values())

    def progress(elapsed, completed, start, duration):
        emit("integrating", simulation_completed=float(completed),
             brian_elapsed_seconds=float(elapsed / br.second))
        if monotonic() > deadline:
            raise TimeoutError("K4 local CPU operating-control watchdog")

    model.run(report=progress, report_period=12 * br.second)
    raw = model.collect()
    summary = summarize(case, labels, raw)
    counts = {f"input_{name}_counts": np.asarray(monitor.count[:]).copy()
              for name, monitor in input_monitors.items()}
    payload = dict(**_array_payload(raw), initial_e_mV=initial_e, initial_i_mV=initial_i, **counts)
    del model, input_monitors
    gc.collect()
    return payload, summary


def compare(records):
    protected, candidate = (records[arm] for arm in ARMS)
    strong = {arm: all(records[arm][key]["eligible"] for key in CASES[:2]) for arm in ARMS}
    focal = {str(i): candidate["rotating"]["focal_by_preferred_slot"][str(i)]["correct"] >=
             protected["rotating"]["focal_by_preferred_slot"][str(i)]["correct"] for i in PAIR}
    weak = {str(i): candidate["weak_pair"]["focal_by_preferred_slot"][str(i)]["median_companion_peak_hz"] -
            protected["weak_pair"]["focal_by_preferred_slot"][str(i)]["median_companion_peak_hz"] for i in PAIR}
    return dict(original_operating_gate=strong, nonworse_focal_preferred_correct=focal,
                weak_companion_median_peak_change_hz=weak,
                weak_timeout_change=candidate["weak_pair"]["timeouts"] - protected["weak_pair"]["timeouts"],
                weak_tie_change=candidate["weak_pair"]["ties"] - protected["weak_pair"]["ties"],
                candidate_passes_nominal_and_preserves_focal_correct=bool(all(strong.values()) and all(focal.values())))


def run(lock, digest, output):
    import brian2 as br
    from decision.goal40_nmda_reservoir import build_reservoir_network

    lock_ref = binding(lock)
    require(lock_ref["sha256"] == digest and read(lock) == registration(),
            "Use the exact prospective operating-control registration")
    require(br.__version__ == "2.10.1" and output.resolve().parent == OUT.resolve(),
            "Expected pinned local Brian2 runtime and fresh Goal40 output")
    output.mkdir(exist_ok=False)
    log = output / "progress.jsonl"
    programs, labels = schedules()
    started, cpu = monotonic(), process_time()
    deadline = started + WATCHDOG_SECONDS
    records, files = {arm: {} for arm in ARMS}, {}
    report = dict(schema=SCHEMA, registration=lock_ref, backend="numpy", completed=False,
                  python_brian_version=br.__version__, pid=os.getpid(), native_image_paths=0, human_rows=0,
                  held_outcomes_read=False, cuda_run=False, files=files, arms=records)
    builders = (build_recurrence_network, lambda config, **kw: build_reservoir_network(
        config, pair=PAIR, pair_fraction=FRACTION, **kw))

    def emit(status, **more):
        event = dict(status=status, pid=os.getpid(), wall_seconds=monotonic() - started, **more)
        with log.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
        print(json.dumps(event, allow_nan=False), flush=True)

    try:
        with reserve(OUT.parent / "cpu_fit_slots", timeout=120):
            for case in CASES:
                comparison_inputs = {}
                for arm, builder in zip(ARMS, builders, strict=True):
                    emit("begin", case=case, arm=arm)
                    payload, values = simulate(
                        builder, case, programs[case], labels,
                        lambda status, **info: emit(status, case=case, arm=arm, **info), deadline)
                    path = output / f"{arm}_{case}.npz"
                    with path.open("xb") as stream:
                        np.savez_compressed(stream, **payload)
                    files[path.stem] = binding(path)
                    records[arm][case] = values
                    paired = ("initial_e_mV", "initial_i_mV", *(f"input_{name}_counts" for name in STREAMS))
                    if arm == ARMS[0]:
                        comparison_inputs = {name: payload[name] for name in paired}
                    else:
                        equality = {name: bool(np.array_equal(payload[name], comparison_inputs[name]))
                                    for name in paired}
                        records[arm][case]["paired_inputs_equal"] = equality
                        require(all(equality.values()), "Native CPU random input count or initial state parity failed")
                    summary_file = path.with_suffix(".json")
                    write(summary_file, dict(case=case, arm=arm, measured=values, artifact=files[path.stem]))
                    files[summary_file.stem + "_summary"] = binding(summary_file)
                    emit("finished", case=case, arm=arm, choices=values["choices"], timeouts=values["timeouts"])
        report.update(status="completed_local_operating_controls", completed=True, comparison=compare(records))
    except Exception as error:
        report.update(status="local_operating_controls_incomplete",
                      error=dict(type=type(error).__name__, message=str(error)))
        emit("incomplete", **report["error"])
        raise
    finally:
        report.update(wall_seconds=monotonic() - started, process_cpu_seconds=process_time() - cpu)
        write(output / "report.json", report)
    return binding(output / "report.json")


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    register = sub.add_parser("register")
    execute = sub.add_parser("run")
    for command in (register, execute):
        command.add_argument("--output", required=True, type=Path)
    execute.add_argument("--registration", required=True, type=Path)
    execute.add_argument("--sha256", required=True)
    args = parser.parse_args()
    result = (save_registration(args.output) if args.action == "register"
              else run(args.registration, args.sha256, args.output))
    print(result)


if __name__ == "__main__":
    main()
