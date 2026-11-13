"""Test option-specific excitatory membrane time constants in the full Wang circuits."""

from argparse import ArgumentParser
from pathlib import Path
from time import monotonic, process_time

from behavioral.research.case_locked_readout import apply_policy
from decision.inputs import RateSchedule
from decision.recurrence_ablation import RecurrenceCircuit
from decision.readout import causal_rates
from tools import validate_goal40_k4_reservoir_operating_controls as w0
from tools import validate_goal43_t11_nominal as t11
from tools import validate_goal43_t11_recurrence_switch as t11_archive
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now, write_json
from tools.protected_kinetic_api import bind, read

import numpy as np


WORK = w0.OUT.parent
OUT = WORK / "pooled_human_fit_20261113_native_01"
TASKS = {"3class": (0, 1), "4class": (2, 3)}
DELTA_MS = 1.5
MAX_RUN_SECONDS = 480.
STREAMS = ("background_e", "background_i", "stimulus_e")
SCHEMA = "protected_selective_membrane_tau_paired_controls_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def original(task, schedule=None):
    if task == "3class":
        proof, parameters = t11_archive.registration()
        if schedule is None:
            return t11.CFG, t11.POLICY, dict(graph=proof["original_graph"], circuit=proof["circuit"],
                                            plan=proof["protected_worker_plan"])
        from decision.synaptic_precision import build_synaptic_network
        return build_synaptic_network(t11.CFG, parameters=parameters, stimulus_rates_hz=schedule)

    refs, cfg, parameters, policy = w0.w0_identity()
    selected = RecurrenceCircuit(**{key: value for key, value in parameters.items()
                                  if key in RecurrenceCircuit.__dataclass_fields__})
    require(all(selected.to_dict().get(key) == value for key, value in parameters.items()),
            "Archived W0 intrinsic parameters did not replay")
    if schedule is None:
        return cfg, policy, dict(proof=refs, circuit=parameters)
    return w0.build_recurrence_network(cfg, parameters=selected, stimulus_rates_hz=schedule)


def programs(task, cfg):
    k = cfg.n_choices
    first, second = TASKS[task]
    options = [first, second]
    rates = np.zeros((cfg.batch_size, k))
    offsets = np.zeros_like(rates)
    slots = []
    for i in range(cfg.batch_size):
        preferred, accelerated = -1, -1
        if i < 4:
            case = "blank"
            accelerated = options[i % 2] if i >= 2 else -1
        elif i < 8:
            case = "equal"
            rates[i] = 40.
            accelerated = options[i % 2] if i >= 6 else -1
        elif i < 14:
            case = "weak"
            accelerated, preferred = options[i % 2], options[1 - (i % 2)]
            rates[i] = (40. * k - 84.) / (k - 2)
            rates[i, preferred], rates[i, accelerated] = 44., 40.
        else:
            case = "strong"
            preferred = (i - 14) % k
            accelerated = options[0] if preferred != options[0] else options[1]
            rates[i] = 40. * (1. - .256 / (k - 1))
            rates[i, preferred] = 40. * (1. + .256)
        if accelerated >= 0:
            slower = preferred if case in ("weak", "strong") else options[1 - (i % 2)]
            offsets[i, accelerated], offsets[i, slower] = -DELTA_MS, DELTA_MS
        slots.append(dict(slot=i, case=case, preferred=preferred, faster_pool=accelerated,
                          sensory_hz=rates[i].tolist(), tau_delta_ms=offsets[i].tolist()))
    np.testing.assert_allclose(rates[4:].sum(axis=1), 40. * k, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(offsets.sum(axis=1), 0.)
    time = np.zeros((round(cfg.duration_ms / cfg.dt_ms), cfg.batch_size, k))
    start, stop = (round(ms / cfg.dt_ms) for ms in (cfg.stim_on_ms, cfg.stim_off_ms))
    time[start:stop] = rates
    return RateSchedule(time, cfg.dt_ms), offsets, slots


def registration(task):
    cfg, policy, refs = original(task)
    schedule, _, slots = programs(task, cfg)
    return dict(
        schema=SCHEMA, status="registered_before_native_control", task=task, source=bind(__file__),
        protected=refs, config=cfg.to_dict(), decision=policy, schedule_sha256=schedule.sha256, slots=slots,
        backends={"native": "Brian2 2.10.1 NumPy"},
        intervention="Use the existing per-neuron excitatory tau field. One selective pool is 1.5 ms faster and "
                     "one is 1.5 ms slower for the entire trial. Balanced paired directions in blank, equal and weak "
                     "controls. These are circuit input controls with fixed slot assignments.",
        motivation="Test option-specific integration speed as a distinct physical way for weak competitors to win. "
                   "No human response, visual target, parameter fit or post-decision choice transform.",
        guard="Require a reversal of an actual unique weak choice in both signed directions, no extra weak rejects, "
              "preserved correct strong choices, and preserved blank/equal response eligibility.",
        maximum_simulation_wall_seconds=MAX_RUN_SECONDS, new_human_fits=0)


def run_arm(task, cfg, schedule, offsets, emit, deadline):
    import brian2 as br

    require(br.__version__ == "2.10.1" and np.__version__ == "2.2.6", "Pinned Wang runtime required")
    model = original(task, schedule)
    e = model.E
    initial = (np.asarray(e.V[:] / br.mV).copy(), np.asarray(model.I.V[:] / br.mV).copy())
    base_tau = np.asarray(e.tau[:] / br.ms).copy().reshape(cfg.batch_size, cfg.n_e)
    changes = np.repeat(offsets, cfg.pool_size, axis=1)
    requested = base_tau.copy()
    requested[:, :changes.shape[1]] += changes
    require(np.all(requested > 0.), "Invalid membrane time constant")
    if np.any(changes):
        e.tau = requested.ravel() * br.ms
    actual = np.asarray(e.tau[:] / br.ms).copy().reshape(requested.shape)
    np.testing.assert_allclose(actual, requested, atol=1e-12, rtol=0)
    monitors = {name: br.SpikeMonitor(model.objects[name], record=False, name="compare_" + name)
                for name in STREAMS}
    model.network.add(*monitors.values())

    def progress(elapsed, completed, start, duration):
        emit("integrating", complete=float(completed))
        if monotonic() >= deadline:
            raise TimeoutError("Paired native control exceeded the operational watchdog")

    model.run(report=progress, report_period=20 * br.second)
    result = model.collect()
    counts = np.array(result["pool_counts"], copy=True)
    clock = np.array(result["time_ms"], copy=True)
    require(counts.shape == (cfg.batch_size, cfg.n_choices, len(clock)) and len(clock) == 30000
            and counts.dtype.kind in "ui" and np.max(counts) <= cfg.pool_size, "Incomplete native spikes")
    np.testing.assert_allclose(clock, np.arange(len(clock)) * cfg.dt_ms, atol=1e-9, rtol=0)
    return dict(counts=counts, clock=clock, initial_e=initial[0], initial_i=initial[1], tau_ms=actual,
                **{key: np.array(monitor.count[:], copy=True) for key, monitor in monitors.items()})


def score(cfg, policy, arms, offsets, slots):
    sham, candidate = arms
    for key in ("clock", "initial_e", "initial_i", *STREAMS):
        np.testing.assert_array_equal(sham[key], candidate[key])
    unaffected = np.flatnonzero(~offsets.any(axis=1))
    np.testing.assert_array_equal(sham["counts"][unaffected], candidate["counts"][unaffected])
    decoded = [apply_policy(causal_rates(arm["counts"], dt_ms=cfg.dt_ms, pool_size=cfg.pool_size),
                            arm["clock"], policy, window_ms=cfg.stim_off_ms - cfg.stim_on_ms) for arm in arms]
    records = []
    for row in slots:
        i = row["slot"]
        endpoints = []
        for result in decoded:
            choice = int(result["choice"][i])
            endpoints.append(dict(choice=choice, tie=bool(result["tie"][i]), timeout=bool(result["timeout"][i]),
                                  latency_ms=float(result["neural_latency_ms"][i]) if choice >= 0 else None))
        records.append(dict(**row, original=endpoints[0], varied=endpoints[1]))
    by_case = {name: [r for r in records if r["case"] == name] for name in ("blank", "equal", "weak", "strong")}

    def rejects(rows, arm):
        return tuple(sum(r[arm][key] for r in rows) for key in ("tie", "timeout"))

    def nonworse(rows):
        return all(new <= old for old, new in zip(rejects(rows, "original"), rejects(rows, "varied"), strict=True))

    weak = by_case["weak"]
    gains = {option: sum(r["original"]["choice"] >= 0 and r["original"]["choice"] != option
                         and r["varied"]["choice"] == option for r in weak if r["faster_pool"] == option)
             for option in sorted({r["faster_pool"] for r in weak})}
    equal = by_case["equal"]
    gates = dict(
        weak_reversal_both_directions=all(count > 0 for count in gains.values()),
        weak_rejects_nonworse=nonworse(weak),
        strong_correct_preserved=nonworse(by_case["strong"]) and all(
            r["original"]["choice"] != r["preferred"] or r["varied"]["choice"] == r["preferred"]
            for r in by_case["strong"]),
        blank_quiet=all(r["varied"]["timeout"] for r in by_case["blank"]),
        equal_eligibility_preserved=(rejects(equal, "original") == rejects(equal, "varied")),
    )
    return dict(controls=records, changed_native_choices=sum(
        (r["original"]["choice"], r["original"]["tie"]) != (r["varied"]["choice"], r["varied"]["tie"])
        for r in records), weak_reversals=gains, gates=gates, physical_screen_passes=all(gates.values()),
        unmodified_slots_exact=unaffected.tolist(), identical_exogenous_spike_totals=True)


def run(task, output):
    output = output.resolve()
    require(output == OUT.resolve() / task and not output.exists(), "Use a fresh scoped task directory")
    output.mkdir(parents=True)
    start, cpu = monotonic(), process_time()
    record = registration(task)
    lock = output / "registration.json"
    write_json(lock, record)
    cfg, policy, _ = original(task)
    schedule, offsets, slots = programs(task, cfg)
    require(record["schedule_sha256"] == schedule.sha256, "Registered sensory schedule changed")
    result = dict(task=task, registration=bind(lock), original_observations_read=0,
                  actual_image_paths=0, calibrated_choice_reports_used=False)
    stage = "original"

    def emit(event, **fields):
        print(task, stage, event, f"{monotonic() - start:.1f}s", fields, flush=True)

    try:
        arms = []
        with reserve(WORK / "cpu_fit_slots", timeout=60):
            for stage, values in (("original", np.zeros_like(offsets)), ("varied", offsets)):
                emit("start")
                raw = run_arm(task, cfg, schedule, values, emit, start + MAX_RUN_SECONDS)
                saved = output / (stage + ".npz")
                with saved.open("xb") as stream:
                    np.savez_compressed(stream, **raw)
                result[stage] = bind(saved)
                arms.append(raw)
                emit("saved")
        result.update(score(cfg, policy, arms, offsets, slots), status="complete_paired_native_control")
        emit("scored", gates=result["gates"], weak_reversals=result["weak_reversals"])
    except Exception as exc:
        result.update(status="technical_failure", stage=stage, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        result.update(recorded_at=now(), wall_seconds=monotonic()-start, process_seconds=process_time()-cpu)
        write_json(output / "report.json", result)
    return bind(output / "report.json")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=TASKS)
    args = parser.parse_args()
    print(run(args.task, OUT / args.task))
