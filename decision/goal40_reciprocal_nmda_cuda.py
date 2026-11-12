"""CUDA parity and matched native controls for the locked K4 reciprocal NMDA pilot."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path, PureWindowsPath
import time
import traceback

import numpy as np

from behavioral.pilot.common import read, sha, write
from decision.config import WangConfig
from decision.goal40_reciprocal_nmda import DEFAULT_PAIR, build_reciprocal_network, fraction_vector
from decision.inputs import RateSchedule
from decision.validation import STREAMS, TOLERANCES, _snapshot, compare_snapshots

CPU_REPORT_SHA256 = "c00ed7e540484f55d17cd42ec3f8b883ed20fb9b40784787096879d6555fcb00"
CPU_REGISTRATION_SHA256 = "e990d279d8280ffed82ee733bc44ae634878c952c6e0280e7c7b2d09c7609a06"
CUDA_SCHEMA = "goal40_k4_reciprocal_nmda_cuda_fixture_v1"
CONTROL_SCHEMA = "goal40_k4_reciprocal_nmda_preferred_controls_v1"
FRACTION = .25
CASES = {
    "reciprocal_zero": (0., 0.),
    "mixed_zero_nonzero": (0., FRACTION),
    "mixed_nonzero_zero": (FRACTION, 0.),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_bound(path, digest):
    require(sha(path) == digest, "Bound fixture artifact changed: " + path.name)
    return read(path)


def load_fixture(reference_dir):
    root = Path(reference_dir)
    report = load_bound(root / "report.json", CPU_REPORT_SHA256)
    registration = load_bound(root / "registration.json", CPU_REGISTRATION_SHA256)
    require(report["schema"] == registration["schema"] == "goal40_k4_reciprocal_nmda_cpu_fixture_v1"
            and report["status"] == "verified_CPU_fixture" and report["passed"] is True
            and report["registration"]["sha256"] == CPU_REGISTRATION_SHA256
            and report["Brian2"] == "2.10.1" and report["CPU_tolerances"] == TOLERANCES
            and all(case["passed"] is True for case in report["checks"].values())
            and report["native_image_paths"] == 0 and report["no_behavior_outcomes_read"] is True
            and registration["pair"]["indices"] == list(DEFAULT_PAIR)
            and registration["fixture_fractions"] == [0., FRACTION],
            "Exact outcome-blind CPU reciprocity proof required")
    source = Path(__file__).resolve().parent
    source_checks = {}
    for reference in registration["source"]:
        origin = PureWindowsPath(reference["path"])
        if origin.parent.name != "decision":
            continue
        path = source / origin.name
        raw = path.read_bytes()
        lf = raw.replace(b"\r\n", b"\n")
        digest = reference["sha256"]
        choices = {"exact": raw, "LF": lf, "CRLF": lf.replace(b"\n", b"\r\n")}
        matches = [form for form, data in choices.items() if sha256(data).hexdigest() == digest]
        require(matches, "Sealed CPU circuit source changed: " + origin.name)
        source_checks[origin.name] = {"archive_sha256": sha(path), "cpu_sha256": digest, "match": matches[0]}
    for name in ("fixture", *CASES):
        path = root / (name + ".npz")
        require(sha(path) == report["files"][name]["sha256"], "Bound CPU array changed: " + name)

    cfg = WangConfig(**registration["fixture_config"])
    require((cfg.n_choices, cfg.batch_size, cfg.n_e, cfg.n_i, cfg.dt_ms) == (4, 2, 1600, 400, .1)
            and (cfg.duration_ms, cfg.stim_on_ms, cfg.stim_off_ms) == (10., 1., 9.),
            "CPU fixture geometry differs")
    return cfg, report, source_checks


def compile_model(model, build_directory, brian):
    backend = brian.prefs.devices.cuda_standalone.cuda_backend
    backend.extra_compile_args_nvcc = [flag for flag in backend.extra_compile_args_nvcc
                                      if flag not in ("-use_fast_math", "--use_fast_math")]
    model.run()
    brian.device.build(directory=str(build_directory), run=False)
    return list(backend.extra_compile_args_nvcc)


def verify_fraction_readback(receipt_path, cfg, fractions):
    receipt_path = Path(receipt_path)
    receipt = read(receipt_path)
    payload = receipt["readback_payload"]
    expected = fraction_vector(cfg, DEFAULT_PAIR, fractions)[1]
    variable = "wang_e.fit_pair_fraction"
    require(receipt["status"] == "device_run_completed_readback_verified"
            and receipt["parameter_readback"] == [dict(variable=variable, passed=True, elements=expected.size)]
            and payload["file_name"] == receipt_path.with_suffix(".readback.npz").name,
            "Physical reciprocal parameter readback missing")
    path = receipt_path.with_name(payload["file_name"])
    require(path.stat().st_size == payload["bytes"] and sha(path) == payload["sha256"],
            "Reciprocal argument readback bytes changed")
    with np.load(path, allow_pickle=False) as saved:
        require(saved.files == [variable] and np.array_equal(saved[variable], expected),
                "Different reciprocal fraction or slots used by the device")
    return {"file": receipt_path.name, "sha256": sha(receipt_path), "readback_sha256": payload["sha256"]}


def verify_schedule_argument(receipt_path, cfg, schedule):
    receipt = read(receipt_path)
    values = np.asarray(schedule.packed(cfg), dtype="<f8", order="C")
    arrays = [row for row in receipt["arrays"] if row["kind"] == "TimedArray"]
    require(len(arrays) == 1, "One native sensory schedule argument is required")
    recorded = arrays[0]
    expected = dict(variable="wang_stimulus_rates.values", shape=list(values.shape), dtype="float64",
                    bytes=values.nbytes, sha256=sha256(values.tobytes(order="C")).hexdigest(),
                    exact_official_serialized_bytes=True)
    require(all(recorded.get(key) == value for key, value in expected.items()),
            "Different sensory schedule bytes were submitted to the executable")
    return recorded["sha256"]


def run_gpu(output, reference_dir, k, watchdog_seconds=900):
    import brian2 as br
    from decision.standalone_argument_readback import run_verified_argument_transport

    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(schema=CUDA_SCHEMA, status="running", passed=False, cases={},
                  CPU_reference_sha256=CPU_REPORT_SHA256, CPU_registration_sha256=CPU_REGISTRATION_SHA256,
                  batch_size=2, full_neurons_per_replica=2000, runtime_parameter_replacement=True,
                  actual_argument_readback_required=True, native_image_paths=0)
    try:
        require(k == 4 and br.__version__ == "2.10.1", "Exact K4 Brian2 runtime required")
        cfg, cpu_report, sources = load_fixture(reference_dir)
        report.update(config=cfg.to_dict(), source_checks=sources, Brian2=br.__version__,
                      CPU_tolerances=cpu_report["CPU_tolerances"])
        reference = Path(reference_dir)
        with np.load(reference / "fixture.npz", allow_pickle=False) as arrays:
            schedule = RateSchedule(arrays["rates"], cfg.dt_ms)
            e, i = arrays["initial_e"].copy(), arrays["initial_i"].copy()
            replay = {name: (arrays[name + "_indices"].copy(), arrays[name + "_times_ms"].copy())
                      for name in STREAMS}
        build = root / "cuda_build"
        model = build_reciprocal_network(cfg, backend="cuda_standalone", stimulus_rates_hz=schedule,
                                         replay=replay, monitor_state=True, build_directory=build)
        model.E.V, model.I.V = e * br.mV, i * br.mV
        report["nvcc_flags"] = compile_model(model, build, br)
        for name, fractions in CASES.items():
            if time.monotonic() - started > watchdog_seconds:
                raise TimeoutError("Reciprocal CUDA fixture watchdog")
            receipt_path = root / (name + "_arguments.json")
            key = model.E.fit_pair_fraction
            # This fixture supplies the exact sealed SpikeGenerator tapes, so
            # its disconnected TimedArray is intentionally absent from CLI args.
            vector = fraction_vector(cfg, DEFAULT_PAIR, fractions)[1]
            run_verified_argument_transport(br.device, {key: vector}, receipt_path=receipt_path,
                                            results_directory="run_" + name, with_output=False)
            receipt = verify_fraction_readback(receipt_path, cfg, fractions)
            actual = _snapshot(model)
            with np.load(reference / (name + ".npz"), allow_pickle=False) as arrays:
                expected = {item: arrays[item] for item in arrays.files}
            check = compare_snapshots(expected, actual, dt_ms=cfg.dt_ms)
            artifact = root / (name + ".npz")
            np.savez_compressed(artifact, **actual)
            report["cases"][name] = dict(**check, fractions=list(fractions),
                                         output_sha256=sha(artifact), runtime_argument_receipt=receipt)
            write(root / "report.json", report)
            print("RECIPROCAL_NMDA_CUDA " + name + " " + str(check["passed"]), flush=True)
        report["passed"] = all(case["passed"] for case in report["cases"].values())
        report["status"] = "verified_CUDA_fixture" if report["passed"] else "failed_CUDA_fixture"
    except Exception as exc:
        report.update(status="failed_CUDA_fixture", failure=dict(type=type(exc).__name__, message=str(exc)))
        (root / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        report["wall_seconds"] = time.monotonic() - started
        write(root / "report.json", report)
    return report


def control_schedules(cfg):
    """Use the existing nominal 40 Hz, coherence .256, rotating W0 controls."""
    require((cfg.n_choices, cfg.batch_size, cfg.n_e, cfg.n_i, cfg.dt_ms) == (4, 20, 1600, 400, .1)
            and (cfg.duration_ms, cfg.stim_on_ms, cfg.stim_off_ms) == (3000., 50., 1050.),
            "The actual image executable geometry is required for physical controls")
    k = cfg.n_choices
    blank = np.zeros((30000, cfg.batch_size, k), dtype=np.float64)
    rotating = blank.copy()
    preferred = np.arange(cfg.batch_size) % (k + 1) - 1
    rates = np.full((cfg.batch_size, k), 40.)
    active = preferred >= 0
    rates[active] = 40. * (1. - .256 / (k - 1))
    rates[np.flatnonzero(active), preferred[active]] = 40. * (1. + .256)
    rotating[500:10500] = rates
    return {"background": RateSchedule(blank, cfg.dt_ms), "rotating": RateSchedule(rotating, cfg.dt_ms)}, preferred


def run_preferred_controls(model, device, cfg, folder, deadline, policy):
    from behavioral.research.case_locked_readout import apply_policy, validate_policy
    from behavioral.research.control_eligibility import preferred_response
    from behavioral.research.recurrence_image_gpu import validate_counts
    from decision.readout import causal_rates
    from decision.runner import _array_payload
    from decision.standalone_argument_readback import run_verified_argument_transport

    root = Path(folder)
    root.mkdir(parents=True, exist_ok=False)
    report = dict(schema=CONTROL_SCHEMA, status="running", passed=False, cases={},
                  config=cfg.to_dict(), decision_readout_policy=policy, native_image_paths=0,
                  same_physical_seed_and_slots=True, used_for_parameter_selection=False,
                  nominal_hz=40., coherence=.256)
    started = time.monotonic()
    try:
        validate_policy(policy)
        require(model.config == cfg and model.pair == DEFAULT_PAIR, "The sealed K4 image circuit is required")
        schedules, preferred = control_schedules(cfg)
        report["rotating_preferred_slot_labels"] = preferred.tolist()
        rotating_items = [dict(control="equal") if i < 0 else dict(control="preferred", preferred=int(i))
                          for i in preferred]
        for arm, fraction in (("zero", 0.), ("reciprocal", FRACTION)):
            for kind, schedule in schedules.items():
                if deadline - time.monotonic() < 60:
                    raise TimeoutError("No budget for a complete physical control batch")
                name = arm + "_" + kind
                receipt_path = root / (name + "_arguments.json")
                run_verified_argument_transport(device, model.run_args(schedule, pair_fraction=fraction),
                                                receipt_path=receipt_path, results_directory="run_" + name,
                                                with_output=False)
                receipt = verify_fraction_readback(receipt_path, cfg, fraction)
                schedule_argument_sha256 = verify_schedule_argument(receipt_path, cfg, schedule)
                raw = model.collect()
                validate_counts(raw, cfg.n_choices)
                rates = causal_rates(raw["pool_counts"], dt_ms=cfg.dt_ms, pool_size=cfg.pool_size)
                result = apply_policy(rates, raw["time_ms"], policy, window_ms=1000.)
                if kind == "background":
                    crossings = int(np.count_nonzero(~result["timeout"]))
                    check = dict(passed=crossings <= 1, background_crossings=crossings, n=cfg.batch_size)
                else:
                    summary = preferred_response(rotating_items, result["choice"], cfg.n_choices)
                    check = dict(passed=summary["eligible"], preferred=summary)
                artifact = root / (name + ".npz")
                np.savez_compressed(artifact, **_array_payload(raw), **_array_payload(result, "decision_"))
                report["cases"][name] = dict(**check, fraction=fraction, control=kind,
                                             stimulus_schedule_sha256=schedule.sha256,
                                             schedule_argument_sha256=schedule_argument_sha256,
                                             output_sha256=sha(artifact), runtime_argument_receipt=receipt)
                write(root / "report.json", report)
        report["passed"] = all(case["passed"] for case in report["cases"].values())
        report["status"] = "verified_preferred_controls" if report["passed"] else "failed_preferred_controls"
    except Exception as exc:
        report.update(status="failed_preferred_controls", failure=dict(type=type(exc).__name__, message=str(exc)))
        (root / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        report["wall_seconds"] = time.monotonic() - started
        write(root / "report.json", report)
    if not report["passed"]:
        raise ValueError("Blank or nominal preferred drive failed the existing technical controls")
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, choices=(4,), required=True)
    args = parser.parse_args()
    raise SystemExit(0 if run_gpu(args.output, args.reference, args.k)["passed"] else 1)
