"""Replay the sealed full-circuit K4 reservoir CPU fixture on one CUDA device."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path, PureWindowsPath
import time
import traceback

import numpy as np

from behavioral.pilot.common import read, sha, write
from decision.config import WangConfig
from decision.goal40_nmda_reservoir import DEFAULT_PAIR, SCHEMA as MODEL_SCHEMA, build_reservoir_network, fraction_vector
from decision.goal40_reciprocal_nmda_cuda import compile_model, load_bound, require
from decision.inputs import RateSchedule
from decision.validation import STREAMS, TOLERANCES, _snapshot, compare_snapshots


CPU_SCHEMA = "goal40_k4_nmda_reservoir_cpu_fixture_v1"
CUDA_SCHEMA = "goal40_k4_nmda_reservoir_cuda_fixture_v1"
CPU_REPORT_SHA256 = "c5034bb6ba43e5a4eee8a0736aea0084731efc781b06daaeaaba51538c1b1fae"
CPU_REGISTRATION_SHA256 = "8b426ab3edd20392f2df8eb83e446bda62aa0bf562f9a1920974c5d8421a06d9"
FRACTION = .25
CASES = {
    "reservoir_zero": (0., 0.),
    "mixed_zero_nonzero": (0., FRACTION),
    "mixed_nonzero_zero": (FRACTION, 0.),
}
VARIABLE = "wang_e.fit_pair_fraction"


def load_fixture(reference_dir):
    """Verify the portable registration, circuit sources and every replay input."""
    root = Path(reference_dir)
    report = load_bound(root / "report.json", CPU_REPORT_SHA256)
    registration = load_bound(root / "registration.json", CPU_REGISTRATION_SHA256)
    require(report["schema"] == registration["schema"] == CPU_SCHEMA
            and report["status"] == "verified_CPU_fixture" and report["passed"] is True
            and report["registration"]["sha256"] == CPU_REGISTRATION_SHA256
            and report["Brian2"] == "2.10.1" and report["CPU_tolerances"] == TOLERANCES
            and len(report["checks"]) == 13 and all(case["passed"] is True for case in report["checks"].values())
            and report["native_image_paths"] == 0 and report["no_behavior_outcomes_read"] is True
            and report["GPU_execution"] is False and registration["pair"] == list(DEFAULT_PAIR)
            and report["fixture_fraction"] == registration["fixture_fraction"] == FRACTION,
            "Exact outcome-blind CPU reservoir proof required")

    source = Path(__file__).resolve().parent
    source_checks = {}
    for reference in registration["source"]:
        origin = PureWindowsPath(reference["path"])
        if origin.parent.name != "decision":
            continue
        path = source / origin.name
        raw = path.read_bytes()
        lf = raw.replace(b"\r\n", b"\n")
        expected = reference["sha256"]
        variants = (("exact", raw), ("LF", lf), ("CRLF", lf.replace(b"\n", b"\r\n")))
        match = next((name for name, data in variants if sha256(data).hexdigest() == expected), None)
        require(match is not None, "Sealed CPU circuit source changed: " + origin.name)
        source_checks[origin.name] = dict(archive_sha256=sha(path), cpu_sha256=expected, match=match)
    require("goal40_nmda_reservoir.py" in source_checks, "Sealed reservoir graph missing")
    for name in ("fixture", *CASES):
        path = root / (name + ".npz")
        require(sha(path) == report["files"][name]["sha256"], "Bound CPU array changed: " + name)

    cfg = WangConfig(**registration["fixture_config"])
    require((cfg.n_choices, cfg.batch_size, cfg.n_e, cfg.n_i, cfg.dt_ms) == (4, 2, 1600, 400, .1)
            and (cfg.pool_size, cfg.n_nonselective, cfg.duration_ms, cfg.stim_on_ms, cfg.stim_off_ms) ==
            (240, 640, 10., 1., 9.), "CPU fixture geometry differs")
    return cfg, report, source_checks


def verify_fraction_readback(receipt_path, cfg, fractions):
    """Check exact device argument bytes and readback for every excitatory cell."""
    receipt_path = Path(receipt_path)
    receipt = read(receipt_path)
    payload = receipt["readback_payload"]
    factors, _ = fraction_vector(cfg, DEFAULT_PAIR, fractions)
    expected = np.zeros((cfg.batch_size, cfg.n_e), dtype="<f8")
    for pool in DEFAULT_PAIR:
        expected[:, pool * cfg.pool_size:(pool + 1) * cfg.pool_size] = factors[:, None]
    expected[:, cfg.n_choices * cfg.pool_size:] = factors[:, None]
    expected = expected.ravel()
    arrays = [row for row in receipt["arrays"] if row["variable"] == VARIABLE]
    require(receipt["schema"] == "case_safe_Brian2CUDA_array_transport_v29"
            and receipt["status"] == "device_run_completed_readback_verified"
            and receipt["original_variable_names_preserved"] is True
            and receipt["argument_order_preserved"] is True
            and receipt["no_physical_parameter_or_equation_change"] is True
            and receipt["parameter_readback"] == [dict(variable=VARIABLE, passed=True, elements=expected.size)]
            and payload["file_name"] == receipt_path.with_suffix(".readback.npz").name
            and len(arrays) == 1, "Physical reservoir parameter readback missing")
    argument = arrays[0]
    digest = sha256(expected.tobytes()).hexdigest()
    require(argument["kind"] == "VariableView" and argument["dtype"] == "float64"
            and argument["shape"] == [expected.size] and argument["bytes"] == expected.nbytes
            and argument["exact_official_serialized_bytes"] is True and argument["sha256"] == digest,
            "Serialized reservoir parameter differs from the registered cells and fractions")
    path = receipt_path.with_name(payload["file_name"])
    require(path.stat().st_size == payload["bytes"] and sha(path) == payload["sha256"],
            "Reservoir argument readback bytes changed")
    with np.load(path, allow_pickle=False) as saved:
        require(saved.files == [VARIABLE], "Unexpected device readback payload")
        actual = saved[VARIABLE]
        require(actual.dtype == np.dtype("float64") and actual.shape == expected.shape
                and sha256(actual.tobytes(order="C")).hexdigest() == digest,
                "Different reservoir fractions or cells used by the device")
    return dict(file=receipt_path.name, sha256=sha(receipt_path), readback_sha256=payload["sha256"],
                argument_sha256=digest, nonzero_E_cells_by_replica=[
                    int(np.count_nonzero(row)) for row in expected.reshape(cfg.batch_size, cfg.n_e)])


def run_gpu(output, reference_dir, k, watchdog_seconds=900):
    import brian2 as br
    from decision.standalone_argument_readback import run_verified_argument_transport

    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(schema=CUDA_SCHEMA, model_schema=MODEL_SCHEMA, status="running", passed=False, cases={},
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
        model = build_reservoir_network(cfg, backend="cuda_standalone", stimulus_rates_hz=schedule,
                                        replay=replay, monitor_state=True, build_directory=build)
        model.E.V, model.I.V = e * br.mV, i * br.mV
        report["nvcc_flags"] = compile_model(model, build, br)
        for name, fractions in CASES.items():
            if time.monotonic() - started > watchdog_seconds:
                raise TimeoutError("Reservoir CUDA fixture watchdog")
            receipt_path = root / (name + "_arguments.json")
            vector = fraction_vector(cfg, DEFAULT_PAIR, fractions)[1]
            # Explicit SpikeGenerator replay supplies all streams in this short fixture.
            run_verified_argument_transport(br.device, {model.E.fit_pair_fraction: vector},
                                            receipt_path=receipt_path,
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
            print("RESERVOIR_NMDA_CUDA " + name + " " + str(check["passed"]), flush=True)
        report["passed"] = all(case["passed"] for case in report["cases"].values())
        report["status"] = "verified_CUDA_fixture" if report["passed"] else "failed_CUDA_fixture"
    except Exception as exc:
        report.update(status="failed_CUDA_fixture", failure=dict(type=type(exc).__name__, message=str(exc)))
        (root / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        report["wall_seconds"] = time.monotonic() - started
        write(root / "report.json", report)
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, choices=(4,), required=True)
    args = parser.parse_args()
    raise SystemExit(0 if run_gpu(args.output, args.reference, args.k)["passed"] else 1)
