"""Verify the repaired full Wang CUDA build using only saved neural controls."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from behavioral.pilot.common import read, sha, write
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.column_joint_gpu import physical_device, validate_counts
from behavioral.research.dual_gpu import native_equal
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from decision.inputs import RateSchedule
from decision.readout import causal_rates
from decision.synaptic_precision import SynapticCircuit


def schedule_sha256(values):
    values = np.ascontiguousarray(values, dtype="<f8")
    return hashlib.sha256(memoryview(values).cast("B")).hexdigest()


def reference_input(root, reference, config):
    path = (root / reference["relative_path"]).resolve()
    if not path.is_relative_to(root.resolve()) or sha(path) != reference["sha256"]:
        raise ValueError("Stored Wang replay bytes differ")
    with np.load(path, allow_pickle=False) as archive:
        expected = {name: archive[name] for name in archive.files}
    validate_counts(expected, config.n_choices)
    parameters = SynapticCircuit.from_dict(reference["circuit"])
    if parameters.to_dict() != reference["circuit"]:
        raise ValueError("Stored Wang replay circuit changed")
    evidence, gain = expected["input_evidence"], float(expected["gain_hz"])
    schedule = construct_schedule(
        evidence, gain, dt_ms=config.dt_ms, duration_ms=config.duration_ms,
        onset_ms=config.stim_on_ms, offset_ms=config.stim_on_ms + reference["window_ms"],
    )
    return expected, parameters, schedule


def decision_arrays(counts, time_ms, job, reference):
    rates = causal_rates(counts, dt_ms=.1, pool_size=240, window_ms=50)
    return apply_policy(rates, time_ms, job["decision_readout"], window_ms=reference["window_ms"])


def run_stage(job, inputs, output, deadline, validation_dir):
    from decision.runner import _array_payload, gpu_preflight

    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    if (
        job["stage"] != "column_joint_cuda_reference_smoke"
        or job["required_GPU_workers"] != 1
        or job["new_native_image_paths"] != 0
        or job["human_fitting"]
        or job["human_data_uploaded"]
    ):
        raise ValueError("Only one private technical smoke with no behavioral scoring is allowed")
    config = WangConfig(**job["smoke_config"])
    native_config = config.to_dict()
    if (config.n_choices, config.n_e, config.n_i, config.batch_size, config.dt_ms,
        config.duration_ms, config.stim_on_ms, config.stim_off_ms,
        native_config["method"], native_config["precision"]) != (
            3, 1600, 400, 20, .1, 3000, 50, 1050, "euler", "float64"
        ):
        raise ValueError("The original full Wang circuit and clock are required")
    preflight = gpu_preflight()
    write(root / "gpu_preflight.json", preflight)
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    code = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="wang-cxx17-smoke-", dir="/kaggle/temp") as scratch:
        temp = Path(scratch)
        pci = physical_device(temp)
        print("WANG_SMOKE protected CPU/CUDA fixture on PCI " + pci, flush=True)
        with (root / "gate.log").open("w") as stream:
            try:
                subprocess.run(
                    [sys.executable, "-u", "-m", "decision.protected_kinetic_validation",
                     "--output", str(temp / "gate"), "--reference", str(validation_dir), "--k", "3"],
                    stdout=stream, stderr=subprocess.STDOUT, check=True,
                    timeout=max(1, min(1200, deadline - time.monotonic())),
                )
            finally:
                if (temp / "gate").is_dir():
                    shutil.copytree(temp / "gate", root / "gpu_validation",
                                    ignore=shutil.ignore_patterns("cuda_build"))
                makefile = temp / "gate/cuda_build/makefile"
                if makefile.is_file():
                    shutil.copyfile(makefile, root / "gate_makefile.txt")
        gate = root / "gpu_validation/report.json"
        if read(gate)["passed"] is not True:
            raise ValueError("Saved CPU/CUDA fixture did not pass")

        import brian2 as br
        from decision.cuda_toolchain import configure_brian2cuda, build_with_verified_standard
        from decision.standalone_argument_readback import run_verified_argument_transport
        from decision.synaptic_precision import build_synaptic_network

        print("WANG_SMOKE compile original full Wang science graph", flush=True)
        setup = configure_brian2cuda(br)
        build = temp / "native"
        model = build_synaptic_network(
            config, backend="cuda_standalone",
            stimulus_rates_hz=RateSchedule(np.zeros((30000, 20, config.n_choices))),
            build_directory=build,
        )
        model.run()
        try:
            compile_check = build_with_verified_standard(br.device, build, run=False)
        finally:
            if (build / "makefile").is_file():
                shutil.copyfile(build / "makefile", root / "native_makefile.txt")
        if not compile_check.get("passed"):
            raise ValueError("Full Wang build lacks the generated C++17 Makefile proof")
        write(root / "compiled.json", dict(physical_pci=pci, config=config.to_dict(),
                                          compiler_setup=setup, compile_check=compile_check,
                                          gate_report_sha256=sha(gate)))

        replays = {}
        for reference in job["smoke_references"]:
            name = reference["id"]
            print("WANG_SMOKE replay " + name, flush=True)
            expected, parameters, schedule = reference_input(code, reference, config)
            if schedule_sha256(schedule) != reference["schedule_sha256"]:
                raise ValueError("The verified sensory schedule changed")
            arguments = root / (name + "_arguments.json")
            run_verified_argument_transport(
                br.device, model.run_args(RateSchedule(schedule), parameters),
                receipt_path=arguments, results_directory="run_" + name, with_output=False,
            )
            actual = _array_payload(model.collect())
            validate_counts(actual, config.n_choices)
            activity = root / (name + "_activity.npz")
            np.savez_compressed(activity, **actual, input_evidence=expected["input_evidence"],
                                gain_hz=expected["gain_hz"])
            check = native_equal(expected, actual)
            observed = decision_arrays(actual["pool_counts"], actual["time_ms"], job, reference)
            prior = decision_arrays(expected["pool_counts"], expected["time_ms"], job, reference)
            readout_equal = set(observed) == set(prior) and all(
                np.array_equal(values, prior[key], equal_nan=True) for key, values in observed.items()
            )
            selected = root / (name + "_decisions.npz")
            np.savez_compressed(selected, **observed)
            replays[name] = dict(
                passed=check["passed"] and readout_equal, spikes=check, locked_readout_equal=readout_equal,
                reference_sha256=reference["sha256"], schedule_sha256=schedule_sha256(schedule),
                activity_sha256=sha(activity), argument_receipt_sha256=sha(arguments),
                selected_readout_sha256=sha(selected),
            )
            write(root / "smoke_replays.json", replays)
            if not replays[name]["passed"]:
                raise ValueError("Saved Wang activity or decisions did not reproduce for " + name)
    result = dict(
        schema="column_joint_cuda_reference_smoke_result_v1", status="complete",
        full_wang_compile_passed=True, protected_cpu_cuda_gate_passed=True,
        physical_pci=pci, replays=replays, native_candidate_batches=0,
        Ax_observations=0, human_fit_accepted=False,
    )
    write(root / "result.json", result)
    return result
