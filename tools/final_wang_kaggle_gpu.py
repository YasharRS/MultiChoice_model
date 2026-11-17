"""Persistent two-GPU executor for the hosted, frozen-input Wang fitting study."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

import numpy as np

from behavioral.pilot.common import read, sha, write
from behavioral.research.case_parallel_gpu import physical_device, validate_counts, worker_environment
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.control_eligibility import preferred_response
from behavioral.research.dual_gpu import native_equal
from behavioral.research.final_wang_native import (
    BOUNDS, PROTECTED, STEPS, candidate_parameters, incumbent, load_archive, load_capsule,
    preflight_job, require, verify_anchor,
)
from behavioral.research.final_wang_repeats_native import compile_seed_receipt
from behavioral.research.intrinsic_plan import control_evidence
from bridge.schedule import construct_schedule
from decision.config import WangConfig
from decision.readout import causal_rates
from decision.runner import _array_payload, _stop, gpu_preflight
from decision.synaptic_precision import SynapticCircuit


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


GEOMETRY_SCHEMA = "sized_wang_native_geometry_v1"
SIZED_NEURONS = {"3class": 3000, "4class": 4000}
SIZED_BATCH = 20
SIZED_TICKS = 30000


def native_geometry(job, task):
    if "geometry" not in job:
        return None
    geometry = job["geometry"]
    signed = {name: geometry[name] for name in ("schema", "task", "total_neurons", "center")}
    require(geometry == dict(signed, geometry_sha256=digest(signed))
            and geometry["schema"] == GEOMETRY_SCHEMA and geometry["task"] == task
            and geometry["total_neurons"] == SIZED_NEURONS[task],
            "Require the exact registered full-size native geometry identity")
    expected = incumbent(task).to_dict()
    trial = SynapticCircuit.from_dict(geometry["center"]).to_dict()
    require(trial == geometry["center"] and all(name in BOUNDS or trial[name] == expected[name]
                for name in expected if name not in {"w_minus", "effective_w_plus", "effective_w_minus"})
            and all(lo <= trial[name] <= hi for name, (lo, hi) in BOUNDS.items()),
            "Sized baseline must bind one safe registered intrinsic circuit")
    return geometry


def geometry_tags(geometry):
    if geometry is None:
        return {}
    return {name: geometry[name] for name in ("total_neurons", "geometry_sha256")}


def short_stimulus():
    from behavioral.research import roshan_native_protocol

    return roshan_native_protocol


def protocol_for_job(job, geometry):
    if "native_protocol" not in job:
        return None
    require(geometry is not None, "Short-stimulus fitting requires the fresh sized dual-device replay")
    return short_stimulus().validate_protocol(job["native_protocol"])


def native_tags(geometry, protocol=None):
    tags = geometry_tags(geometry)
    if protocol is not None:
        tags["native_protocol_sha256"] = short_stimulus().validate_protocol(protocol)["protocol_sha256"]
    return tags


def native_config(task, seed, geometry, protocol=None):
    options = {} if geometry is None else {"total_neurons": geometry["total_neurons"]}
    if protocol is None:
        offset = 1050.
    else:
        settings = short_stimulus().validate_protocol(protocol)
        offset = settings["stimulus_onset_ms"] + settings["stimulus_duration_ms"]
    return WangConfig(int(task[0]), batch_size=SIZED_BATCH, seed=seed, stim_on_ms=50., stim_off_ms=offset, **options)


def trial_identity(parameters, geometry, protocol=None):
    if geometry is None and protocol is None:
        return digest(parameters)
    identity = native_tags(geometry, protocol)
    identity.pop("total_neurons", None)
    return digest(dict(identity, parameters=parameters))


def batch_identity(mode, values, parameters, seed, slots, geometry, protocol=None):
    return digest(dict(mode=mode, values=values, parameters=parameters, seed=seed, slots=slots,
                       **native_tags(geometry, protocol)))


def native_readout(raw, cfg, policy, protocol=None):
    if protocol is not None:
        return short_stimulus().decode(raw["pool_counts"], raw["time_ms"], cfg, protocol)
    rates = causal_rates(raw["pool_counts"], dt_ms=cfg.dt_ms, pool_size=cfg.pool_size, window_ms=50)
    return apply_policy(rates, raw["time_ms"], policy, window_ms=1000.)


def validate_sized_counts(raw, cfg):
    counts, clock = raw["pool_counts"], raw["time_ms"]
    require(counts.shape == (cfg.batch_size, cfg.n_choices, SIZED_TICKS) and counts.dtype.kind in "iu"
            and counts.min() >= 0 and counts.max() <= cfg.pool_size
            and clock.shape == (SIZED_TICKS,)
            and np.allclose(clock, np.arange(SIZED_TICKS)*cfg.dt_ms, rtol=0., atol=1e-8),
            "Sized CUDA counts or the fixed native clock differ")


def sized_batch_proof(path, geometry, key, protocol=None):
    proof = checked_batch(path)
    receipt = (path / proof["activity"]).with_name("runtime_arguments.json")
    require(proof["key"] == key and all(proof.get(name) == value for name, value in native_tags(geometry, protocol).items())
            and proof["native_end"] > proof["native_start"] and sha(receipt) == proof["argument_receipt_sha256"],
            "Cached proof belongs to another sized geometry or native stream")
    return proof


def sized_anchor_arrays(path, proof, cfg):
    activity = path / proof["activity"]
    rasters = activity.with_name("replay_raster.npz")
    require(sha(activity) == proof["activity_sha256"] and sha(rasters) == proof["raster_sha256"],
            "Fresh sized replay artifact or raster changed")
    data = load_archive(activity)
    validate_sized_counts(data, cfg)
    require(data["pool_counts"].dtype == np.uint16, "Sized activity must preserve the full pool count range")
    return dict(data, **load_archive(rasters))


def sized_replay_check(datasets, cfg, policy, slots, protocol=None):
    full_a, full_b, masked_a, masked_b = datasets
    omit = sorted(set(range(cfg.batch_size)) - set(slots))
    require(0 in slots and omit and len(set(slots)) == len(slots), "Technical replay mask must retain raster slot zero")
    for raw in datasets:
        validate_sized_counts(raw, cfg)
        selected = native_readout(raw, cfg, policy, protocol)
        require(all(np.array_equal(raw[name], values, equal_nan=True) for name, values in selected.items()),
                "Saved fresh sized replay differs from the locked physical readout")
    readout_fields = tuple(selected)
    comparisons = (
        ("across_devices_full", full_a, full_b, list(range(cfg.batch_size))),
        ("across_devices_masked", masked_a, masked_b, list(range(cfg.batch_size))),
        ("first_device_retained", full_a, masked_a, slots),
        ("second_device_retained", full_b, masked_b, slots),
    )
    checked = {}
    for name, left, right, keep in comparisons:
        native = native_equal(dict(left, pool_counts=left["pool_counts"][keep]),
                              dict(right, pool_counts=right["pool_counts"][keep]))
        readout = all(np.array_equal(left[field][keep], right[field][keep], equal_nan=True) for field in readout_fields)
        evidence = (float(left["gain_hz"]) == float(right["gain_hz"])
                    and np.array_equal(left["input_evidence"][keep], right["input_evidence"][keep]))
        checked[name] = dict(native=native, readout=readout, input_evidence=evidence)
    require(all(value["native"]["passed"] and value["readout"] and value["input_evidence"]
                for value in checked.values()) and all(not raw["input_evidence"][omit].any() for raw in (masked_a, masked_b)),
            "Exact fresh dual-CUDA or isolated retained-slot replay failed for the enlarged geometry")
    return checked


def coverage(plan, task):
    """Check each archived physical schedule and its per-image stream identity."""
    n = PROTECTED[task]["images"]
    expected = set(range(n))
    streams = {i: set() for i in expected}
    original = {}
    require(len(plan) == 10, "Ten exact paired schedules required")
    for repeat, record in enumerate(plan):
        seen = set()
        require(record["repeat"] == repeat and 0 < record["seed"] < 2**32
                and len(record["batches"]) * 20 == n, "Invalid repeat or pairing seed")
        for batch in record["batches"]:
            require(len(batch) == 20, "Original slots require an intact 20-circuit batch")
            for slot, item in enumerate(batch):
                i = item["index"]
                key = item["label"], item["noise_level"], item["source_id"]
                require(i in expected and i not in seen and item["repeat"] == repeat
                        and item["expected_slot"] == slot and item["split"] == "test_noisy"
                        and 0 <= item["label"] < int(task[0]), "Duplicate or mismatched physical slot")
                if repeat == 0:
                    original[i] = key
                require(original[i] == key and (record["seed"], slot) not in streams[i],
                        "Stimulus identity or paired neural repeat is duplicated")
                streams[i].add((record["seed"], slot))
                seen.add(i)
        require(seen == expected, "Incomplete noisy corpus at a repeat")


def endpoint(item, selected, slot, seed):
    def finite(name, divisor=1.0):
        value = selected[name][slot]
        return float(value) / divisor if np.isfinite(value) else None

    return dict(item, slot=slot, native_seed=seed, choice=int(selected["choice"][slot]),
                tie=bool(selected["tie"][slot]), timeout=bool(selected["timeout"][slot]),
                L_s=finite("neural_latency_ms", 1000.0), gap_hz=finite("confidence_rate_gap_hz"))


def checked_batch(path):
    proof = read(path / "verified.json")
    activity = (path / proof["activity"]).resolve()
    require(activity.is_relative_to(path.resolve()) and sha(activity) == proof["activity_sha256"],
            "A previously completed CUDA batch artifact changed")
    return proof


def kinetic_gate(directory, code, scratch, cfg, task, deadline, geometry):
    common = ["--output", str(scratch / "gate"), "--k", task[0]]
    if geometry is None:
        validation = code / "validation_evidence" / "protected_kinetics"
        options = ["decision.protected_kinetic_validation", *common, "--reference", str(validation)]
    else:
        options = ["decision.sized_kinetic_validation", *common, "--total-neurons", str(geometry["total_neurons"])]
    with (directory / "kinetic_gate.log").open("wb") as stream:
        subprocess.run([sys.executable, "-u", "-m", *options], stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=max(1, min(1200, deadline - time.monotonic())))
    gate_dir = scratch / "gate"
    gate = read(gate_dir / "report.json")
    require(gate["passed"] is True, "Full-native CPU/CUDA fixture failed")
    if geometry is not None:
        require(gate["schema"] == "sized_wang_kinetic_cpu_cuda_v1" and gate["cpu_cuda_validated"] is True
                and gate["full_neurons_per_replica"] == geometry["total_neurons"]
                and gate["selective_neurons_per_choice"] == cfg.pool_size and gate["batch_size"] == 2
                and gate["config"]["n_choices"] == cfg.n_choices,
                "Fresh CPU/CUDA fixture did not prove this exact enlarged E/I geometry")
        shutil.copytree(gate_dir, directory / "kinetic_fixture", ignore=shutil.ignore_patterns("cuda_build"))
    write(directory / "kinetic_gate.json", gate)


def worker(config_path):
    """Build the full native graph once per physical device and archived RNG seed."""
    import brian2 as br
    from decision.cuda_toolchain import build_with_verified_standard, configure_brian2cuda
    from decision.inputs import RateSchedule
    from decision.standalone_argument_readback import run_verified_argument_transport
    from decision.synaptic_precision import build_synaptic_network

    setup = read(config_path)
    directory, code, scratch = (Path(setup[k]) for k in ("directory", "code", "scratch"))
    job = read(code / "base_job.json")
    task, seed = job["tasks"][0], setup["seed"]
    geometry = native_geometry(job, task)
    protocol = protocol_for_job(job, geometry)
    tags = native_tags(geometry, protocol)
    cfg = native_config(task, seed, geometry, protocol)
    require(geometry is None or all(setup.get(name) == value for name, value in tags.items()),
            "Enlarged worker setup differs from the registered geometry or protocol")
    deadline = setup["deadline"]
    capsule = load_capsule(job, code)
    pci = physical_device(directory)
    if setup["run_kinetic_gate"]:
        kinetic_gate(directory, code, scratch, cfg, task, deadline, geometry)
    compiler = configure_brian2cuda(br)
    build = scratch / "native"
    center = incumbent(task) if geometry is None else SynapticCircuit.from_dict(geometry["center"])
    model = build_synaptic_network(
        cfg, parameters=center, backend="cuda_standalone",
        stimulus_rates_hz=RateSchedule(np.zeros((30000, 20, cfg.n_choices))),
        build_directory=build,
    )
    model.run()
    check = build_with_verified_standard(br.device, build, run=False)
    write(directory / "ready.json", dict(pci=pci, config=cfg.to_dict(), compiler=compiler,
          compile_check=check, seed_receipt=compile_seed_receipt(build, directory, cfg), **tags))
    static = (build / "static_arrays").resolve()

    def batch(mode, values, path, parameters, selected_slots):
        key = batch_identity(mode, values, parameters.to_dict(), seed, selected_slots, geometry, protocol)
        complete = path / "verified.json"
        if complete.is_file():
            if geometry is not None:
                return sized_batch_proof(path, geometry, key, protocol)
            prior = checked_batch(path)
            require(prior["key"] == key, "A checkpointed native batch identity changed")
            return prior
        attempt = path / f"attempt-{uuid4().hex}"
        attempt.mkdir(parents=True)
        evidence = np.zeros((20, 30, cfg.n_choices), dtype=np.float64)
        for slot in selected_slots:
            item = values[slot]
            if mode == "control":
                evidence[slot] = (control_evidence(item, cfg.n_choices, capsule.gain) if protocol is None else
                                  short_stimulus().control_evidence_for_protocol(item, cfg.n_choices, capsule.gain, protocol))
            else:
                evidence[slot] = capsule.evidence[item["index"]]
        if protocol is None:
            schedule = construct_schedule(evidence, capsule.gain, offset_ms=1050.)
            require(not schedule[:500].any() and not schedule[10500:].any()
                    and np.array_equal(schedule[STEPS[:-1]], (evidence*capsule.gain).transpose(1, 0, 2)),
                    "Frozen stimulus schedule or clock changed")
        else:
            schedule = short_stimulus().stimulus_schedule(evidence, capsule.gain, cfg, protocol, control=mode == "control")
        if deadline - time.monotonic() < 60:
            raise TimeoutError("Saving before the next native batch")
        receipt = attempt / "runtime_arguments.json"
        start = time.monotonic()
        run_verified_argument_transport(br.device, model.run_args(RateSchedule(schedule), parameters),
                                        receipt_path=receipt, results_directory="current_results",
                                        with_output=False)
        finish = time.monotonic()
        raw = _array_payload(model.collect())
        if geometry is None:
            validate_counts(raw, cfg.n_choices)
        else:
            validate_sized_counts(raw, cfg)
        selected = native_readout(raw, cfg, job["decision_readout"], protocol)
        activity = attempt / "activity.npz"
        raster = None
        if mode == "anchor":
            if geometry is None:
                verification = verify_anchor(dict(raw, input_evidence=evidence, gain_hz=capsule.gain), selected,
                                             dict(job, protected_anchor=setup["anchor"]["fixture"]), code,
                                             None if len(selected_slots) == 20 else selected_slots)
                write(attempt / "anchor_proof.json", verification)
            raster = attempt / "replay_raster.npz"
            np.savez_compressed(raster, **{name: values for name, values in raw.items() if name.startswith("raster")})
        dtype = np.uint8 if geometry is None else np.uint16
        np.savez_compressed(activity, pool_counts=raw["pool_counts"].astype(dtype), time_ms=raw["time_ms"],
                            input_evidence=evidence, gain_hz=capsule.gain, **selected)
        for argument in read(receipt)["arrays"]:
            if argument["kind"] == "TimedArray" and "filename" in argument:
                array = (static / argument["filename"]).resolve()
                require(array.parent == static and array.name.startswith("init_"), "Unexpected runtime argument path")
                array.unlink()
        proof = dict(key=key, activity=activity.relative_to(path).as_posix(), activity_sha256=sha(activity),
                     argument_receipt_sha256=sha(receipt), native_start=start, native_end=finish, **tags)
        if geometry is not None and raster is not None:
            proof["raster_sha256"] = sha(raster)
        if mode == "data":
            proof["rows"] = [dict(endpoint(item, selected, slot, seed), **tags) for slot, item in enumerate(values)]
        elif mode == "control":
            proof["gate"] = (dict(background_crossings=int(np.count_nonzero(~selected["timeout"])))
                             if values[0]["control"] == "background" else
                             dict(preferred=preferred_response(values, selected["choice"], cfg.n_choices,
                                  stimulus_label=("40 Hz" if protocol is None else
                                                  short_stimulus().positive_control_name(protocol)))))
        write(complete, proof)
        return proof

    seq = 0
    while time.monotonic() < deadline:
        name = directory / f"command-{seq:05d}.json"
        if not name.is_file():
            time.sleep(.15)
            continue
        command = read(name)
        if command["mode"] == "stop":
            return
        try:
            parameters = SynapticCircuit.from_dict(command["parameters"])
            if geometry is not None:
                baseline = center.to_dict()
                physical = parameters.to_dict()
                require(physical == command["parameters"]
                        and all(lo <= physical[name] <= hi for name, (lo, hi) in BOUNDS.items())
                        and all(physical[name] == value for name, value in baseline.items() if name not in
                                {*BOUNDS, "w_minus", "effective_w_plus", "effective_w_minus"}),
                        "A sized trial changed unregistered intrinsic parameters")
            elif parameters != center:
                candidate_parameters(task, command["parameters"], "expanded")
            result = [batch(command["mode"], row["items"], Path(row["path"]), parameters, row["slots"])
                      for row in command["batches"]]
            write(directory / f"result-{seq:05d}.json", dict(ok=True, records=result))
        except Exception as exc:
            write(directory / f"result-{seq:05d}.json", dict(ok=False, timed_out=isinstance(exc, TimeoutError),
                  error=f"{type(exc).__name__}: {exc}"))
            raise
        seq += 1


class NativeRunner:
    def __init__(self, code, output, deadline):
        self.code, self.root, self.deadline = Path(code), Path(output), deadline
        self.root.mkdir(parents=True, exist_ok=True)
        self.work = self.root / "sessions" / uuid4().hex
        self.work.mkdir(parents=True)
        self.scratch = Path("/kaggle/temp") / ("wang-" + self.work.name)
        self.job = read(self.code / "base_job.json")
        self.task = self.job["tasks"][0]
        self.geometry = native_geometry(self.job, self.task)
        self.protocol = protocol_for_job(self.job, self.geometry)
        self.tags = native_tags(self.geometry, self.protocol)
        self.center = incumbent(self.task).to_dict() if self.geometry is None else self.geometry["center"]
        preflight_job(self.job, self.code)
        self.plan = read(self.code / "paired_plan.json")
        coverage(self.plan["repeats"], self.task)
        if self.geometry is not None:
            seeds = {str(row["seed"]) for row in self.plan["repeats"]}
            require(set(self.plan["anchors"]) == seeds, "Every sized stream needs its own locked replay stimulus")
            for anchor in self.plan["anchors"].values():
                items = anchor["items"]
                require(len(items) == SIZED_BATCH and len({row["index"] for row in items}) == SIZED_BATCH
                        and all(0 <= row["index"] < PROTECTED[self.task]["images"]
                                and row["expected_slot"] == slot for slot, row in enumerate(items)),
                        "Sized replay requires all original physical slots and frozen evidence indices")
        self.pairs = {}
        self.initial_seeds = {row["seed"] for row in self.plan["repeats"][:3]}
        self.gpu = gpu_preflight()
        require("V12.8.93" in self.gpu["nvcc"] and len(self.gpu["gpu"].strip().splitlines()) == 2,
                "Pinned nvcc 12.8.93 and two actual CUDA devices required")
        write(self.work / "gpu_environment.json", self.gpu)
        if self.protocol is not None:
            write(self.work / "native_protocol.json", self.protocol)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        for seed in list(self.pairs):
            self._close_pair(seed)

    def _close_pair(self, seed):
        for proc in self.pairs.pop(seed)["processes"]:
            _stop(proc)
        compiled = self.scratch / str(seed)
        if compiled.exists():
            shutil.rmtree(compiled)

    def _wait(self, paths, pair):
        next_status = time.monotonic() + 45
        while not all(path.is_file() for path in paths):
            for path in paths:
                if path.is_file() and path.name.startswith("result-"):
                    result = read(path)
                    if result.get("timed_out"):
                        raise TimeoutError(result["error"])
            require(all(p.poll() is None for p in pair["processes"]), f"Native GPU worker exited. Logs in {pair['folders']}")
            if self.deadline <= time.monotonic():
                raise TimeoutError("Kaggle work window reached. Completed native batches were saved.")
            if time.monotonic() > next_status:
                sample = subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used",
                                         "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                        timeout=15, check=False)
                print("GPU progress:", sample.stdout.strip().replace("\n", " | "), flush=True)
                next_status = time.monotonic() + 45
            time.sleep(.20)
        return [read(path) for path in paths]

    def _pair(self, seed):
        if seed in self.pairs:
            return self.pairs[seed]
        first = not self.pairs and not any(self.work.glob("*/replay/approved.json"))
        if seed not in self.initial_seeds:
            for previous in list(self.pairs):
                self._close_pair(previous)
        pair = self.pairs[seed] = dict(processes=[], folders=[], sequence=0)
        anchor = self.plan["anchors"][str(seed)]
        for gpu in range(2):
            directory = self.work / str(seed) / f"gpu{gpu}"
            directory.mkdir(parents=True)
            scratch = self.scratch / str(seed) / f"gpu{gpu}"
            scratch.mkdir(parents=True)
            setup = directory / "setup.json"
            write(setup, dict(code=str(self.code), directory=str(directory), scratch=str(scratch),
                              seed=seed, deadline=self.deadline, anchor=anchor, run_kinetic_gate=first, **self.tags))
            env = worker_environment(gpu, scratch)
            env["PYTHONPATH"] = str(self.code)
            with (directory / "worker.log").open("wb") as log:
                proc = subprocess.Popen([sys.executable, "-u", "-m", __name__, "--worker", str(setup)],
                                        cwd=self.code, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
            pair["processes"].append(proc)
            pair["folders"].append(directory)
        ready = self._wait([p / "ready.json" for p in pair["folders"]], pair)
        require(len({r["pci"] for r in ready}) == 2, "GPU replicas are not on distinct physical devices")
        anchor_dir = self.work / str(seed) / "replay"
        full = list(range(20))
        specs = [dict(items=anchor["items"], slots=full, path=str(anchor_dir / f"full-{g}")) for g in range(2)]
        records = self._command(pair, "anchor", self.center, [[spec] for spec in specs])
        a, b = records[0][0], records[1][0]
        require(max(a["native_start"], b["native_start"]) < min(a["native_end"], b["native_end"]),
                "Exact CUDA replay did not overlap on the two GPUs")
        specs = [dict(spec, slots=list(range(0, 20, 2)), path=str(anchor_dir / f"masked-{g}"))
                 for g, spec in enumerate(specs)]
        masked = self._command(pair, "anchor", self.center, [[spec] for spec in specs])
        approval = dict(seed=seed, physical_devices=[r["pci"] for r in ready], **self.tags)
        if self.geometry is not None:
            cfg = native_config(self.task, seed, self.geometry, self.protocol)
            require(all(row["config"] == cfg.to_dict() and row["seed_receipt"]["seed"] == seed
                        and all(row.get(key) == value for key, value in self.tags.items()) for row in ready),
                    "Both distinct CUDA devices must compile the same sized geometry and physical seed")
            if first:
                approval["kinetic_fixture_reports"] = [sha(folder / "kinetic_gate.json") for folder in pair["folders"]]
            ma, mb = masked[0][0], masked[1][0]
            require(max(ma["native_start"], mb["native_start"]) < min(ma["native_end"], mb["native_end"]),
                    "Fresh sized masked CUDA replays did not overlap on separate devices")
            gates = [(anchor_dir / f"{name}-{gpu}", received[gpu][0])
                     for name, received in (("full", records), ("masked", masked)) for gpu in range(2)]
            datasets = [sized_anchor_arrays(path, proof, cfg) for path, proof in gates]
            approval["fresh_sized_replay"] = sized_replay_check(
                datasets, cfg, self.job["decision_readout"], specs[0]["slots"], self.protocol)
        write(anchor_dir / "approved.json", approval)
        return pair

    def _command(self, pair, mode, parameters, groups):
        n = pair["sequence"]
        paths = []
        for folder, group in zip(pair["folders"], groups, strict=True):
            write(folder / f"command-{n:05d}.json", dict(mode=mode, parameters=parameters, batches=group))
            paths.append(folder / f"result-{n:05d}.json")
        results = self._wait(paths, pair)
        for row in results:
            if not row["ok"]:
                if row.get("timed_out"):
                    raise TimeoutError(row["error"])
                raise RuntimeError(row["error"])
        pair["sequence"] += 1
        return [row["records"] for row in results]

    def _control_specs(self, folder):
        return [dict(items=self.job["native_plan"]["batches"][gpu]["items"], slots=list(range(SIZED_BATCH)),
                     path=str(folder / f"control-{gpu}")) for gpu in range(2)]

    def _cached_sized_repeat(self, folder, result, record, parameters, protocol=None):
        seed = record["seed"]
        require(result["seed"] == seed and all(result.get(key) == value for key, value in self.tags.items()),
                "Cached repeat belongs to another sized geometry or seed")
        controls = [sized_batch_proof(Path(spec["path"]), self.geometry,
                    batch_identity("control", spec["items"], parameters, seed, spec["slots"], self.geometry, protocol),
                    protocol)["gate"]
                    for spec in self._control_specs(folder)]
        passed = controls[0]["background_crossings"] <= 1 and controls[1]["preferred"]["eligible"]
        require(result["controls"] == controls and result["eligible"] is passed,
                "Cached exact sized nominal controls changed")
        if not passed:
            require(result["rows"] == [], "A nominally ineligible sized repeat cannot contain scored choices")
            return
        verified = [sized_batch_proof(folder / f"batch-{i:04d}", self.geometry,
                    batch_identity("data", items, parameters, seed, list(range(SIZED_BATCH)), self.geometry, protocol),
                    protocol)
                    for i, items in enumerate(record["batches"])]
        require(result["rows"] == [row for proof in (*verified[::2], *verified[1::2]) for row in proof["rows"]],
                "Cached sized endpoint rows changed")

    def run(self, parameters, repeat_ids):
        rows = []
        identity = trial_identity(parameters, self.geometry, self.protocol)
        if self.geometry is not None:
            repeat_ids = tuple(repeat_ids)
            require(bool(repeat_ids) and len(set(repeat_ids)) == len(repeat_ids)
                    and all(type(repeat) is int and 0 <= repeat < len(self.plan["repeats"]) for repeat in repeat_ids),
                    "Sized evaluations require distinct registered physical repeats")
        for repeat in repeat_ids:
            record = self.plan["repeats"][repeat]
            folder = self.root / "trials" / identity / f"repeat-{repeat:02d}"
            cached = folder / "complete.json"
            if cached.is_file():
                result = read(cached)
                require(result["identity"] == identity and result["repeat"] == repeat,
                        "Native repeat checkpoint belongs to another circuit")
                if self.geometry is not None:
                    self._cached_sized_repeat(folder, result, record, parameters, self.protocol)
                elif result["eligible"]:
                    verified = [checked_batch(folder / f"batch-{i:04d}") for i in range(len(record["batches"]))]
                    require(result["rows"] == [row for proof in (*verified[::2], *verified[1::2])
                                               for row in proof["rows"]], "Cached endpoint rows changed")
            else:
                print(f"Native {self.task} {identity[:12]} repeat {repeat}, seed {record['seed']}", flush=True)
                pair = self._pair(record["seed"])
                specs = self._control_specs(folder)
                controls = self._command(pair, "control", parameters, [[spec] for spec in specs])
                background, preferred = [r[0]["gate"] for r in controls]
                eligible = background["background_crossings"] <= 1 and preferred["preferred"]["eligible"]
                measured = []
                if eligible:
                    specs = [dict(items=items, slots=list(range(20)), path=str(folder / f"batch-{i:04d}"))
                             for i, items in enumerate(record["batches"])]
                    measured = self._command(pair, "data", parameters, [specs[0::2], specs[1::2]])
                result = dict(identity=identity, repeat=repeat, eligible=eligible, controls=[background, preferred],
                              rows=[item for dev in measured for batch in dev for item in batch["rows"]])
                if self.geometry is not None:
                    result.update(seed=record["seed"], **self.tags)
                write(cached, result)
            if not result["eligible"]:
                return None
            counts = Counter(row["index"] for row in result["rows"] if row["repeat"] == repeat)
            require(counts == dict.fromkeys(range(PROTECTED[self.task]["images"]), 1),
                    "Native trial has missing or duplicate original images")
            if self.geometry is not None:
                for row in result["rows"]:
                    require(row["native_seed"] == record["seed"] and row["slot"] == row["expected_slot"]
                            and all(row.get(key) == value for key, value in self.tags.items()),
                            "Sized endpoint does not bind the physical stream and geometry")
            rows.extend(result["rows"])
        return rows


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, type=Path)
    worker(parser.parse_args().worker)
