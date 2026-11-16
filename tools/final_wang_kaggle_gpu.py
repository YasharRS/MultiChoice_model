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
from behavioral.research.final_wang_native import (
    PROTECTED, STEPS, candidate_parameters, incumbent, load_archive, load_capsule,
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
    cfg = WangConfig(int(task[0]), batch_size=20, seed=seed, stim_on_ms=50., stim_off_ms=1050.)
    deadline = setup["deadline"]
    capsule = load_capsule(job, code)
    pci = physical_device(directory)
    if setup["run_kinetic_gate"]:
        validation = code / "validation_evidence" / "protected_kinetics"
        with (directory / "kinetic_gate.log").open("wb") as stream:
            subprocess.run([sys.executable, "-u", "-m", "decision.protected_kinetic_validation",
                            "--output", str(scratch / "gate"), "--reference", str(validation),
                            "--k", task[0]], stdout=stream, stderr=subprocess.STDOUT,
                           check=True, timeout=max(1, min(1200, deadline - time.monotonic())))
        gate = read(scratch / "gate" / "report.json")
        require(gate["passed"], "The protected CPU/CUDA fixture failed")
        write(directory / "kinetic_gate.json", gate)
    compiler = configure_brian2cuda(br)
    build = scratch / "native"
    center = incumbent(task)
    model = build_synaptic_network(
        cfg, parameters=center, backend="cuda_standalone",
        stimulus_rates_hz=RateSchedule(np.zeros((30000, 20, cfg.n_choices))),
        build_directory=build,
    )
    model.run()
    check = build_with_verified_standard(br.device, build, run=False)
    write(directory / "ready.json", dict(pci=pci, config=cfg.to_dict(), compiler=compiler,
          compile_check=check, seed_receipt=compile_seed_receipt(build, directory, cfg)))
    static = (build / "static_arrays").resolve()

    def batch(mode, values, path, parameters, selected_slots):
        key = digest(dict(mode=mode, values=values, parameters=parameters.to_dict(), seed=seed,
                          slots=selected_slots))
        complete = path / "verified.json"
        if complete.is_file():
            prior = checked_batch(path)
            require(prior["key"] == key, "A checkpointed native batch identity changed")
            return prior
        attempt = path / f"attempt-{uuid4().hex}"
        attempt.mkdir(parents=True)
        evidence = np.zeros((20, 30, cfg.n_choices), dtype=np.float64)
        for slot in selected_slots:
            item = values[slot]
            evidence[slot] = (control_evidence(item, cfg.n_choices, capsule.gain)
                              if mode == "control" else capsule.evidence[item["index"]])
        schedule = construct_schedule(evidence, capsule.gain, offset_ms=1050.)
        require(not schedule[:500].any() and not schedule[10500:].any()
                and np.array_equal(schedule[STEPS[:-1]], (evidence*capsule.gain).transpose(1, 0, 2)),
                "Frozen stimulus schedule or clock changed")
        if deadline - time.monotonic() < 60:
            raise TimeoutError("Saving before the next native batch")
        receipt = attempt / "runtime_arguments.json"
        start = time.monotonic()
        run_verified_argument_transport(br.device, model.run_args(RateSchedule(schedule), parameters),
                                        receipt_path=receipt, results_directory="current_results",
                                        with_output=False)
        finish = time.monotonic()
        raw = _array_payload(model.collect())
        validate_counts(raw, cfg.n_choices)
        rates = causal_rates(raw["pool_counts"], dt_ms=.1, pool_size=240, window_ms=50)
        selected = apply_policy(rates, raw["time_ms"], job["decision_readout"], window_ms=1000.)
        activity = attempt / "activity.npz"
        if mode == "anchor":
            verification = verify_anchor(dict(raw, input_evidence=evidence, gain_hz=capsule.gain), selected,
                                         dict(job, protected_anchor=setup["anchor"]["fixture"]), code,
                                         None if len(selected_slots) == 20 else selected_slots)
            write(attempt / "anchor_proof.json", verification)
            np.savez_compressed(attempt / "replay_raster.npz",
                                **{name: values for name, values in raw.items() if name.startswith("raster")})
        np.savez_compressed(activity, pool_counts=raw["pool_counts"].astype(np.uint8), time_ms=raw["time_ms"],
                            input_evidence=evidence, gain_hz=capsule.gain, **selected)
        for argument in read(receipt)["arrays"]:
            if argument["kind"] == "TimedArray" and "filename" in argument:
                array = (static / argument["filename"]).resolve()
                require(array.parent == static and array.name.startswith("init_"), "Unexpected runtime argument path")
                array.unlink()
        proof = dict(key=key, activity=activity.relative_to(path).as_posix(), activity_sha256=sha(activity),
                     argument_receipt_sha256=sha(receipt), native_start=start, native_end=finish)
        if mode == "data":
            proof["rows"] = [endpoint(item, selected, slot, seed) for slot, item in enumerate(values)]
        elif mode == "control":
            proof["gate"] = (dict(background_crossings=int(np.count_nonzero(~selected["timeout"])))
                             if values[0]["control"] == "background" else
                             dict(preferred=preferred_response(values, selected["choice"], cfg.n_choices)))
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
            if parameters != center:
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
        self.center = incumbent(self.task).to_dict()
        preflight_job(self.job, self.code)
        self.plan = read(self.code / "paired_plan.json")
        coverage(self.plan["repeats"], self.task)
        self.pairs = {}
        self.initial_seeds = {row["seed"] for row in self.plan["repeats"][:3]}
        self.gpu = gpu_preflight()
        require("V12.8.93" in self.gpu["nvcc"] and len(self.gpu["gpu"].strip().splitlines()) == 2,
                "Pinned nvcc 12.8.93 and two actual CUDA devices required")
        write(self.work / "gpu_environment.json", self.gpu)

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
                              seed=seed, deadline=self.deadline, anchor=anchor, run_kinetic_gate=first))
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
        self._command(pair, "anchor", self.center, [[spec] for spec in specs])
        write(anchor_dir / "approved.json", dict(seed=seed, physical_devices=[r["pci"] for r in ready]))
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

    def run(self, parameters, repeat_ids):
        rows = []
        identity = digest(parameters)
        for repeat in repeat_ids:
            record = self.plan["repeats"][repeat]
            folder = self.root / "trials" / identity / f"repeat-{repeat:02d}"
            cached = folder / "complete.json"
            if cached.is_file():
                result = read(cached)
                require(result["identity"] == identity and result["repeat"] == repeat,
                        "Native repeat checkpoint belongs to another circuit")
                if result["eligible"]:
                    verified = [checked_batch(folder / f"batch-{i:04d}") for i in range(len(record["batches"]))]
                    require(result["rows"] == [row for proof in (*verified[::2], *verified[1::2])
                                               for row in proof["rows"]], "Cached endpoint rows changed")
            else:
                print(f"Native {self.task} {identity[:12]} repeat {repeat}, seed {record['seed']}", flush=True)
                pair = self._pair(record["seed"])
                specs = [dict(items=self.job["native_plan"]["batches"][g]["items"], slots=list(range(20)),
                              path=str(folder / f"control-{g}")) for g in range(2)]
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
                write(cached, result)
            if not result["eligible"]:
                return None
            counts = Counter(row["index"] for row in result["rows"] if row["repeat"] == repeat)
            require(counts == dict.fromkeys(range(PROTECTED[self.task]["images"]), 1),
                    "Native trial has missing or duplicate original images")
            rows.extend(result["rows"])
        return rows


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, type=Path)
    worker(parser.parse_args().worker)
