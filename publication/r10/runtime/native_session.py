"""Reusable full-neuron Wang CUDA session with auditable resumable datasets.

Importing this module never imports Brian or starts a simulation. GPU work is
performed only by ``run_dataset`` when a required raw batch is not cached.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256, file_digest
from pathlib import Path
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

COMMIT = "2e50fdf21b609fc3668b2eb6e2a3c6c4a34c5171"
ADAPTER = "causal_unit_neuron_psychometric_v1"
ENGINE_SCHEMA = "unit_Wang_compile_once_native_session_v1"
BATCH_SIZE = 128
DT_MS = .1
DURATION_MS = 3000.


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def file_sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def identity_sha(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(20):
            try:
                os.replace(name, path)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(.05)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def relative_path(root, text):
    """Resolve only a user-independent relative dataset component."""
    text = str(text).replace("\\", "/")
    pieces = text.split("/")
    if not text or any(not p or p in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", p) for p in pieces):
        raise ValueError("Use a nonempty safe relative dataset label/id")
    root = Path(root).resolve()
    result = root.joinpath(*pieces).resolve()
    if result == root or not result.is_relative_to(root):
        raise ValueError("Dataset path escapes output root")
    return result


@contextmanager
def dataset_lock(path):
    """OS lock is automatically released after a crash or interrupted kernel."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if path.stat().st_size == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("This native dataset is already in use") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def batches_for(image_ids, batch_size=BATCH_SIZE):
    if batch_size != BATCH_SIZE:
        raise ValueError("The registered native graph uses B128")
    ids = list(image_ids)
    if not ids or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 0 for v in ids):
        raise ValueError("Unique nonnegative integer image IDs are required")
    ids = list(map(int, ids))
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated image IDs are not additional native repetitions")
    output = []
    part = ids[:88]
    pad = 88 - len(part)
    output.append(dict(image_indices=[-1] * 40 + part + [-1] * pad,
                       phase=["background"] * 20 + ["preferred"] * 20 + ["data"] * len(part) + ["padding"] * pad))
    for offset in range(88, len(ids), BATCH_SIZE):
        part = ids[offset:offset + BATCH_SIZE]
        pad = BATCH_SIZE - len(part)
        output.append(dict(image_indices=part + [-1] * pad, phase=["data"] * len(part) + ["padding"] * pad))
    return output


def native_seed(seed_base, repeat, batch):
    values = (seed_base, repeat, batch)
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 0 for v in values):
        raise ValueError("Seed base, repeat and batch must be nonnegative integers")
    seed = int(seed_base) + int(repeat) * 100003 + int(batch) * 101
    if not 0 <= seed < 2**32:
        raise ValueError("Actual runtime seed exceeds the unsigned32-bit native domain")
    return seed


def wrap_runtime_seed(original, compile_seed):
    pattern = r"random_number_buffer\.set_seed\(\s*(\d+)ULL\s*\)\s*;"
    if re.findall(pattern, original) != [str(compile_seed)]:
        raise RuntimeError("Generated CUDA source has an unexpected RNG initialization")
    expression = ('std::strtoull(std::getenv("WANG_NATIVE_SEED") ? std::getenv("WANG_NATIVE_SEED") : "'
                  + str(compile_seed) + '", nullptr, 10)')
    replacement = ('{ const unsigned long long research_runtime_seed = ' + expression
                   + '; random_number_buffer.set_seed(research_runtime_seed); std::cout << "NATIVE_RNG_SEED "'
                     ' << research_runtime_seed << std::endl; }')
    modified, count = re.subn(pattern, replacement, original)
    if count != 1 or modified == original:
        raise RuntimeError("Runtime seed wrapper must replace exactly one seed literal")
    return "#include <cstdlib>\n#include <iostream>\n" + modified


class NativeSession:
    def __init__(self, source: Path, output: Path, task: str):
        self.source = Path(source).resolve()
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        if task not in ("3class", "4class"):
            raise ValueError("Expected3class or4class")
        self.task = task
        self.k = int(task[0])
        self.registration_path = self.source / "run_registration.json"
        self.registration = read_json(self.registration_path)
        if self.registration["source_commit"] != COMMIT:
            raise RuntimeError("Frozen unit-input source commit changed")
        self.source_files = dict(self.registration["source_members_sha256"])
        for name, digest in self.source_files.items():
            path = self.source.joinpath(*name.replace("\\", "/").split("/")).resolve()
            if not path.is_relative_to(self.source) or file_sha(path) != digest:
                raise RuntimeError("Frozen native source member changed: " + name)
        self.spec = self.registration["tasks"][task]
        if self.spec["total_neurons"] != self.k * 1000 or self.spec["pool_size"] != self.k * 120:
            raise RuntimeError("Full native model sizes changed")
        if not self.registration["all_neuron_coefficients_one"] or self.registration["Gaussian_sigma_hz"] != 0:
            raise RuntimeError("The registered source is not unit-neuron pure-Poisson input")
        if self.registration.get("Softmax_temperature") != 1 or self.registration.get("bias") != 0:
            raise RuntimeError("Frozen Softmax temperature/bias changed")
        sys.path.insert(0, str(self.source))
        from unit_causal_generator import load_capsule, bin_rates, materialize_schedule, OUTPUT_TICK_EDGES
        from decision.inputs import RateSchedule
        from decision.config import WangConfig
        from decision.synaptic_precision import SynapticCircuit
        for module_name, module in list(sys.modules.items()):
            if module_name == "unit_causal_generator" or module_name == "decision" or module_name.startswith("decision."):
                origin = getattr(module, "__file__", None)
                if origin and origin.endswith(".py"):
                    relative = ("unit_causal_generator.py" if module_name == "unit_causal_generator" else
                                "decision/__init__.py" if module_name == "decision" else module_name.replace(".", "/") + ".py")
                    if relative in self.source_files and file_sha(origin) != self.source_files[relative]:
                        raise RuntimeError("An already imported native module differs from the frozen source: " + module_name)
        self.RateSchedule = RateSchedule
        self.SynapticCircuit = SynapticCircuit
        self.bin_rates = bin_rates
        self.materialize_schedule = materialize_schedule
        self.edges = np.asarray(OUTPUT_TICK_EDGES, dtype=np.int64)
        self.cap = load_capsule(self.source / "inputs" / (task + ".npz"))
        if (not bool(self.cap["all_neuron_coefficients_one"]) or not bool(self.cap["bias_is_zero"])
                or float(self.cap["softmax_temperature"]) != 1. or float(self.cap["default_sigma_hz"]) != 0.
                or int(self.cap["native_total_neurons"]) != self.k * 1000
                or int(self.cap["native_pool_size"]) != self.k * 120
                or self.cap["rate_adapter"].item() != ADAPTER):
            raise RuntimeError("Frozen input capsule invariants changed")
        pools = self.source / "inputs" / (task + "_pools.npz")
        if file_sha(pools) != self.cap["selected_pools_sha256"].item():
            raise RuntimeError("Physical selected-neuron pools differ from their capsule")
        self.config = WangConfig(self.k, batch_size=BATCH_SIZE, dt_ms=DT_MS, duration_ms=DURATION_MS,
            stim_on_ms=50., stim_off_ms=566.7, seed=int(self.spec["seed_base"]), total_neurons=self.k * 1000)
        self.engine_identity = dict(schema=ENGINE_SCHEMA, source_commit=COMMIT, task=task,
            runtime_module_sha256=file_sha(__file__), native_registration_sha256=file_sha(self.registration_path),
            source_members_sha256=self.source_files, config=self.config.to_dict(),
            input_capsule_sha256=file_sha(self.source / "inputs" / (task + ".npz")),
            selected_pools_sha256=file_sha(pools))
        self.model = None
        self.br = None
        self.executable_sha256 = None
        self.compile_receipt = None
        self.build = None
        self.compile_elapsed_s = None

    def canonical_parameters(self, parameters):
        if not isinstance(parameters, dict):
            raise TypeError("Circuit parameters must be a dictionary")
        allowed = set(self.SynapticCircuit.__dataclass_fields__)
        derived = {"w_minus", "effective_w_plus", "effective_w_minus"}
        unknown = set(parameters) - allowed - derived
        if unknown:
            raise ValueError("Unknown circuit parameters: " + ", ".join(sorted(unknown)))
        # from_dict reads only dataclass fields. Stale derived weights are
        # deliberately recomputed from the actual new intrinsic parameters.
        result = self.SynapticCircuit.from_dict(parameters)
        return result, result.to_dict()

    def _schedule(self, batch, mu0):
        ids = np.asarray(batch["image_indices"], dtype=np.int64)
        phases = np.asarray(batch["phase"])
        values = self.materialize_schedule(self.cap, ids, dose_scale=mu0)
        preferred = np.flatnonzero(phases == "preferred")
        if len(preferred):
            values[self.edges[0]:self.edges[-1], preferred] = 40.
            for j, slot in enumerate(preferred):
                values[self.edges[0]:self.edges[-1], slot, j % self.k] = 240.
        return self.RateSchedule(values, dt_ms=DT_MS)

    def prepare(self):
        """Compile once. Called lazily only when an uncached native batch exists."""
        if self.model is not None:
            return
        started = time.monotonic()
        import brian2 as br
        import brian2cuda  # noqa: F401 -- registers CUDA standalone device
        from decision.synaptic_precision import build_synaptic_network
        if br.__version__ != "2.10.1":
            raise RuntimeError("Expected the pinned Brian2==2.10.1 runtime")
        br.prefs.devices.cuda_standalone.cuda_backend.gpu_id = 0
        br.prefs.devices.cpp_standalone.extra_make_args_unix = ["-j2"]
        p, _ = self.canonical_parameters(self.spec["candidates"][0]["parameters"])
        first = self.spec["batches"][0]
        initial = self._schedule(first, float(self.spec["candidates"][0]["mu0"]))
        # Only this session's own scratch directory may be rebuilt. A process
        # restart recompiles, then reuses the already verified raw checkpoints.
        scratch = (Path("/kaggle/temp") / ("unit_bo_r3_" + identity_sha(str(self.output))[:16])).resolve()
        scratch.mkdir(parents=True, exist_ok=True)
        build = (scratch / ("build_" + self.task)).resolve()
        if not build.is_relative_to(scratch) or build == scratch:
            raise RuntimeError("Unsafe native build directory")
        if build.exists():
            shutil.rmtree(build)
        build.mkdir()
        compile_root = self.output / "_compile_receipts"
        compile_root.mkdir(exist_ok=True)
        generation = 0
        while (compile_root / ("generation_" + str(generation).zfill(3))).exists():
            generation += 1
        proof = compile_root / ("generation_" + str(generation).zfill(3))
        proof.mkdir()
        print("NATIVE_COMPILING " + json.dumps(dict(task=self.task, neurons=self.k * 1000, batch_size=BATCH_SIZE)), flush=True)
        model = build_synaptic_network(self.config, parameters=p, backend="cuda_standalone", stimulus_rates_hz=initial,
            build_directory=build, monitor_state=False, implementation="population_exact")
        model.run()
        br.device.build(directory=str(build), compile=False, run=False)
        main = build / "main.cu"
        original = main.read_text()
        modified = wrap_runtime_seed(original, self.config.seed)
        (proof / "generated_main_original.cu").write_text(original, encoding="utf-8")
        (proof / "generated_main_runtime_seed.cu").write_text(modified, encoding="utf-8")
        main.write_text(modified)
        with (proof / "compile.log").open("w", encoding="utf-8") as stream:
            subprocess.run(["make", "-j2"], cwd=build, stdout=stream, stderr=subprocess.STDOUT, check=True)
        binary = build / "main"
        if not binary.is_file():
            raise RuntimeError("CUDA build did not produce the native executable")
        receipt = dict(status="compiled_not_executed", created_at_utc=now(), config=self.config.to_dict(),
            engine_identity_sha256=identity_sha(self.engine_identity), elapsed_s=time.monotonic() - started,
            executable_sha256=file_sha(binary), original_main_sha256=file_sha(proof / "generated_main_original.cu"),
            runtime_seed_main_sha256=file_sha(proof / "generated_main_runtime_seed.cu"),
            rng_seed_replacement_count=1, neural_equations_templates_unchanged=True,
            source_manifest_sha256=file_sha(self.registration_path), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            brian2_version=br.__version__, logical_gpu_id=0)
        write_json(proof / "compile_receipt.json", receipt)
        self.br = br
        self.model = model
        self.build = build
        self.executable_sha256 = receipt["executable_sha256"]
        self.compile_receipt = proof / "compile_receipt.json"
        self.compile_elapsed_s = receipt["elapsed_s"]

    def _check_raw(self, path, batch, seed, repeat, parameters, mu0, schedule, dataset_identity):
        """Verify a cached raw batch before it can count toward any repetition."""
        with np.load(path, allow_pickle=False) as a:
            counts = a["pool_counts"]
            if counts.dtype != np.uint16 or counts.shape != (BATCH_SIZE, self.k, 30000):
                raise RuntimeError("Saved native counts have incorrect shape/type")
            if counts.min() < 0 or counts.max() > self.config.pool_size:
                raise RuntimeError("Saved native pool counts exceed physical population size")
            np.testing.assert_allclose(a["time_ms"], np.arange(30000) * DT_MS, atol=1e-9, rtol=0)
            np.testing.assert_array_equal(a["image_indices_0"], batch["image_indices"])
            np.testing.assert_array_equal(a["phase"], batch["phase"])
            np.testing.assert_array_equal(a["input_rate_tick_edges"], self.edges)
            if (int(a["seed"]) != seed or int(a["repeat"]) != repeat or int(a["pool_size"]) != self.config.pool_size
                    or int(a["compiled_executable_reported_seed"]) != seed
                    or float(a["mu0"]) != mu0 or json.loads(a["parameters_json"].item()) != parameters
                    or a["input_schedule_sha256"].item() != schedule.sha256
                    or a["dataset_identity_sha256"].item() != dataset_identity
                    or a["causal_input_adapter"].item() != ADAPTER):
                raise RuntimeError("Cached batch does not match its frozen dataset identity")
            bins = np.stack([schedule.rates_hz[tick] for tick in self.edges[:-1]], axis=1)
            np.testing.assert_array_equal(a["input_bin_rates_hz"], bins)
            return dict(executable_sha256=a["executable_sha256"].item(),
                        compile_receipt_sha256=a["compile_receipt_sha256"].item(),
                        runtime_s=float(a["runtime_s"]))

    def _run_native_batch(self, path, batch, seed, repeat, parameters_object, parameters, mu0, schedule, dataset_identity):
        self.prepare()
        started = time.monotonic()
        relative = "results_" + identity_sha(dict(dataset=dataset_identity, name=path.name))[:24]
        run_dir = (self.build / relative).resolve()
        if not run_dir.is_relative_to(self.build) or run_dir == self.build:
            raise RuntimeError("Unsafe native result directory")
        if run_dir.exists():
            shutil.rmtree(run_dir)
        os.environ["WANG_NATIVE_SEED"] = str(seed)
        self.br.device.run(directory=str(self.build), results_directory=relative,
            run_args=self.model.run_args(schedule, parameters_object), with_output=False)
        stdout = (run_dir / "stdout.txt").read_text()
        if re.findall(r"NATIVE_RNG_SEED (\d+)", stdout) != [str(seed)]:
            raise RuntimeError("Native executable did not report the exact requested RNG seed")
        result = self.model.collect()
        counts = np.asarray(result["pool_counts"])
        clock = np.asarray(result["time_ms"])
        if counts.shape != (BATCH_SIZE, self.k, 30000) or counts.min() < 0 or counts.max() > self.config.pool_size:
            raise RuntimeError("Native counts have incorrect full-population dimensions")
        np.testing.assert_allclose(clock, np.arange(30000) * DT_MS, rtol=0, atol=1e-9)
        bins = np.stack([schedule.rates_hz[tick] for tick in self.edges[:-1]], axis=1)
        runtime = time.monotonic() - started
        temp = path.with_name(path.name + ".part")
        with temp.open("wb") as stream:
            np.savez_compressed(stream, pool_counts=counts.astype(np.uint16), time_ms=clock,
                image_indices_0=np.asarray(batch["image_indices"], dtype=np.int64), phase=np.asarray(batch["phase"]),
                seed=np.array(seed, dtype=np.int64), repeat=np.array(repeat, dtype=np.int64), pool_size=np.array(self.config.pool_size),
                parameters_json=np.array(json.dumps(parameters, sort_keys=True)), mu0=np.array(mu0), input_bin_rates_hz=bins,
                input_schedule_sha256=np.array(schedule.sha256), input_rate_tick_edges=self.edges, causal_input_adapter=np.array(ADAPTER),
                executable_sha256=np.array(self.executable_sha256), compiled_executable_reported_seed=np.array(seed, dtype=np.int64),
                dataset_identity_sha256=np.array(dataset_identity), compile_receipt_sha256=np.array(file_sha(self.compile_receipt)),
                runtime_s=np.array(runtime), source_commit=np.array(COMMIT), all_neuron_coefficients_one=np.array(True), Gaussian_sigma_hz=np.array(0.))
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
        shutil.rmtree(run_dir)
        return dict(executable_sha256=self.executable_sha256, compile_receipt_sha256=file_sha(self.compile_receipt), runtime_s=runtime)

    def run_dataset(self, candidate_id: str, parameters: dict, mu0: float, image_ids: list[int],
                    repeat_ids: list[int], seed_base: int, label: str) -> Path:
        """Run missing real batches, or return a fully reverified checkpoint."""
        folder = relative_path(relative_path(self.output, label), candidate_id)
        folder.mkdir(parents=True, exist_ok=True)
        p, canonical = self.canonical_parameters(parameters)
        if isinstance(mu0, bool) or np.ndim(mu0) or not math.isfinite(float(mu0)) or float(mu0) <= 0:
            raise ValueError("Positive physical task-wide input gain required")
        mu0 = float(mu0)
        batches = batches_for(image_ids)
        ids = list(map(int, image_ids))
        if max(ids) >= len(self.cap["source_id"]):
            raise ValueError("Image ID exceeds frozen task capsule")
        repeats = list(repeat_ids)
        if not repeats or len(set(repeats)) != len(repeats):
            raise ValueError("Repeat IDs must be nonempty and unique")
        for repeat in repeats:
            for bi in range(len(batches)):
                native_seed(seed_base, repeat, bi)
        repeats = list(map(int, repeats))
        # Validate all physical input rates before compilation or a save occurs.
        self.bin_rates(self.cap, np.asarray(ids, dtype=np.int64), dose_scale=mu0)
        identity = dict(engine=self.engine_identity, candidate_id=str(candidate_id), label=str(label), mu0=mu0,
            parameters=canonical, image_indices=ids, repeat_ids=repeats, seed_base=int(seed_base), batches=batches)
        digest = identity_sha(identity)
        manifest_path = folder / "dataset_manifest.json"
        with dataset_lock(self.output / "native_session.lock"), dataset_lock(folder / "native.lock"):
            if manifest_path.exists():
                prior = read_json(manifest_path)
                if prior.get("dataset_identity_sha256") != digest:
                    raise RuntimeError("Existing native dataset belongs to different source/config/parameters/IDs/seeds")
            else:
                prior = dict(batches=[])
            by_name = {r["name"]: r for r in prior.get("batches", [])}
            expected_names = ["r" + str(r).zfill(2) + "_b" + str(b).zfill(2) for r in repeats for b in range(len(batches))]
            if len(by_name) != len(prior.get("batches", [])) or not set(by_name).issubset(expected_names):
                raise RuntimeError("Existing native manifest has unexpected or repeated raw batches")
            verified_names = set()
            manifest = dict(schema="unit_Wang_native_dataset_v1", status="running", task=self.task, candidate_id=str(candidate_id),
                label=str(label), config=dict(self.config.to_dict(), w_plus=canonical["w_plus"], w_minus=canonical["w_minus"]),
                pool_size=self.config.pool_size, mu0=mu0, parameters=canonical, source_commit=COMMIT,
                image_indices=ids, repeat_ids=repeats, seed_base=int(seed_base), dataset_identity_sha256=digest,
                engine_identity=self.engine_identity, source_members_sha256=self.source_files,
                source_manifest_sha256=file_sha(self.registration_path), batches=[by_name[n] for n in expected_names if n in by_name],
                created_at_utc=prior.get("created_at_utc", now()),
                all_neuron_coefficients_one=True, Gaussian_sigma_hz=0, Softmax_temperature=1, bias=0,
                actual_repeats_per_image=len(repeats), final_fit_accepted=False)
            try:
                for repeat in repeats:
                    for bi, batch in enumerate(batches):
                        name = "r" + str(repeat).zfill(2) + "_b" + str(bi).zfill(2)
                        path = folder / (name + ".npz")
                        seed = native_seed(seed_base, repeat, bi)
                        schedule = self._schedule(batch, mu0)
                        prior_receipt = by_name.get(name)
                        if prior_receipt is not None:
                            if not path.is_file() or file_sha(path) != prior_receipt["raw_sha256"]:
                                raise RuntimeError("Existing checkpoint raw batch is missing or corrupted")
                            proof = self._check_raw(path, batch, seed, repeat, canonical, mu0, schedule, digest)
                            if prior_receipt["seed"] != seed or prior_receipt["input_sha256"] != schedule.sha256:
                                raise RuntimeError("Checkpoint receipt differs from current seed or input")
                            cached = True
                            orphan = False
                        elif path.exists():
                            # A crash after the atomic raw rename but before the
                            # manifest commit is recoverable without another run.
                            proof = self._check_raw(path, batch, seed, repeat, canonical, mu0, schedule, digest)
                            cached = True
                            orphan = True
                        else:
                            proof = self._run_native_batch(path, batch, seed, repeat, p, canonical, mu0, schedule, digest)
                            cached = False
                            orphan = False
                        receipt = dict(name=name, raw_file=path.name, raw_sha256=file_sha(path), repeat=repeat, batch=bi, seed=seed,
                            compiled_executable_reported_seed=seed, input_sha256=schedule.sha256,
                            data_images=int(np.sum(np.asarray(batch["phase"]) == "data")), **proof)
                        if orphan:
                            receipt["recovered_atomic_raw_checkpoint"] = True
                        by_name[name] = receipt
                        verified_names.add(name)
                        # Keep hashes of not-yet-rechecked prior batches during
                        # recovery. An interruption must never erase their
                        # original integrity receipts.
                        manifest["batches"] = [by_name[n] for n in expected_names if n in by_name]
                        manifest["updated_at_utc"] = now()
                        write_json(manifest_path, manifest)
                        print("NATIVE_PROGRESS " + json.dumps(dict(task=self.task, candidate_id=str(candidate_id), label=str(label),
                            repeat=repeat, batch=bi, completed=len(verified_names), total=len(repeats) * len(batches),
                            cached=cached, seconds=round(proof["runtime_s"], 3))), flush=True)
                        del schedule
                actual_seeds = [r["seed"] for r in manifest["batches"]]
                if len(actual_seeds) != len(set(actual_seeds)):
                    raise RuntimeError("Native seed collision within dataset")
                for repeat in repeats:
                    covered = []
                    for receipt in manifest["batches"]:
                        if receipt["repeat"] != repeat:
                            continue
                        batch = batches[receipt["batch"]]
                        covered.extend(x for x in batch["image_indices"] if x >= 0)
                    if sorted(covered) != sorted(ids):
                        raise RuntimeError("Native per-repeat coverage differs from requested images")
                manifest.update(status="complete_verified", completed_at_utc=now(), actual_native_executable_runs=len(manifest["batches"]),
                    all_registered_images_covered=True, all_image_coverage_verified=(sorted(ids) == list(range(len(self.cap["source_id"])))),
                    independent_seeds_across_repeats_and_batches=True,
                    seed_policy="Distinct runtime seeds within dataset; supplied equal pilot seed bases across different parameter candidates are paired common random numbers, not extra independent repeats.")
                write_json(manifest_path, manifest)
                return folder
            except Exception as exc:
                manifest.update(status="failed", failure_at_utc=now(), failure_type=type(exc).__name__, failure_message=str(exc))
                write_json(manifest_path, manifest)
                raise
