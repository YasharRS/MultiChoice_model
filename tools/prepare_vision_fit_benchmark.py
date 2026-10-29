"""Prepare an independent, bounded fitting diagnostic.

The three submitted evaluations and their scientific source ZIP remain unchanged.
This builder never authenticates or submits remote work.
"""
from __future__ import annotations

import argparse
import ast
import base64
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


EXECUTE = r'''import importlib.util, threading, subprocess, time, shutil, csv, traceback
import numpy as np
import psutil
from PIL import Image
from vision.config import TASKS, resolve_roots
from vision.data import task_manifests
from vision.model import VisionModel
from vision.preprocessing import S1Transform
from vision.checkpoints import file_sha256, load_evaluation_checkpoint, state_sha256
from vision.workflow import extract_features, _manifest_fingerprint

phase = "preparing"
telemetry_stop = threading.Event()
BENCH_ROOT = WORKING / "fit_benchmark"
BENCH_ROOT.mkdir(exist_ok=True)
def save_diagnostic(status, **fields):
    job_manifest.update(status=status, diagnostic=True, **fields)
    save_job_manifest()

def resource_loop():
    psutil.cpu_percent()
    while not telemetry_stop.wait(10):
        stamp = datetime.now(timezone.utc).isoformat()
        try:
            query = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=True)
            gpus = []
            for row in csv.reader(query.stdout.splitlines()):
                i, u, used, total = [int(part.strip()) for part in row]
                gpus.append(dict(i=i, u=u, m=used * 1024**2, t=total * 1024**2))
            sample = dict(at=stamp, g=gpus)
            (BENCH_ROOT / "gpu_latest.json").write_text(json.dumps(sample))
            print("BENCH_GPU " + json.dumps(sample, separators=(",", ":")), flush=True)
        except Exception as exc:
            print("BENCH_GPU_UNAVAILABLE " + type(exc).__name__, flush=True)
        print("BENCH_HOST " + json.dumps(dict(at=stamp, phase=phase,
            cpu_percent=psutil.cpu_percent(), ram_percent=psutil.virtual_memory().percent), separators=(",", ":")), flush=True)

telemetry_thread = threading.Thread(target=resource_loop, daemon=True)
telemetry_thread.start()
try:
    source = base64.b64decode(BENCH_CORE_BASE64, validate=True)
    if hashlib.sha256(source).hexdigest() != JOB["benchmark_core_sha256"]:
        raise ValueError("Benchmark core hash mismatch")
    core_path = BENCH_ROOT / "vision_fit_benchmark_core.py"
    core_path.write_bytes(source)
    module_spec = importlib.util.spec_from_file_location("vision_fit_benchmark_core", core_path)
    core = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(core)
    data_root, weights_root = resolve_roots(None, None)
    spec = TASKS["4class"]
    all_manifests = task_manifests(spec, data_root, strict_counts=True)
    counts = {split: len(samples) for split, samples in all_manifests.items()}
    if counts != JOB["expected_counts"]["4class"]:
        raise ValueError("Dataset counts differ from the intended full dataset")
    manifests = {split: all_manifests[split] for split in ("train_clean", "test_clean")}
    torch.set_num_threads(2)
    torch.manual_seed(0)
    model = VisionModel()
    checkpoint = load_evaluation_checkpoint(model, spec, weights_root, "cuda")
    if checkpoint["checkpoint_sha256"] != JOB["expected_checkpoint_sha256"]["4class"]:
        raise ValueError("Unexpected frozen SNN checkpoint")
    before = state_sha256(model)
    transform = S1Transform("v31_reference")
    identity = dict(task_id="4class", class_names=list(spec.classes), checkpoint=checkpoint,
        preprocessing=transform.metadata(), manifest=_manifest_fingerprint(manifests),
        diagnostic=True, source_bundle_sha256=JOB["bundle_sha256"], snn_training=False)
    (BENCH_ROOT / "feature_identity.json").write_text(json.dumps(identity, indent=2))
    timing = dict(transform_seconds=0.0, conv3_wall_seconds=0.0, conv3_cuda_event_milliseconds=0.0, images=0)
    class TimedTransform:
        profile = transform.profile
        def __call__(self, image):
            started = time.perf_counter()
            value = transform(image)
            timing["transform_seconds"] += time.perf_counter() - started
            return value
    class TimedModel:
        def __getattr__(self, name):
            return getattr(model, name)
        def extract_conv3(self, x):
            started = time.perf_counter()
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            value = model.extract_conv3(x)
            end.record()
            end.synchronize()
            timing["conv3_wall_seconds"] += time.perf_counter() - started
            timing["conv3_cuda_event_milliseconds"] += begin.elapsed_time(end)
            timing["images"] += 1
            return value
    phase = "frozen_gpu_feature_extraction"
    save_diagnostic("extracting_features", expected_full_counts=counts,
                    benchmark_core_sha256=JOB["benchmark_core_sha256"], checkpoint=checkpoint)
    extraction_start = time.perf_counter()
    features = extract_features(manifests, TimedModel(), TimedTransform(), BENCH_ROOT / "cache", identity)
    timing["extraction_total_seconds"] = time.perf_counter() - extraction_start
    timing["residual_note"] = "Total includes image I/O, host/device copies, summaries and hashing; CUDA events are elapsed spans, not utilization percentages."
    timing["torch_cpu_threads"] = torch.get_num_threads()
    if state_sha256(model) != before:
        raise AssertionError("Frozen SNN weights changed")
    (BENCH_ROOT / "extraction_timing.json").write_text(json.dumps(timing, indent=2))
    print("BENCH_EXTRACTION " + json.dumps(timing), flush=True)
    del model
    torch.cuda.empty_cache()
    candidate_ids = JOB.get("candidate_ids") or [item["id"] for item in core.CANDIDATES + core.OPTIONAL_CANDIDATES]
    save_diagnostic("fitting_benchmark", extraction_timing=timing,
        candidate_ids=candidate_ids, per_candidate_wall_limit_seconds=JOB["candidate_timeout_seconds"])
    reports = {}
    for representation, arrays in features.items():
        directory = BENCH_ROOT / "data" / representation
        directory.mkdir(parents=True)
        for name, split in (("train", "train_clean"), ("test", "test_clean")):
            source_path = BENCH_ROOT / "cache" / f"{representation}_{split}.npy"
            destination = directory / f"{name}_x.npy"
            try:
                destination.hardlink_to(source_path)
            except OSError:
                shutil.copyfile(source_path, destination)
            np.save(directory / f"{name}_y.npy", np.array([sample.label for sample in manifests[split]], dtype=np.int64))
        phase = "fitting_" + representation
        print("BENCH_REPRESENTATION " + representation, flush=True)
        reports[representation] = core.run_benchmark(directory, BENCH_ROOT / "results" / representation,
            timeout_seconds=JOB["candidate_timeout_seconds"], candidate_ids=candidate_ids)
    save_diagnostic("complete", ended_at=datetime.now(timezone.utc).isoformat(),
        benchmark_reports={name: str(BENCH_ROOT / "results" / name / "benchmark.json") for name in reports},
        scientific_evaluation_replacement=False)
except Exception as exc:
    save_diagnostic("failed", ended_at=datetime.now(timezone.utc).isoformat(),
        error=f"{type(exc).__name__}: {exc}")
    (BENCH_ROOT / "failure.txt").write_text(traceback.format_exc())
    raise
finally:
    telemetry_stop.set()
    telemetry_thread.join(timeout=6)
    with zipfile.ZipFile(WORKING / "fit_benchmark_reports.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(JOB_MANIFEST, "remote_job_manifest.json")
        for path in BENCH_ROOT.rglob("*"):
            if path.is_file() and path.suffix in (".json", ".txt", ".log"):
                archive.write(path, "fit_benchmark/" + path.relative_to(BENCH_ROOT).as_posix())
    print("BENCHMARK_FINISHED " + job_manifest["status"], flush=True)
'''


def prepare(jobs_path, timeout=60, account="thisisyrs", candidate_ids=None):
    if account not in ("thisisyrs", "yshahir"):
        raise ValueError("Only the independent diagnostic accounts are supported")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("A finite positive fit timeout is required")
    if candidate_ids is not None:
        if __package__:
            from .vision_fit_benchmark_core import CANDIDATES, OPTIONAL_CANDIDATES
        else:
            from vision_fit_benchmark_core import CANDIDATES, OPTIONAL_CANDIDATES
        known = {item["id"] for item in CANDIDATES + OPTIONAL_CANDIDATES}
        if not candidate_ids or len(set(candidate_ids)) != len(candidate_ids) or set(candidate_ids) - known:
            raise ValueError("Unknown, repeated or empty diagnostic candidates")
    original = json.loads(Path(jobs_path).read_text(encoding="utf-8"))
    reference = next(job for job in original["jobs"] if job["job"] == "4class-reference")
    gray = next(job for job in original["jobs"] if job["job"] == "4class-gray")
    reference_nb = nbf.read(Path(reference["directory"]) / "vision_job.ipynb", as_version=4)
    gray_nb = nbf.read(Path(gray["directory"]) / "vision_job.ipynb", as_version=4)
    core = (ROOT / "tools/vision_fit_benchmark_core.py").read_bytes()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ").lower()
    directory = Path(jobs_path).resolve().parent / "fit_benchmark" / run_id
    directory.mkdir(parents=True, exist_ok=False)
    job = dict(reference, job="fit-benchmark", account=account, profile=account,
        run_id=run_id, parent_run_id=original["run_id"], directory=str(directory),
        kernel_slug=account + "/vision-fit-benchmark-" + run_id,
        role="diagnostic", benchmark_core_sha256=hashlib.sha256(core).hexdigest(),
        candidate_timeout_seconds=timeout, offline_wheel=gray["offline_wheel"])
    if candidate_ids:
        job["candidate_ids"] = candidate_ids
    job.pop("notebook_sha256", None)
    metadata = json.loads((Path(gray["directory"]) / "kernel-metadata.json").read_text())
    metadata.update(id=job["kernel_slug"], title=job["kernel_slug"].split("/")[1],
                    machine_shape="NvidiaTeslaT4")
    nb = nbf.v4.new_notebook(metadata=gray_nb.metadata)
    nb.cells = [nbf.v4.new_markdown_cell("# Independent frozen Vision fitting benchmark\n\n"
        f"Diagnostic account: {account}. Existing evaluations continue unchanged. Full four-class clean TRAIN/TEST features; "
        "bounded CPU solver/storage comparisons plus an experimental exact-objective CUDA optimizer. "
        "No SNN training, no Wang fitting, no selection by TEST accuracy."),
        nbf.v4.new_code_cell("import json\nJOB = json.loads(" + repr(json.dumps(job)) + ")"),
        nbf.v4.new_code_cell(reference_nb.cells[2].source),
        nbf.v4.new_code_cell(gray_nb.cells[3].source),
        nbf.v4.new_code_cell("BENCH_CORE_BASE64 = " + repr(base64.b64encode(core).decode()) + "\n" + EXECUTE)]
    for cell in nb.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
    nbf.validate(nb)
    nbf.write(nb, directory / "vision_job.ipynb")
    job["notebook_sha256"] = hashlib.sha256((directory / "vision_job.ipynb").read_bytes()).hexdigest()
    for name, value in (("kernel-metadata.json", metadata), ("job-spec.json", job)):
        (directory / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
    manifest = dict(schema="parallel_vision_jobs_v1", run_id=run_id, parent_run_id=original["run_id"],
        role="diagnostic_not_production_evaluation", bundle_sha256=reference["bundle_sha256"], jobs=[job])
    (directory / "jobs_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(dict(jobs_manifest=str(directory / "jobs_manifest.json"), account=job["account"],
        ref=job["kernel_slug"], notebook_bytes=(directory / "vision_job.ipynb").stat().st_size,
        benchmark_core_sha256=job["benchmark_core_sha256"])))
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--account", choices=("thisisyrs", "yshahir"), default="thisisyrs")
    parser.add_argument("--candidates", help="Comma-separated diagnostic candidate IDs")
    args = parser.parse_args()
    prepare(args.jobs, args.timeout, args.account, args.candidates.split(",") if args.candidates else None)
