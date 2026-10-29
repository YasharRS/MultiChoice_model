"""Prepare immutable private GPU-extraction / CPU-evaluation notebooks locally.

No authentication, submission, cancellation or shared credential changes occur.
Every invocation writes a new source ZIP; historical bundles remain untouched.
"""
from __future__ import annotations

import argparse
import ast
import base64
import copy
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import nbformat as nbf

if __package__:
    from .build_parallel_vision_jobs import BOOTSTRAP, COUNTS, DEFAULT_VENDOR_ROOT, EXPECTED_CHECKPOINTS, INPUTS, JOBS, vendor_bundle
    from .prepare_t4_vision_retry import GPU_IMAGE
else:
    from build_parallel_vision_jobs import BOOTSTRAP, COUNTS, DEFAULT_VENDOR_ROOT, EXPECTED_CHECKPOINTS, INPUTS, JOBS, vendor_bundle
    from prepare_t4_vision_retry import GPU_IMAGE


ROOT = Path(__file__).resolve().parents[1]
FEATURE_MANIFEST = "fast_feature_manifest.json"
CPU_RUNNER = "tools/run_cached_vision_evaluation.py"
CPU_SOURCES = {CPU_RUNNER, "vision/cache_runner.py", "vision/fit_backend.py", "vision/fit_worker.py", "vision/fit_transforms.py",
               "vision/kernel_probe.py", "tools/vision_linear_kernel_cv.py", "tools/vision_fit_benchmark_core.py"}
FIT_OPTIONS = dict(lr_wall_seconds=120, svm_wall_seconds=30, svm_total_seconds=300,
                   native_threads=1, svm_workers=2, resume=True, heartbeat_seconds=10,
                   storage="auto", svm_dual="auto")
WHEEL = dict(filename="scikit_learn-1.7.2-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
             sha256="502c18e39849c0ea1a5d681af1dbcf15f6cce601aebb657aabbfe84133c1907f",
             bytes=9434180, dataset_ref="yshahir/vision-offline-dependencies", dataset_version=1)


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def source_bundle(source_root, run_id, stage):
    root = Path(source_root).resolve()
    files = {path.relative_to(root).as_posix(): path.read_bytes()
             for folder in ("vision", "tools") for path in sorted((root / folder).glob("*.py"))
             if path.is_file() and not path.is_symlink()}
    required = {"vision/__init__.py", "vision/config.py", "vision/workflow.py", "vision/model.py", "vision/telemetry.py",
                "vision/preprocessing.py", "vision/data.py", "vision/checkpoints.py", "vision/evaluation.py"}
    # Freeze the CPU runner together with extraction so later CPU jobs can use
    # the exact same source bytes rather than silently rebuilding changed code.
    required |= CPU_SOURCES
    if not required.issubset(files):
        raise ValueError("Required current source files are missing: " + ", ".join(sorted(required - set(files))))
    manifest = dict(format="vision_fast_source_bundle_v1", run_id=run_id, stage=stage,
                    contains_weights=False, contains_subject_data=False,
                    files={name: _digest(value) for name, value in sorted(files.items())})
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in sorted(files.items()):
            item = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            item.external_attr = 0o644 << 16
            archive.writestr(item, content)
        archive.writestr("bundle_manifest.json", json.dumps(manifest, sort_keys=True))
    return stream.getvalue(), manifest


LIMITS = '''import os
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import json
'''

DEPENDENCIES = r'''# Install only scikit-learn; preserve the platform's Torch/CUDA pair.
import importlib.metadata, subprocess
try:
    try:
        installed_sklearn = importlib.metadata.version("scikit-learn")
    except importlib.metadata.PackageNotFoundError:
        installed_sklearn = None
    if JOB.get("offline_wheel"):
        wheel_info = JOB["offline_wheel"]
        wheels = [path for path in Path("/kaggle/input").rglob(wheel_info["filename"])
                  if path.parent.name == wheel_info["dataset_ref"].split("/")[1]]
        if len(wheels) != 1 or hashlib.sha256(wheels[0].read_bytes()).hexdigest() != wheel_info["sha256"]:
            raise RuntimeError("Approved mounted scikit-learn wheel is missing, ambiguous or changed")
        if sys.version_info[:2] != (3, 13) or platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
            raise RuntimeError("Approved wheel requires Linux x86_64 CPython 3.13")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
            "--disable-pip-version-check", str(wheels[0])], timeout=300)
    elif installed_sklearn != "1.7.2":
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-deps",
            "--disable-pip-version-check", "--retries", "3", "--timeout", "40", "scikit-learn==1.7.2"], timeout=300)
    import sklearn
    if sklearn.__version__ != "1.7.2":
        raise RuntimeError("The diagnostic environment requires scikit-learn 1.7.2")
    job_manifest["runtime"]["sklearn"] = sklearn.__version__
    job_manifest["stage"] = JOB["stage"]
    save_job_manifest()
except Exception as exc:
    job_manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    save_job_manifest()
    raise
'''

EXTRACT = r'''from vision.workflow import run_experiments, environment
from vision.config import TASKS as TASK_SPECS, resolve_roots
from vision.checkpoints import file_sha256
from vision.telemetry import GPUMonitor
import shutil, torch

gpu_monitor = None
try:
    print("VISION_STAGE extraction START", JOB["job"], flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; extraction never falls back to CPU")
    try:
        gpu_monitor = GPUMonitor(JOB["kernel_slug"], JOB["expected_version_number"], WORKING / "gpu_telemetry").start()
    except Exception as monitor_error:
        gpu_monitor = None
        print("VISION_GPU_UNAVAILABLE", type(monitor_error).__name__, flush=True)
    job_manifest["runtime"].update(environment())
    job_manifest["runtime"].update(cuda_available=True, gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    DATA_ROOT, WEIGHTS_ROOT = resolve_roots(None, None)
    for task in JOB["tasks"]:
        checkpoint = WEIGHTS_ROOT / TASK_SPECS[task].checkpoint_relative
        if file_sha256(checkpoint) != JOB["expected_checkpoint_sha256"][task]:
            raise ValueError("Frozen checkpoint differs from the reviewed task weights: " + task)
        weight_target = WORKING / "input_weights" / task / checkpoint.name
        weight_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checkpoint, weight_target)
        if file_sha256(weight_target) != JOB["expected_checkpoint_sha256"][task]:
            raise ValueError("Frozen input checkpoint backup hash differs")
    job_manifest["status"] = "extracting"
    save_job_manifest()
    rows = run_experiments(tasks=JOB["tasks"], profiles=JOB["profiles"],
        data_root=DATA_ROOT, weights_root=WEIGHTS_ROOT, output_root=OUTPUT_ROOT,
        device="cuda", full_spatial=False, smoke_sources=0, evaluate=False, torch_threads=2)
    expected_rows = {(task, profile, representation) for task in JOB["tasks"] for profile in JOB["profiles"]
        for representation in ("temporal_potentials", "temporal_event_counts")}
    if {(row.get("task"), row.get("profile"), row.get("representation")) for row in rows} != expected_rows or any(
            row.get("status") != "extracted_only" or row.get("run_kind") != "full" for row in rows):
        raise RuntimeError("Missing or failed full extraction condition/representation")
    conditions = []
    for path in sorted(OUTPUT_ROOT.rglob("run_manifest.json")):
        info = json.loads(path.read_text()); identity = info["identity"]
        task, profile = identity["task_id"], identity["preprocessing"]["profile"]
        if task not in JOB["tasks"] or profile not in JOB["profiles"]:
            raise ValueError("Unexpected extraction condition")
        counts = {split: len(samples) for split, samples in identity["manifest"].items()}
        if counts != JOB["expected_counts"][task] or identity["run_kind"] != "full":
            raise ValueError("Extraction sample counts/run kind differ")
        if identity["checkpoint"]["checkpoint_sha256"] != JOB["expected_checkpoint_sha256"][task]:
            raise ValueError("Recorded checkpoint identity differs")
        marker_path = path.parent / "cache" / "complete.json"
        marker = json.loads(marker_path.read_text())
        if marker["geometry"] != [30, 400, 15, 15] or marker["parameter_sha256"] != identity["checkpoint"]["parameter_sha256"]:
            raise ValueError("Geometry or frozen network parameter hash differs")
        for name, expected_hash in marker["file_sha256"].items():
            item = (marker_path.parent / name).resolve()
            if not item.is_relative_to(marker_path.parent.resolve()) or file_sha256(item) != expected_hash:
                raise ValueError("Incomplete or changed cached feature/sample file")
        relative = lambda item: item.relative_to(WORKING).as_posix()
        conditions.append(dict(task=task, profile=profile, run_directory=relative(path.parent),
            run_manifest=relative(path), cache_directory=relative(marker_path.parent), cache_marker=relative(marker_path),
            counts=counts, geometry=marker["geometry"], checkpoint_sha256=identity["checkpoint"]["checkpoint_sha256"],
            parameter_sha256=marker["parameter_sha256"], representations=list(marker["representations"])))
    if len(conditions) != len(JOB["tasks"]) * len(JOB["profiles"]):
        raise ValueError("Full extraction condition manifests are missing")
    files = {}
    for folder in (OUTPUT_ROOT, WORKING / "input_weights"):
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                files[path.relative_to(WORKING).as_posix()] = dict(sha256=file_sha256(path), bytes=path.stat().st_size)
    feature_manifest = dict(schema="vision_fast_features_v1", stage="extract", status="features_complete",
        run_id=JOB["run_id"], job=JOB["job"], account=JOB["account"], kernel_slug=JOB["kernel_slug"],
        bundle_sha256=JOB["bundle_sha256"], vendor_sha256=JOB["vendor_sha256"],
        expected_input_versions=JOB["expected_input_versions"], expected_counts=JOB["expected_counts"],
        expected_checkpoint_sha256=JOB["expected_checkpoint_sha256"], conditions=conditions, files=files,
        snn_training=False, wang_fitting=False, completed_at=datetime.now(timezone.utc).isoformat())
    destination = WORKING / "fast_feature_manifest.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(feature_manifest, indent=2)); temporary.replace(destination)
    job_manifest.update(status="features_complete", summary=rows, conditions=conditions,
        feature_manifest_sha256=file_sha256(destination), validation_errors=[], ended_at=datetime.now(timezone.utc).isoformat())
    save_job_manifest()
    print("VISION_STAGE extraction COMPLETE", JOB["job"], "conditions", len(conditions), flush=True)
except Exception as exc:
    job_manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}", ended_at=datetime.now(timezone.utc).isoformat())
    save_job_manifest()
    raise
finally:
    if gpu_monitor is not None:
        gpu_monitor.stop()
'''

EVALUATE = r'''# CPU stage: no Torch import, model construction or feature re-extraction.
from tools.run_cached_vision_evaluation import run_cached_evaluation

def archive_reports():
    destination = WORKING / "vision_reports.zip"
    temporary = destination.with_suffix(".zip.tmp")
    excluded = {"_fit_cache", "_workers", "_fit"}
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(JOB_MANIFEST, "remote_job_manifest.json")
        if OUTPUT_ROOT.is_dir():
            for path in sorted(OUTPUT_ROOT.rglob("*")):
                relative = path.relative_to(OUTPUT_ROOT)
                if not path.is_file() or excluded.intersection(relative.parts):
                    continue
                if "cache" in relative.parts and path.name != "complete.json":
                    continue
                if path.suffix.lower() not in {".json", ".png", ".npz"}:
                    continue
                archive.write(path, "vision_outputs/" + relative.as_posix())
    temporary.replace(destination)
    print("VISION_REPORT_ARCHIVE", destination, flush=True)

try:
    print("VISION_STAGE evaluation START", JOB["job"], flush=True)
    job_manifest["status"] = "evaluating_cached_features"
    job_manifest["execution"] = dict(evaluate=True, smoke_sources=0, full_spatial=False,
        snn_training=False, wang_fitting=False, seed=0)
    job_manifest["extraction_source"] = JOB["extraction_source"]
    save_job_manifest()
    result = run_cached_evaluation(JOB, input_root=Path("/kaggle/input"), output_root=OUTPUT_ROOT)
    if (not isinstance(result, dict) or result.get("status") not in ("complete", "complete_with_invalid_fits")
            or not isinstance(result.get("summary"), list) or not isinstance(result.get("validation_errors"), list)):
        raise ValueError("Cached evaluation returned an invalid completion report")
    full_valid = result["status"] == "complete" and not result["validation_errors"]
    job_manifest.update(status="complete" if full_valid else "complete_with_invalid_fits",
        summary=result["summary"], validation_errors=result["validation_errors"],
        source=result.get("source"), ended_at=datetime.now(timezone.utc).isoformat())
    save_job_manifest()
    print("VISION_STAGE evaluation COMPLETE", JOB["job"], flush=True)
except Exception as exc:
    job_manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}", ended_at=datetime.now(timezone.utc).isoformat())
    save_job_manifest()
    raise
finally:
    archive_reports()
'''


def _extraction_sources(manifest_path, state_path):
    if manifest_path is None or state_path is None:
        raise ValueError("CPU jobs require the extraction manifest and completed deployment state")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8-sig"))
    state = json.loads(Path(state_path).read_text(encoding="utf-8-sig"))
    if (manifest.get("schema") != "parallel_vision_jobs_v1" or manifest.get("stage") != "extract"
            or state.get("run_id") != manifest.get("run_id") or state.get("schema") != "parallel_vision_deployment_v1"):
        raise ValueError("Extraction manifest/deployment stage or run binding differs")
    jobs = manifest.get("jobs", [])
    if len(jobs) != 3 or {item.get("job") for item in jobs} != {item["job"] for item in JOBS}:
        raise ValueError("Expected the three assigned extraction jobs")
    result = {}
    for expected in JOBS:
        job = next(item for item in jobs if item["job"] == expected["job"])
        saved = state.get("jobs", {}).get(job["job"], {})
        if (any(job.get(key) != expected[key] for key in ("account", "profile", "tasks", "profiles"))
                or job.get("stage") != "extract" or job.get("run_id") != manifest["run_id"]
                or job.get("kernel_slug") != f"{job['account']}/vision-x-{job['job']}-{manifest['run_id']}"
                or saved.get("status") != "COMPLETE" or saved.get("ref") != job.get("kernel_slug")
                or isinstance(saved.get("version_number"), bool) or not isinstance(saved.get("version_number"), int)
                or saved["version_number"] < 1 or saved.get("account", job["account"]) != job["account"]):
            raise ValueError("Extraction source is incomplete or belongs to another task/account/version")
        if job.get("bundle_sha256") != manifest.get("bundle_sha256"):
            raise ValueError("Extraction source bundle identity differs")
        result[job["job"]] = dict(ref=job["kernel_slug"], version_number=saved["version_number"],
            kernel_id=saved.get("kernel_id"), run_id=manifest["run_id"], job=job["job"], account=job["account"],
            bundle_sha256=job["bundle_sha256"], vendor_sha256=job["vendor_sha256"],
            feature_manifest=FEATURE_MANIFEST, stage="extract")
    return result


def _extraction_payload(manifest_path):
    document = json.loads(Path(manifest_path).read_text(encoding="utf-8-sig"))
    bundle_path = Path(document["bundle_path"])
    vendor_path = Path(document.get("vendor_path", Path(manifest_path).parent / "spyketorch_vendor.zip"))
    bundle, vendor = bundle_path.read_bytes(), vendor_path.read_bytes()
    if _digest(bundle) != document.get("bundle_sha256") or _digest(vendor) != document.get("vendor_sha256"):
        raise ValueError("Frozen extraction source/vendor ZIP hash differs")
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        source_manifest = json.loads(archive.read("bundle_manifest.json"))
        files = source_manifest.get("files", {})
        if (source_manifest.get("format") != "vision_fast_source_bundle_v1"
                or source_manifest.get("stage") != "extract" or source_manifest.get("run_id") != document["run_id"]
                or not isinstance(files, dict) or not CPU_SOURCES.issubset(files)
                or set(archive.namelist()) != set(files) | {"bundle_manifest.json"}):
            raise ValueError("Extraction bundle does not contain the frozen CPU runner/backend")
        for name, digest in files.items():
            if _digest(archive.read(name)) != digest:
                raise ValueError("Extraction source ZIP member hash differs: " + name)
    with zipfile.ZipFile(io.BytesIO(vendor)) as archive:
        vendor_manifest = json.loads(archive.read("vendor_manifest.json"))
        if vendor_manifest != document.get("vendor_manifest"):
            raise ValueError("Extraction vendor provenance differs")
        for name, digest in vendor_manifest.get("files", {}).items():
            if _digest(archive.read(name)) != digest:
                raise ValueError("Extraction vendor member hash differs")
    return bundle, source_manifest, vendor, vendor_manifest


def build(*, stage="extract", run_id=None, output_root=None, source_root=ROOT,
          vendor_root=DEFAULT_VENDOR_ROOT, extraction_manifest=None, extraction_state=None, parent_run_id=None):
    if stage not in ("extract", "evaluate"):
        raise ValueError("stage must be extract or evaluate")
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ").lower()
    if not re.fullmatch(r"[a-z0-9-]{1,25}", run_id):
        raise ValueError("Use a new 1-25-character lowercase run ID")
    destination = Path(output_root).resolve() if output_root else ROOT / "dist/kaggle_fast_vision" / run_id / stage
    if destination.exists():
        raise FileExistsError("Prepared directories are immutable; choose a new path/run ID")
    sources = _extraction_sources(extraction_manifest, extraction_state) if stage == "evaluate" else {}
    if stage == "evaluate":
        bundle, bundle_manifest, vendor, vendor_manifest = _extraction_payload(extraction_manifest)
    else:
        bundle, bundle_manifest = source_bundle(source_root, run_id, stage)
        vendor, vendor_manifest = vendor_bundle(vendor_root)
    bundle_hash, vendor_hash = _digest(bundle), _digest(vendor)
    destination.mkdir(parents=True)
    bundle_path = destination / f"vision_fast_bundle_{run_id}.zip"
    bundle_path.write_bytes(bundle)
    (destination / "spyketorch_vendor.zip").write_bytes(vendor)
    built = []
    for item in JOBS:
        job = dict(copy.deepcopy(item), run_id=run_id, stage=stage, parent_run_id=parent_run_id, expected_version_number=1,
            bundle_sha256=bundle_hash, vendor_sha256=vendor_hash,
            expected_input_versions=copy.deepcopy(INPUTS),
            expected_checkpoint_sha256={task: EXPECTED_CHECKPOINTS[task] for task in item["tasks"]},
            expected_counts={task: COUNTS[task] for task in item["tasks"]},
            execution=dict(snn_training=False, wang_fitting=False, evaluate=stage == "evaluate", full_spatial=False, smoke_sources=0))
        job["kernel_slug"] = f"{item['account']}/vision-{'x' if stage == 'extract' else 'c'}-{item['job']}-{run_id}"
        if item["account"] == "yshahir":
            job["offline_wheel"] = copy.deepcopy(WHEEL)
            job["expected_input_versions"]["vision-offline-dependencies"] = dict(owner="yshahir", version=1)
        if stage == "evaluate":
            job["extraction_source"] = sources[item["job"]]
            job["evaluation_options"] = dict(seed=0, cv_folds=5, svm_c_grid=[.03, .1, .3, 1, 2.4, 10],
                svm_iterations=[20000, 100000], prefixes=[5, 10, 15, 20, 25, 30], run_temporal=True,
                fit_backend="subprocess", fit_options=copy.deepcopy(FIT_OPTIONS))
        directory = destination / item["job"]
        directory.mkdir()
        notebook = nbf.v4.new_notebook()
        notebook.metadata.update(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
            language_info=dict(name="python"), kaggle=dict(accelerator="gpu" if stage == "extract" else "none",
                isGpuEnabled=stage == "extract", isInternetEnabled=True, language="python", sourceType="notebook",
                dataSources=[dict(sourceType="datasetVersion", sourceId=value["version_id"])
                             for value in INPUTS.values()] if stage == "extract" else []))
        bootstrap = BOOTSTRAP.replace("execution=dict(evaluate=True", "execution=dict(evaluate=" + str(stage == "evaluate"))
        notebook.cells = [nbf.v4.new_markdown_cell(f"# Frozen Vision: {stage} / {item['job']}\n\n"
            "Private staged diagnostics. No SNN training or Wang fitting. Three-class robust and four-class historical weights have different training histories.\n\n"
            "Full clean/noisy features, two representations and ordered latency bins. Extraction publishes caches before CPU fitting begins."),
            nbf.v4.new_code_cell(LIMITS + "JOB = json.loads(" + repr(json.dumps(job)) + ")"),
            nbf.v4.new_code_cell("BUNDLE_BASE64 = " + repr(base64.b64encode(bundle).decode()) + "\nVENDOR_BASE64 = "
                + repr(base64.b64encode(vendor).decode()) + "\n" + bootstrap),
            nbf.v4.new_code_cell(DEPENDENCIES), nbf.v4.new_code_cell(EXTRACT if stage == "extract" else EVALUATE)]
        for index, cell in enumerate(notebook.cells):
            cell["id"] = f"fast-{stage}-{index:02d}"
            if cell.cell_type == "code":
                ast.parse(cell.source)
        nbf.validate(notebook)
        notebook_path = directory / "vision_job.ipynb"
        nbf.write(notebook, notebook_path)
        datasets = [f"{value['owner']}/{name}" for name, value in INPUTS.items()] if stage == "extract" else []
        if job.get("offline_wheel"):
            datasets.append(WHEEL["dataset_ref"])
        metadata = dict(id=job["kernel_slug"], title=job["kernel_slug"].split("/", 1)[1],
            code_file="vision_job.ipynb", language="python", kernel_type="notebook", is_private=True,
            enable_gpu=stage == "extract", enable_tpu=False, enable_internet=True,
            dataset_sources=datasets, competition_sources=[], kernel_sources=[])
        if stage == "extract":
            metadata.update(machine_shape="NvidiaTeslaT4", docker_image=GPU_IMAGE, docker_image_pinning_type="original")
            job.update(requested_machine_shape="NvidiaTeslaT4", docker_image=GPU_IMAGE, docker_image_pinning_type="original")
        else:
            metadata["kernel_sources"] = [sources[item["job"]]["ref"] + "/" + str(sources[item["job"]]["version_number"])]
        job.update(directory=str(directory.resolve()), notebook_sha256=_digest(notebook_path.read_bytes()))
        _json(directory / "kernel-metadata.json", metadata)
        _json(directory / "job-spec.json", job)
        built.append(job)
    manifest = dict(schema="parallel_vision_jobs_v1", run_id=run_id, stage=stage,
        parent_run_id=parent_run_id, bundle_sha256=bundle_hash, bundle_path=str(bundle_path.resolve()),
        vendor_sha256=vendor_hash, vendor_path=str((destination / "spyketorch_vendor.zip").resolve()),
        vendor_manifest=vendor_manifest, source_manifest=bundle_manifest,
        prepared_at=datetime.now(timezone.utc).isoformat(), submission_status="not_submitted", jobs=built)
    _json(destination / "jobs_manifest.json", manifest)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("extract", "evaluate"), default="extract")
    parser.add_argument("--run-id")
    parser.add_argument("--parent-run-id")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--vendor-root", type=Path, default=DEFAULT_VENDOR_ROOT)
    parser.add_argument("--extraction-manifest", type=Path)
    parser.add_argument("--extraction-state", type=Path)
    args = parser.parse_args(argv)
    destination = build(**vars(args))
    print(json.dumps(dict(directory=str(destination), jobs_manifest=str(destination / "jobs_manifest.json"),
                          status="prepared_not_submitted")))


if __name__ == "__main__":
    main()
