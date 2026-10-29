"""Build private self-contained Kaggle notebooks; never authenticate or submit.

The embedded ZIP is the already validated source bundle, copied byte-for-byte.
All generated notebooks/metadata live below the ignored dist/ directory.
"""
from __future__ import annotations

import argparse
import ast
import base64
from datetime import datetime, timezone
import hashlib
from importlib.metadata import Distribution
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SPYKETORCH_COMMIT = "aa302c77cb61de6ec64e40927313137a9855ec6a"
DEFAULT_VENDOR_ROOT = ROOT.parent / "work/vision_runtime/Lib/site-packages"
INPUTS = {
    "multi-choice": {"owner": "yasharrs", "version": 21, "version_id": 18653442},
    "eth-animal": {"owner": "yasharrs", "version": 32, "version_id": 18624252},
}
EXPECTED_CHECKPOINTS = {
    "3class": "464435a46972290e7a4692b1c23d99f43355c738846de4192ea80ddcdd5eb19e",
    "4class": "62d5b9ba66ed2aeee618247a32ed1d31f5d2fa3d7eb3e0b3a2e897d987178be7",
}
COUNTS = {
    "3class": {"train_clean": 1122, "test_clean": 108, "test_noisy": 540},
    "4class": {"train_clean": 1496, "test_clean": 144, "test_noisy": 720},
}
JOBS = (
    {"job": "3class-both", "account": "yasharrs", "profile": "yasharrs",
     "tasks": ["3class"], "profiles": ["v31_reference", "gray_background"]},
    {"job": "4class-reference", "account": "yasharrshahir", "profile": "personal",
     "tasks": ["4class"], "profiles": ["v31_reference"]},
    {"job": "4class-gray", "account": "yshahir", "profile": "yshahir",
     "tasks": ["4class"], "profiles": ["gray_background"]},
)


def json_text(value):
    return json.dumps(value, indent=2, ensure_ascii=False)


def vendor_bundle(vendor_root):
    """Copy the genuine installed pure-Python distribution, preserving provenance.

    Neither METADATA, direct_url.json nor RECORD is manufactured or rewritten.
    Hashed installed members are checked against pip's original RECORD before
    they are included. Generated interpreter bytecode is intentionally omitted.
    """
    import io

    vendor_root = Path(vendor_root).resolve()
    candidates = [path for path in vendor_root.glob("*.dist-info")
                  if Distribution.at(path).metadata.get("Name", "").lower() == "spyketorch-miladmozafari"]
    if len(candidates) != 1:
        raise ValueError("Expected one genuine SpykeTorch distribution below --vendor-root")
    distribution = Distribution.at(candidates[0])
    direct = json.loads(distribution.read_text("direct_url.json") or "{}")
    if (direct.get("vcs_info", {}).get("commit_id") != SPYKETORCH_COMMIT
            or direct.get("url") != "https://github.com/miladmozafari/SpykeTorch.git"):
        raise ValueError("Vendored SpykeTorch must have genuine pinned Git provenance")
    if distribution.version != "0.0.1":
        raise ValueError("Unexpected SpykeTorch distribution version")
    allowed_roots = {"SpykeTorch", candidates[0].name}
    members = {}
    for entry in distribution.files or []:
        name = str(entry).replace("\\", "/")
        relative = PurePosixPath(name)
        if (relative.is_absolute() or ".." in relative.parts or not relative.parts
                or relative.parts[0] not in allowed_roots):
            raise ValueError("Unsafe/unexpected SpykeTorch RECORD member")
        if "__pycache__" in relative.parts or relative.suffix in (".pyc", ".pyo"):
            continue
        path = Path(distribution.locate_file(entry)).resolve()
        if not path.is_relative_to(vendor_root):
            raise ValueError("Vendored distribution member escapes source root")
        content = path.read_bytes()
        if entry.hash:
            if entry.hash.mode != "sha256":
                raise ValueError("Unexpected RECORD hash algorithm")
            encoded = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode("ascii").rstrip("=")
            if encoded != entry.hash.value:
                raise ValueError("Installed SpykeTorch differs from original RECORD: " + name)
        elif path.name != "RECORD":
            raise ValueError("Unhashed installed SpykeTorch member: " + name)
        if relative.parts[0] == "SpykeTorch" and relative.suffix != ".py":
            raise ValueError("Only the genuine pure-Python SpykeTorch implementation may be vendored")
        members[name] = content
    required = {"SpykeTorch/__init__.py", "SpykeTorch/snn.py", "SpykeTorch/functional.py",
                "SpykeTorch/utils.py", candidates[0].name + "/direct_url.json",
                candidates[0].name + "/RECORD"}
    if not required.issubset(members):
        raise ValueError("SpykeTorch installation is incomplete")
    manifest = dict(format="genuine_spyketorch_vendor_v1", distribution=distribution.metadata["Name"],
                    version=distribution.version, commit_id=SPYKETORCH_COMMIT,
                    original_direct_url=direct,
                    files={name: hashlib.sha256(value).hexdigest() for name, value in sorted(members.items())},
                    note="Original installed source and dist-info; interpreter bytecode omitted; RECORD unchanged")
    members["vendor_manifest.json"] = json_text(manifest).encode("utf-8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in sorted(members.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, content)
    return buffer.getvalue(), manifest


BOOTSTRAP = r'''from pathlib import Path
from datetime import datetime, timezone
import base64, hashlib, io, json, os, platform, sys, zipfile

WORKING = Path("/kaggle/working")
WORKING.mkdir(parents=True, exist_ok=True)
OUTPUT_ROOT = WORKING / "vision_outputs"
JOB_MANIFEST = WORKING / "remote_job_manifest.json"

def save_job_manifest():
    temporary = JOB_MANIFEST.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(job_manifest, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(JOB_MANIFEST)

job_manifest = dict(
    schema="parallel_vision_job_v1", job=JOB["job"], account=JOB["account"],
    run_id=JOB["run_id"], kernel_slug=JOB["kernel_slug"], tasks=JOB["tasks"],
    profiles=JOB["profiles"], bundle_sha256=JOB["bundle_sha256"],
    vendor_sha256=JOB["vendor_sha256"],
    expected_input_versions=JOB["expected_input_versions"],
    expected_checkpoint_sha256=JOB["expected_checkpoint_sha256"],
    expected_counts=JOB["expected_counts"],
    started_at=datetime.now(timezone.utc).isoformat(), ended_at=None,
    status="bootstrapping", validation_errors=[],
    execution=dict(evaluate=True, smoke_sources=0, full_spatial=False,
                   snn_training=False, wang_fitting=False, seed=0),
    runtime=dict(python=platform.python_version(), platform=platform.platform()),
)
save_job_manifest()
try:
    bundle = base64.b64decode(BUNDLE_BASE64, validate=True)
    if hashlib.sha256(bundle).hexdigest() != JOB["bundle_sha256"]:
        raise ValueError("Embedded source bundle SHA256 mismatch")
    CODE_ROOT = WORKING / "vision_code" / JOB["bundle_sha256"][:16]
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        source_manifest = json.loads(archive.read("bundle_manifest.json"))
        for name, digest in source_manifest["files"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError("Source file SHA256 mismatch: " + name)
        for name in archive.namelist():
            if not (CODE_ROOT / name).resolve().is_relative_to(CODE_ROOT.resolve()):
                raise ValueError("Unsafe embedded bundle path")
        archive.extractall(CODE_ROOT)
    vendor = base64.b64decode(VENDOR_BASE64, validate=True)
    if hashlib.sha256(vendor).hexdigest() != JOB["vendor_sha256"]:
        raise ValueError("Embedded SpykeTorch vendor SHA256 mismatch")
    VENDOR_ROOT = CODE_ROOT / "_vendor" / JOB["vendor_sha256"][:16]
    with zipfile.ZipFile(io.BytesIO(vendor)) as archive:
        vendor_manifest = json.loads(archive.read("vendor_manifest.json"))
        if vendor_manifest.get("commit_id") != "aa302c77cb61de6ec64e40927313137a9855ec6a":
            raise ValueError("Unexpected vendored SpykeTorch commit")
        for name, digest in vendor_manifest["files"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError("SpykeTorch vendor member SHA256 mismatch: " + name)
        for name in archive.namelist():
            if not (VENDOR_ROOT / name).resolve().is_relative_to(VENDOR_ROOT.resolve()):
                raise ValueError("Unsafe vendor path")
        archive.extractall(VENDOR_ROOT)
    sys.path.insert(0, str(CODE_ROOT))
    sys.path.insert(0, str(VENDOR_ROOT))
    job_manifest["source_files"] = source_manifest["files"]
    job_manifest["vendor_provenance"] = vendor_manifest
    job_manifest["status"] = "installing_dependencies"
    save_job_manifest()
    print("Job", JOB["job"], "bundle", JOB["bundle_sha256"], flush=True)
except Exception as exc:
    job_manifest.update(status="failed", ended_at=datetime.now(timezone.utc).isoformat(),
                        error=f"{type(exc).__name__}: {exc}")
    save_job_manifest()
    raise
'''

INSTALL = r'''# Preserve Kaggle's matching Torch/CUDA pair.
import importlib.metadata, subprocess, time
try:
    # SpykeTorch is offline, byte-for-byte installed source with original Git metadata.
    direct = json.loads(importlib.metadata.distribution("SpykeTorch-miladmozafari").read_text("direct_url.json"))
    if direct.get("vcs_info", {}).get("commit_id") != "aa302c77cb61de6ec64e40927313137a9855ec6a":
        raise ValueError("Pinned SpykeTorch provenance was not resolved from the embedded vendor")
    try:
        sklearn_version = importlib.metadata.version("scikit-learn")
    except importlib.metadata.PackageNotFoundError:
        sklearn_version = None
    if sklearn_version != "1.7.2":
        for attempt in range(3):
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-deps",
                    "--retries", "5", "--timeout", "60", "scikit-learn==1.7.2"], timeout=600)
                break
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                if attempt == 2:
                    raise
                time.sleep((2, 5)[attempt])
    import sklearn
    if sklearn.__version__ != "1.7.2":
        raise RuntimeError("Expected scikit-learn==1.7.2 after provisioning")
    import torch
    from vision.workflow import environment
    job_manifest["runtime"].update(environment())
    job_manifest["runtime"].update(
        cuda_available=torch.cuda.is_available(), cuda_version=torch.version.cuda,
        gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    )
    if not torch.cuda.is_available():
        raise RuntimeError("A GPU was requested but CUDA is unavailable; refusing an implicit CPU run")
    job_manifest["status"] = "preflight"
    save_job_manifest()
except Exception as exc:
    job_manifest.update(status="failed", ended_at=datetime.now(timezone.utc).isoformat(),
                        error=f"{type(exc).__name__}: {exc}")
    save_job_manifest()
    raise
'''

EXECUTE = r'''from vision.workflow import run_experiments
from vision.config import TASKS as TASK_SPECS, resolve_roots
from vision.checkpoints import file_sha256
import traceback

def archive_reports():
    archive_path = WORKING / "vision_reports.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(JOB_MANIFEST, "remote_job_manifest.json")
        if OUTPUT_ROOT.is_dir():
            for path in sorted(OUTPUT_ROOT.rglob("*")):
                relative = path.relative_to(OUTPUT_ROOT)
                if path.is_file() and ("cache" not in relative.parts or path.name == "complete.json"):
                    archive.write(path, "vision_outputs/" + relative.as_posix())
    print("Reports:", archive_path, flush=True)

try:
    DATA_ROOT, WEIGHTS_ROOT = resolve_roots(None, None)
    job_manifest["input_roots"] = dict(data=str(DATA_ROOT), weights=str(WEIGHTS_ROOT))
    for task in JOB["tasks"]:
        checkpoint_path = WEIGHTS_ROOT / TASK_SPECS[task].checkpoint_relative
        if file_sha256(checkpoint_path) != JOB["expected_checkpoint_sha256"][task]:
            raise ValueError("Frozen checkpoint differs from reviewed weights: " + task)
    job_manifest["status"] = "running"
    save_job_manifest()
    results = run_experiments(
        tasks=JOB["tasks"], profiles=JOB["profiles"],
        data_root=DATA_ROOT, weights_root=WEIGHTS_ROOT, output_root=OUTPUT_ROOT,
        device="cuda", full_spatial=False, smoke_sources=0, evaluate=True,
        evaluation_options=dict(seed=0, cv_folds=5,
            svm_c_grid=(0.03, 0.1, 0.3, 1, 2.4, 10),
            svm_iterations=(20000, 100000), prefixes=(5, 10, 15, 20, 25, 30),
            run_temporal=True),
    )
    errors = []
    expected_rows = {(task, profile, representation, probe)
        for task in JOB["tasks"] for profile in JOB["profiles"]
        for representation in ("temporal_potentials", "temporal_event_counts")
        for probe in ("legacy_lr", "linear_svm")}
    actual_rows = {(r.get("task"), r.get("profile"), r.get("representation"), r.get("probe"))
                   for r in results}
    if actual_rows != expected_rows:
        errors.append("Missing or unexpected main probe rows")
    failed_rows = [r for r in results if r.get("status") != "validated"]
    if failed_rows:
        errors.append(f"{len(failed_rows)} main probe/task rows failed validation; inspect retained diagnostics")
    if any(r.get("run_kind") != "full" for r in results):
        errors.append("A result is not a full dataset evaluation")
    manifests = []
    for path in sorted(OUTPUT_ROOT.rglob("run_manifest.json")):
        manifest = json.loads(path.read_text())
        identity = manifest["identity"]
        task = identity["task_id"]
        counts = {split: len(rows) for split, rows in identity["manifest"].items()}
        if counts != JOB["expected_counts"][task]:
            errors.append(f"Unexpected split counts: {task}/{identity['preprocessing']['profile']}")
        if identity["checkpoint"]["checkpoint_sha256"] != JOB["expected_checkpoint_sha256"][task]:
            errors.append("Recorded checkpoint SHA256 mismatch: " + task)
        cache_marker_path = path.parent / "cache" / "complete.json"
        if not cache_marker_path.is_file():
            errors.append("Missing extraction completion marker: " + str(path))
        else:
            cache_marker = json.loads(cache_marker_path.read_text())
            if cache_marker.get("geometry") != [30, 400, 15, 15]:
                errors.append("Unexpected Conv3 spatial geometry: " + str(path))
            if cache_marker.get("parameter_sha256") != identity["checkpoint"]["parameter_sha256"]:
                errors.append("Frozen network parameter hash changed: " + str(path))
        manifests.append(dict(task=task, preprocessing=identity["preprocessing"], counts=counts,
            checkpoint=identity["checkpoint"], manifest_path=str(path)))
    expected_conditions = len(JOB["tasks"]) * len(JOB["profiles"])
    if len(manifests) != expected_conditions:
        errors.append("Missing full run manifest for a requested condition")
    for path in sorted(OUTPUT_ROOT.rglob("report.json")):
        report = json.loads(path.read_text())
        temporal = report.get("temporal", [])
        if sorted(item["prefix_bins"] for item in temporal) != [5, 10, 15, 20, 25, 30]:
            errors.append("Missing requested temporal prefix in " + str(path))
        if any(item.get("status") != "validated" for item in temporal):
            errors.append("Numerically unvalidated temporal probe in " + str(path))
    job_manifest.update(checkpoints=manifests, summary=results, validation_errors=errors)
    if errors:
        raise RuntimeError("Evaluation incomplete or numerically invalid: " + "; ".join(errors))
    job_manifest["status"] = "complete"
except Exception as exc:
    job_manifest["status"] = "failed"
    job_manifest["error"] = f"{type(exc).__name__}: {exc}"
    (WORKING / "remote_failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
    raise
finally:
    job_manifest["ended_at"] = datetime.now(timezone.utc).isoformat()
    save_job_manifest()
    archive_reports()
'''


def build(run_id=None, output_root=None, bundle_path=None, vendor_root=None):
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ").lower()
    if not re.fullmatch(r"[a-z0-9-]{1,25}", run_id):
        raise ValueError("run_id must contain 1-25 lowercase letters, digits or hyphens")
    bundle_path = Path(bundle_path) if bundle_path else ROOT / "dist/vision_kaggle_bundle.zip"
    bundle = bundle_path.read_bytes()
    bundle_hash = hashlib.sha256(bundle).hexdigest()
    vendor, vendor_manifest = vendor_bundle(vendor_root or DEFAULT_VENDOR_ROOT)
    vendor_hash = hashlib.sha256(vendor).hexdigest()
    with zipfile.ZipFile(bundle_path) as archive:
        manifest = json.loads(archive.read("bundle_manifest.json"))
        for name, digest in manifest["files"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError("Invalid source bundle member: " + name)
    destination = Path(output_root) if output_root else ROOT / "dist/kaggle_parallel_vision" / run_id
    if destination.exists():
        raise FileExistsError("Refusing to overwrite prepared job directory: " + str(destination))
    destination.mkdir(parents=True)
    (destination / "spyketorch_vendor.zip").write_bytes(vendor)
    built = []
    for item in JOBS:
        job = dict(item, run_id=run_id, bundle_sha256=bundle_hash,
                   vendor_sha256=vendor_hash,
                   expected_input_versions=INPUTS,
                   expected_checkpoint_sha256={task: EXPECTED_CHECKPOINTS[task] for task in item["tasks"]},
                   expected_counts={task: COUNTS[task] for task in item["tasks"]})
        slug = f"vision-{job['job']}-{run_id}"
        job["kernel_slug"] = f"{job['account']}/{slug}"
        directory = destination / job["job"]
        directory.mkdir()
        notebook = nbf.v4.new_notebook()
        notebook.metadata.update(
            kernelspec=dict(display_name="Python 3", language="python", name="python3"),
            language_info=dict(name="python"),
            kaggle=dict(accelerator="gpu", isGpuEnabled=True, isInternetEnabled=True,
                language="python", sourceType="notebook", dockerImageVersionId=31193,
                dataSources=[dict(sourceType="datasetVersion", sourceId=v["version_id"])
                             for v in INPUTS.values()]),
        )
        notebook.cells = [
            nbf.v4.new_markdown_cell(
                f"# Frozen Vision — {job['job']}\n\n"
                "Full clean/noisy diagnostic evaluation. No SNN training or Wang fitting.\n\n"
                f"Account: `{job['account']}`; run: `{run_id}`. "
                "The three-class robust and four-class historical weights have different training histories; "
                "score differences do not isolate the number of alternatives.\n\n"
                "Ordered latency bins are not milliseconds and event counts are not automatically Hz."),
            nbf.v4.new_code_cell("JOB = json.loads(" + repr(json.dumps(job)) + ")\n"),
        ]
        # The configuration cell imports json itself so every notebook starts cleanly.
        notebook.cells[1].source = "import json\n" + notebook.cells[1].source
        notebook.cells.append(nbf.v4.new_code_cell(
            "BUNDLE_BASE64 = " + repr(base64.b64encode(bundle).decode("ascii")) + "\n"
            + "VENDOR_BASE64 = " + repr(base64.b64encode(vendor).decode("ascii")) + "\n" + BOOTSTRAP))
        notebook.cells.append(nbf.v4.new_code_cell(INSTALL))
        notebook.cells.append(nbf.v4.new_code_cell(EXECUTE))
        for index, cell in enumerate(notebook.cells):
            cell["id"] = f"parallel-vision-{index:02d}"
            if cell.cell_type == "code":
                ast.parse(cell.source)
        nbf.validate(notebook)
        notebook_path = directory / "vision_job.ipynb"
        nbf.write(notebook, notebook_path)
        metadata = dict(id=job["kernel_slug"], title=slug.replace("-", " ").title(),
            code_file="vision_job.ipynb", language="python", kernel_type="notebook",
            is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
            machine_shape="NvidiaTeslaP100",
            dataset_sources=[f"{value['owner']}/{name}" for name, value in INPUTS.items()],
            competition_sources=[], kernel_sources=[])
        # API requires the title-derived slug to match the requested notebook slug.
        metadata["title"] = slug
        (directory / "kernel-metadata.json").write_text(json_text(metadata), encoding="utf-8")
        (directory / "job-spec.json").write_text(json_text(job), encoding="utf-8")
        built.append(dict(job, directory=str(directory.resolve()),
                          notebook_sha256=hashlib.sha256(notebook_path.read_bytes()).hexdigest()))
    result = dict(schema="parallel_vision_jobs_v1", run_id=run_id,
                  bundle_sha256=bundle_hash, bundle_path=str(bundle_path.resolve()), jobs=built,
                  vendor_sha256=vendor_hash, vendor_manifest=vendor_manifest,
                  prepared_at=datetime.now(timezone.utc).isoformat(),
                  submission_status="not_submitted")
    (destination / "jobs_manifest.json").write_text(json_text(result), encoding="utf-8")
    print(json.dumps(dict(directory=str(destination.resolve()), run_id=run_id,
                          bundle_sha256=bundle_hash, jobs=len(built))))
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--vendor-root", type=Path, default=DEFAULT_VENDOR_ROOT,
                        help="Site-packages containing genuine pinned SpykeTorch source and dist-info")
    args = parser.parse_args()
    build(args.run_id, args.output_root, args.bundle, args.vendor_root)
