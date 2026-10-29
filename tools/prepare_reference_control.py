"""Build one private, fresh three/four-class reference control; never authenticate."""
from __future__ import annotations

import argparse
import ast
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import nbformat as nbf

if __package__:
    from .build_fast_vision_jobs import DEPENDENCIES, LIMITS, source_bundle
    from .build_parallel_vision_jobs import BOOTSTRAP, COUNTS, DEFAULT_VENDOR_ROOT, EXPECTED_CHECKPOINTS, INPUTS, vendor_bundle
    from .prepare_t4_vision_retry import GPU_IMAGE
    from .prepare_offline_vision_retry import OFFLINE_INSTALL, verify_wheel
else:
    from build_fast_vision_jobs import DEPENDENCIES, LIMITS, source_bundle
    from build_parallel_vision_jobs import BOOTSTRAP, COUNTS, DEFAULT_VENDOR_ROOT, EXPECTED_CHECKPOINTS, INPUTS, vendor_bundle
    from prepare_t4_vision_retry import GPU_IMAGE
    from prepare_offline_vision_retry import OFFLINE_INSTALL, verify_wheel

ROOT = Path(__file__).resolve().parents[1]

EXECUTE = r'''import traceback
from tools.vision_reference_control import run_control
from vision.telemetry import GPUMonitor

monitor = None
try:
    job_manifest.update(status="running_reference_control", stage="reference_control",
        execution=dict(snn_training=False, wang_fitting=False, noisy_images=False,
            svm=False, temporal_prefixes=False, fresh_extraction=True, seed=0))
    save_job_manifest()
    try:
        monitor = GPUMonitor(JOB["kernel_slug"], JOB["expected_version_number"], WORKING / "gpu_telemetry").start()
    except Exception as exc:
        print("VISION_GPU_UNAVAILABLE", type(exc).__name__, flush=True)
    result = run_control(WORKING / "reference_control",
        expected_checkpoint_sha256=JOB["expected_checkpoint_sha256"][JOB["tasks"][0]],
        device="cuda", source_bundle_sha256=JOB["bundle_sha256"], task_id=JOB["tasks"][0])
    job_manifest.update(status=result["status"], result=result,
        ended_at=datetime.now(timezone.utc).isoformat())
    save_job_manifest()
    if result["status"] != "complete":
        raise RuntimeError("Reference control did not produce a converged valid readout")
except Exception as exc:
    job_manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}",
        ended_at=datetime.now(timezone.utc).isoformat())
    save_job_manifest()
    (WORKING / "reference_control_failure.txt").write_text(traceback.format_exc())
    raise
finally:
    if monitor is not None:
        monitor.stop()
    destination = WORKING / "reference_control_outputs.zip"
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(JOB_MANIFEST, "remote_job_manifest.json")
        for folder in (WORKING / "reference_control", WORKING / "gpu_telemetry"):
            if folder.is_dir():
                for path in sorted(folder.rglob("*")):
                    if path.is_file() and "_fit" not in path.relative_to(folder).parts:
                        archive.write(path, path.relative_to(WORKING).as_posix())
    print("REFERENCE_CONTROL_ARCHIVE", destination, flush=True)
'''


def prepare(destination=None, run_id=None, vendor_root=DEFAULT_VENDOR_ROOT, wheel_path=None, embed_wheel=False, task_id="4class"):
    if task_id not in ("3class", "4class"):
        raise ValueError("Choose exactly one supported task: 3class or 4class")
    counts = {key: COUNTS[task_id][key] for key in ("train_clean", "test_clean")}
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ").lower()
    if len(run_id) != 16 or not run_id[:8].isdigit() or run_id[8] != "t" or not run_id[9:15].isdigit() or run_id[-1] != "z":
        raise ValueError("run_id must be a UTC YYYYMMDDtHHMMSSz stamp")
    destination = Path(destination or ROOT / "dist" / "kaggle_reference_control" / run_id).resolve()
    if destination.exists():
        raise FileExistsError("A fresh reference control requires a new directory")
    core = ROOT / "tools" / "vision_reference_control.py"
    if not core.is_file():
        raise FileNotFoundError("The restricted reference-control runner is missing")
    if embed_wheel:
        wheel_path = Path(wheel_path or ROOT.parent / "work" / "offline_wheels" /
            "scikit_learn-1.7.2-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.whl")
        wheel, wheel_provenance = verify_wheel(wheel_path)
    bundle, source_manifest = source_bundle(ROOT, run_id, "reference_control")
    vendor, vendor_manifest = vendor_bundle(vendor_root)
    bundle_hash, vendor_hash = hashlib.sha256(bundle).hexdigest(), hashlib.sha256(vendor).hexdigest()
    destination.mkdir(parents=True)
    bundle_path, vendor_path = destination / "vision_control_bundle.zip", destination / "spyketorch_vendor.zip"
    bundle_path.write_bytes(bundle)
    vendor_path.write_bytes(vendor)
    job_name = task_id + "-reference-control"
    directory = destination / job_name
    directory.mkdir()
    slug = "yasharrs/vision-control-" + task_id + "-" + run_id
    job = dict(job=job_name, account="yasharrs", profile="yasharrs",
        tasks=[task_id], profiles=["v31_reference"], stage="reference_control", run_id=run_id,
        directory=str(directory), kernel_slug=slug, expected_version_number=1,
        bundle_sha256=bundle_hash, vendor_sha256=vendor_hash,
        expected_input_versions=INPUTS,
        expected_checkpoint_sha256={task_id: EXPECTED_CHECKPOINTS[task_id]},
        expected_counts={task_id: counts},
        execution=dict(snn_training=False, wang_fitting=False, noisy_images=False,
            svm=False, temporal_prefixes=False, fresh_extraction=True, seed=0),
        requested_machine_shape="NvidiaTeslaT4", docker_image=GPU_IMAGE,
        docker_image_pinning_type="original")
    if embed_wheel:
        job["offline_wheel"] = wheel_provenance
    metadata = dict(id=slug, title=slug.split("/")[1], code_file="vision_job.ipynb",
        language="python", kernel_type="notebook", is_private=True, enable_gpu=True,
        enable_tpu=False, enable_internet=not embed_wheel,
        dataset_sources=["yasharrs/multi-choice", "yasharrs/eth-animal"],
        competition_sources=[], kernel_sources=[], machine_shape="NvidiaTeslaT4",
        docker_image=GPU_IMAGE, docker_image_pinning_type="original")
    notebook = nbf.v4.new_notebook(metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
    reference_note = ("Historical four-class control: 140/144 (97.2222%). " if task_id == "4class" else
        "Existing three-class gray-noise-robust checkpoint; its training history differs from W_4-class_V1. ")
    notebook.cells = [
        nbf.v4.new_markdown_cell(f"# {task_id} reference control\n\n"
            f"Fresh frozen Conv1–3 extraction from {counts['train_clean']:,} clean TRAIN and {counts['test_clean']} clean TEST images. "
            "Raw temporal-potential OVR LogReg only. " + reference_note +
            "No SNN training, noisy images, SVM, temporal-prefix fitting, or Wang fitting."),
        nbf.v4.new_code_cell(LIMITS + "JOB = json.loads(" + repr(json.dumps(job)) + ")\n"),
        nbf.v4.new_code_cell("BUNDLE_BASE64 = " + repr(base64.b64encode(bundle).decode()) + "\n"
            + "VENDOR_BASE64 = " + repr(base64.b64encode(vendor).decode()) + "\n" + BOOTSTRAP),
        nbf.v4.new_code_cell(("OFFLINE_WHEEL_BASE64 = " + repr(base64.b64encode(wheel).decode()) + "\n" + OFFLINE_INSTALL)
            if embed_wheel else DEPENDENCIES),
        nbf.v4.new_code_cell(EXECUTE),
    ]
    for cell in notebook.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
    nbf.validate(notebook)
    notebook_path = directory / "vision_job.ipynb"
    nbf.write(notebook, notebook_path)
    job["notebook_sha256"] = hashlib.sha256(notebook_path.read_bytes()).hexdigest()
    manifest = dict(schema="parallel_vision_jobs_v1", run_id=run_id, stage="reference_control",
        bundle_sha256=bundle_hash, bundle_path=str(bundle_path), vendor_sha256=vendor_hash,
        vendor_path=str(vendor_path), vendor_manifest=vendor_manifest, source_manifest=source_manifest,
        jobs=[job])
    for path, value in ((directory / "kernel-metadata.json", metadata), (directory / "job-spec.json", job),
                        (destination / "jobs_manifest.json", manifest)):
        path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    return destination / "jobs_manifest.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--embed-wheel", action="store_true", help="Embed the reviewed wheel when large uploads are supported")
    parser.add_argument("--task", choices=("3class", "4class"), default="4class")
    args = parser.parse_args()
    print(prepare(args.destination, args.run_id, wheel_path=args.wheel, embed_wheel=args.embed_wheel, task_id=args.task))
