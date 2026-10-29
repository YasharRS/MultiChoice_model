"""Prepare one isolated offline dependency retry without changing active jobs.

Downloads are deliberately separate: provide the official Linux cp313 wheel
with --wheel. This tool verifies its hash against PyPI's release JSON, embeds
the unchanged wheel, and preserves the Vision and SpykeTorch source payloads.
It never authenticates to Kaggle or submits a notebook.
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
import platform
import urllib.request
import zipfile

import nbformat as nbf

PYPI_JSON = "https://pypi.org/pypi/scikit-learn/1.7.2/json"
EXPECTED_TAGS = {"cp313-cp313-manylinux2014_x86_64", "cp313-cp313-manylinux_2_17_x86_64"}


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def verify_wheel(path):
    path = Path(path).resolve()
    wheel = path.read_bytes()
    request = urllib.request.Request(PYPI_JSON, headers={"User-Agent": "FrozenVision-offline-wheel-verification/1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        release = json.load(response)
    candidates = [entry for entry in release["urls"] if entry["filename"] == path.name]
    if len(candidates) != 1:
        raise ValueError("Wheel filename is not an official scikit-learn 1.7.2 release artifact")
    official = candidates[0]
    if (official["digests"]["sha256"] != sha256(wheel) or official.get("yanked")
            or official.get("packagetype") != "bdist_wheel"):
        raise ValueError("Wheel SHA256/release status does not match the official PyPI artifact")
    with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
        wheel_metadata_paths = [name for name in archive.namelist() if name.endswith(".dist-info/WHEEL")]
        package_metadata_paths = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        if len(wheel_metadata_paths) != 1 or len(package_metadata_paths) != 1:
            raise ValueError("Expected one wheel/package metadata record")
        metadata = archive.read(wheel_metadata_paths[0]).decode("utf-8")
        tags = {line.removeprefix("Tag: ") for line in metadata.splitlines() if line.startswith("Tag: ")}
        package_metadata = archive.read(package_metadata_paths[0]).decode("utf-8")
        if not EXPECTED_TAGS.issubset(tags):
            raise ValueError("Wheel does not support Linux x86_64 CPython 3.13 as required")
        if "\nVersion: 1.7.2\n" not in package_metadata or "\nName: scikit-learn\n" not in package_metadata:
            raise ValueError("Unexpected wheel package identity")
        if archive.testzip() is not None:
            raise ValueError("Official wheel ZIP is corrupted")
    provenance = dict(filename=path.name, sha256=sha256(wheel), bytes=len(wheel),
        verified_against=PYPI_JSON, official_sha256=official["digests"]["sha256"],
        wheel_tags=sorted(tags),
        verified_at=datetime.now(timezone.utc).isoformat())
    return wheel, provenance


def embedded_payload(cell_source, variable):
    for node in ast.parse(cell_source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == variable for t in node.targets):
            return base64.b64decode(ast.literal_eval(node.value), validate=True)
    raise ValueError("Missing embedded notebook payload: " + variable)


OFFLINE_INSTALL = r'''# Fully offline pinned scikit-learn; leave Kaggle's Torch/CUDA pair intact.
import importlib.metadata, subprocess
try:
    direct = json.loads(importlib.metadata.distribution("SpykeTorch-miladmozafari").read_text("direct_url.json"))
    if direct.get("vcs_info", {}).get("commit_id") != "aa302c77cb61de6ec64e40927313137a9855ec6a":
        raise ValueError("Pinned SpykeTorch provenance was not resolved from the embedded vendor")
    if (sys.version_info[:2] != (3, 13) or platform.system() != "Linux"
            or platform.machine().lower() not in ("x86_64", "amd64")):
        raise RuntimeError("Embedded wheel requires Linux x86_64 CPython 3.13")
    wheel = base64.b64decode(OFFLINE_WHEEL_BASE64, validate=True)
    if hashlib.sha256(wheel).hexdigest() != JOB["offline_wheel"]["sha256"]:
        raise ValueError("Embedded scikit-learn wheel SHA256 mismatch")
    wheel_directory = WORKING / "offline_wheels"
    wheel_directory.mkdir(exist_ok=True)
    wheel_path = wheel_directory / JOB["offline_wheel"]["filename"]
    wheel_path.write_bytes(wheel)
    job_manifest["offline_wheel"] = JOB["offline_wheel"]
    save_job_manifest()
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
        "--disable-pip-version-check", str(wheel_path)], timeout=300)
    import sklearn
    if sklearn.__version__ != "1.7.2":
        raise RuntimeError("Expected scikit-learn==1.7.2 after offline provisioning")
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


def prepare(jobs_path, wheel_path, job_name="4class-gray", output=None):
    jobs_path = Path(jobs_path).resolve()
    original = json.loads(jobs_path.read_text(encoding="utf-8"))
    if original.get("schema") != "parallel_vision_jobs_v1":
        raise ValueError("Unexpected jobs manifest schema")
    matches = [j for j in original["jobs"] if j["job"] == job_name]
    if len(matches) != 1:
        raise ValueError("Expected one assigned retry job")
    previous = matches[0]
    if previous["tasks"] != ["4class"] or previous["profiles"] != ["gray_background"] or previous["account"] != "yshahir":
        raise ValueError("This isolated repair is restricted to the approved yshahir four-class gray job")
    source_directory = Path(previous["directory"])
    source_path = source_directory / "vision_job.ipynb"
    if sha256(source_path.read_bytes()) != previous["notebook_sha256"]:
        raise ValueError("Original prepared notebook changed")
    source = nbf.read(source_path, as_version=4)
    bundle = embedded_payload(source.cells[2].source, "BUNDLE_BASE64")
    vendor = embedded_payload(source.cells[2].source, "VENDOR_BASE64")
    if sha256(bundle) != previous["bundle_sha256"] or sha256(vendor) != previous["vendor_sha256"]:
        raise ValueError("Original notebook embedded source payload differs from manifest")
    wheel, wheel_provenance = verify_wheel(wheel_path)
    destination = Path(output).resolve() if output else jobs_path.parent / "gray-offline-retry"
    if destination.exists():
        raise FileExistsError("Refusing to overwrite a prepared offline retry: " + str(destination))
    directory = destination / job_name
    directory.mkdir(parents=True)
    retry = copy.deepcopy(previous)
    retry.update(directory=str(directory), offline_wheel=wheel_provenance,
        kernel_slug=f"yshahir/vision-4class-gray-offline-{original['run_id']}",
        repair_of=previous["kernel_slug"])
    notebook = copy.deepcopy(source)
    notebook.cells[0].source += "\n\nThis isolated retry provisions the verified official scikit-learn wheel offline."
    embedded_job = {key: value for key, value in retry.items() if key not in ("directory", "notebook_sha256")}
    notebook.cells[1].source = "import json\nJOB = json.loads(" + repr(json.dumps(embedded_job)) + ")\n"
    notebook.cells[3].source = "OFFLINE_WHEEL_BASE64 = " + repr(base64.b64encode(wheel).decode("ascii")) + "\n" + OFFLINE_INSTALL
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            ast.parse(cell.source)
    nbf.validate(notebook)
    if (notebook.cells[2].source != source.cells[2].source
            or notebook.cells[4].source != source.cells[4].source):
        raise AssertionError("Core/vendor bootstrap and frozen evaluation must remain byte-identical")
    output_notebook = directory / "vision_job.ipynb"
    nbf.write(notebook, output_notebook)
    retry["notebook_sha256"] = sha256(output_notebook.read_bytes())
    # JOB's old notebook hash is diagnostic only; authoritative prepared hash is
    # the external manifest. Keeping it out avoids a self-referential hash.
    metadata = json.loads((source_directory / "kernel-metadata.json").read_text())
    metadata["id"] = retry["kernel_slug"]
    metadata["title"] = retry["kernel_slug"].split("/", 1)[1]
    write_json(directory / "kernel-metadata.json", metadata)
    write_json(directory / "job-spec.json", retry)
    write_json(destination / "wheel_provenance.json", wheel_provenance)
    single = copy.deepcopy(original)
    single.update(jobs=[retry], prepared_at=datetime.now(timezone.utc).isoformat(),
                  submission_status="not_submitted", repair_of=str(jobs_path))
    write_json(destination / "jobs_manifest.json", single)
    merged = copy.deepcopy(original)
    merged["jobs"] = [retry if j["job"] == job_name else j for j in merged["jobs"]]
    merged.update(repair_of=str(jobs_path), prepared_at=datetime.now(timezone.utc).isoformat())
    write_json(destination / "final_jobs_manifest.json", merged)
    # Re-check bytes of untouched notebooks; no active job inputs were rewritten.
    for job in original["jobs"]:
        path = Path(job["directory"]) / "vision_job.ipynb"
        if sha256(path.read_bytes()) != job["notebook_sha256"]:
            raise AssertionError("An original prepared notebook changed")
    result = dict(directory=str(destination), retry_manifest=str(destination / "jobs_manifest.json"),
        candidate_final_manifest=str(destination / "final_jobs_manifest.json"),
        core_bundle_sha256=sha256(bundle), vendor_sha256=sha256(vendor),
        wheel_sha256=sha256(wheel), wheel_bytes=len(wheel), notebook_bytes=output_notebook.stat().st_size,
        kernel_slug=retry["kernel_slug"], status="prepared_not_submitted")
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--job", default="4class-gray")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    prepare(args.jobs, args.wheel, args.job, args.output)
