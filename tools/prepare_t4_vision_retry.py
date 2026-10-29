"""Prepare one T4/image-pinned retry of the existing offline gray job.

No model code, dependency payload, active notebook or remote resource is changed.
"""
from __future__ import annotations

import argparse
import ast
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import nbformat as nbf

GPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435"


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def prepare(jobs_path, output):
    jobs_path, destination = Path(jobs_path).resolve(), Path(output).resolve()
    original = json.loads(jobs_path.read_text(encoding="utf-8"))
    candidates = [job for job in original["jobs"] if job["job"] == "4class-gray"]
    if len(candidates) != 1:
        raise ValueError("Expected one four-class gray job")
    previous = candidates[0]
    if (previous["account"] != "yshahir" or previous["tasks"] != ["4class"]
            or previous["profiles"] != ["gray_background"]
            or previous.get("offline_wheel", {}).get("dataset_ref") != "yshahir/vision-offline-dependencies"):
        raise ValueError("Only the approved existing offline gray job may be retried")
    source_directory = Path(previous["directory"])
    source_path = source_directory / "vision_job.ipynb"
    if file_hash(source_path) != previous["notebook_sha256"]:
        raise ValueError("Source offline notebook changed")
    if destination.exists():
        raise FileExistsError("Refusing to overwrite prepared hardware retry")
    directory = destination / "4class-gray"
    directory.mkdir(parents=True)
    retry = copy.deepcopy(previous)
    retry.update(directory=str(directory),
        kernel_slug=f"yshahir/vision-4class-gray-t4-{original['run_id']}",
        requested_machine_shape="NvidiaTeslaT4", docker_image=GPU_IMAGE,
        docker_image_pinning_type="original", repair_of=previous["kernel_slug"])
    source = nbf.read(source_path, as_version=4)
    notebook = copy.deepcopy(source)
    embedded_job = {key: value for key, value in retry.items() if key not in ("directory", "notebook_sha256")}
    notebook.cells[1].source = "import json\nJOB = json.loads(" + repr(json.dumps(embedded_job)) + ")\n"
    notebook.cells[0].source += "\n\nT4 hardware retry with the observed GPU runtime image explicitly pinned. CUDA remains mandatory."
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            ast.parse(cell.source)
    nbf.validate(notebook)
    for index in (2, 3, 4):
        if notebook.cells[index].source != source.cells[index].source:
            raise AssertionError("Source/vendor, offline installation and frozen evaluation must remain unchanged")
    output_notebook = directory / "vision_job.ipynb"
    nbf.write(notebook, output_notebook)
    retry["notebook_sha256"] = file_hash(output_notebook)
    metadata = json.loads((source_directory / "kernel-metadata.json").read_text())
    metadata.update(id=retry["kernel_slug"], title=retry["kernel_slug"].split("/", 1)[1],
        machine_shape="NvidiaTeslaT4", docker_image=GPU_IMAGE,
        docker_image_pinning_type="original")
    write_json(directory / "kernel-metadata.json", metadata)
    write_json(directory / "job-spec.json", retry)
    single = copy.deepcopy(original)
    single.update(jobs=[retry], prepared_at=datetime.now(timezone.utc).isoformat(),
                  submission_status="not_submitted", repair_of=str(jobs_path))
    write_json(destination / "jobs_manifest.json", single)
    final = copy.deepcopy(original)
    final["jobs"] = [retry if job["job"] == "4class-gray" else job for job in final["jobs"]]
    final.update(repair_of=str(jobs_path), prepared_at=datetime.now(timezone.utc).isoformat())
    write_json(destination / "final_jobs_manifest.json", final)
    for job in original["jobs"]:
        if file_hash(Path(job["directory"]) / "vision_job.ipynb") != job["notebook_sha256"]:
            raise AssertionError("Existing prepared notebook changed")
    result = dict(retry_manifest=str(destination / "jobs_manifest.json"),
        final_manifest=str(destination / "final_jobs_manifest.json"), kernel_slug=retry["kernel_slug"],
        machine_shape=metadata["machine_shape"], docker_image=metadata["docker_image"],
        docker_image_pinning_type=metadata["docker_image_pinning_type"],
        core_bundle_sha256=retry["bundle_sha256"], vendor_sha256=retry["vendor_sha256"],
        notebook_bytes=output_notebook.stat().st_size, status="prepared_not_submitted")
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.jobs, args.output)
