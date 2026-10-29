"""Prepare a small gray-only retry using a private mounted wheel dataset.

This is a local packaging operation. It neither creates the private dependency
dataset nor submits notebooks; an independent launcher performs those actions.
"""
from __future__ import annotations

import argparse
import ast
import copy
from datetime import datetime, timezone
import json
from pathlib import Path

import nbformat as nbf

from prepare_offline_vision_retry import (
    OFFLINE_INSTALL, embedded_payload, sha256, verify_wheel, write_json,
)


def install_source():
    source = OFFLINE_INSTALL.replace(
        '    wheel = base64.b64decode(OFFLINE_WHEEL_BASE64, validate=True)',
        '''    wheel_candidates = sorted(Path("/kaggle/input").rglob(JOB["offline_wheel"]["filename"]))
    dataset_slug = JOB["offline_wheel"]["dataset_ref"].split("/", 1)[1]
    wheel_candidates = [path for path in wheel_candidates if path.parent.name == dataset_slug]
    if len(wheel_candidates) != 1:
        raise RuntimeError("Expected exactly one wheel in the approved private dependency dataset")
    wheel_path = wheel_candidates[0]
    wheel = wheel_path.read_bytes()''',
    )
    source = source.replace(
        '''    wheel_directory = WORKING / "offline_wheels"
    wheel_directory.mkdir(exist_ok=True)
    wheel_path = wheel_directory / JOB["offline_wheel"]["filename"]
    wheel_path.write_bytes(wheel)
''', "")
    source = source.replace("Embedded scikit-learn wheel SHA256 mismatch", "Mounted scikit-learn wheel SHA256 mismatch")
    source = source.replace("# Fully offline pinned scikit-learn", "# Private mounted wheel: fully offline pinned scikit-learn")
    if "OFFLINE_WHEEL_BASE64" in source or "wheel_directory" in source:
        raise AssertionError("The small notebook must not embed the wheel")
    ast.parse(source)
    return source


def prepare(jobs_path, wheel_path, dataset_ref, dataset_version_id=None, output=None):
    if dataset_ref != "yshahir/vision-offline-dependencies":
        raise ValueError("Unexpected dependency dataset owner/ref")
    jobs_path = Path(jobs_path).resolve()
    original = json.loads(jobs_path.read_text(encoding="utf-8"))
    matches = [job for job in original["jobs"] if job["job"] == "4class-gray"]
    if len(matches) != 1:
        raise ValueError("Expected one assigned gray job")
    previous = matches[0]
    if previous["account"] != "yshahir" or previous["profiles"] != ["gray_background"]:
        raise ValueError("Only the approved gray-account repair may be prepared")
    source_directory = Path(previous["directory"])
    source_path = source_directory / "vision_job.ipynb"
    if sha256(source_path.read_bytes()) != previous["notebook_sha256"]:
        raise ValueError("Original notebook changed")
    source = nbf.read(source_path, as_version=4)
    bundle = embedded_payload(source.cells[2].source, "BUNDLE_BASE64")
    vendor = embedded_payload(source.cells[2].source, "VENDOR_BASE64")
    if sha256(bundle) != previous["bundle_sha256"] or sha256(vendor) != previous["vendor_sha256"]:
        raise ValueError("Original source payloads do not match the prepared manifest")
    wheel, provenance = verify_wheel(wheel_path)
    provenance.update(dataset_ref=dataset_ref, dataset_version=1)
    if dataset_version_id is not None:
        provenance["dataset_version_id"] = int(dataset_version_id)
    destination = Path(output).resolve() if output else jobs_path.parent / "gray-localwheel-retry"
    if destination.exists():
        raise FileExistsError("Refusing to overwrite prepared repair: " + str(destination))
    directory = destination / "4class-gray"
    directory.mkdir(parents=True)
    retry = copy.deepcopy(previous)
    retry.update(directory=str(directory), offline_wheel=provenance,
                 kernel_slug=f"yshahir/vision-4class-gray-localwheel-{original['run_id']}",
                 repair_of=previous["kernel_slug"])
    notebook = copy.deepcopy(source)
    notebook.cells[0].source += "\n\nThis isolated retry installs the hash-verified wheel from a private mounted dependency dataset."
    embedded_job = {key: value for key, value in retry.items() if key not in ("directory", "notebook_sha256")}
    notebook.cells[1].source = "import json\nJOB = json.loads(" + repr(json.dumps(embedded_job)) + ")\n"
    notebook.cells[3].source = install_source()
    if dataset_version_id is not None:
        notebook.metadata.kaggle.dataSources.append(
            dict(sourceType="datasetVersion", sourceId=int(dataset_version_id)))
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            ast.parse(cell.source)
    nbf.validate(notebook)
    if notebook.cells[2].source != source.cells[2].source or notebook.cells[4].source != source.cells[4].source:
        raise AssertionError("The package/vendor and frozen evaluation must remain unchanged")
    output_notebook = directory / "vision_job.ipynb"
    nbf.write(notebook, output_notebook)
    retry["notebook_sha256"] = sha256(output_notebook.read_bytes())
    metadata = json.loads((source_directory / "kernel-metadata.json").read_text())
    metadata.update(id=retry["kernel_slug"], title=retry["kernel_slug"].split("/", 1)[1])
    metadata["dataset_sources"] = [*metadata["dataset_sources"], dataset_ref]
    write_json(directory / "kernel-metadata.json", metadata)
    write_json(directory / "job-spec.json", retry)
    write_json(destination / "wheel_provenance.json", provenance)
    single = copy.deepcopy(original)
    single.update(jobs=[retry], prepared_at=datetime.now(timezone.utc).isoformat(),
                  submission_status="not_submitted", repair_of=str(jobs_path))
    write_json(destination / "jobs_manifest.json", single)
    final = copy.deepcopy(original)
    final["jobs"] = [retry if job["job"] == "4class-gray" else job for job in final["jobs"]]
    final.update(repair_of=str(jobs_path), prepared_at=datetime.now(timezone.utc).isoformat())
    write_json(destination / "final_jobs_manifest.json", final)
    for job in original["jobs"]:
        if sha256((Path(job["directory"]) / "vision_job.ipynb").read_bytes()) != job["notebook_sha256"]:
            raise AssertionError("An existing notebook changed")
    result = dict(retry_manifest=str(destination / "jobs_manifest.json"),
        final_manifest=str(destination / "final_jobs_manifest.json"), kernel_slug=retry["kernel_slug"],
        notebook_bytes=output_notebook.stat().st_size, core_bundle_sha256=sha256(bundle),
        vendor_sha256=sha256(vendor), wheel_sha256=sha256(wheel), dataset_ref=dataset_ref,
        status="prepared_not_submitted")
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--wheel-dataset", default="yshahir/vision-offline-dependencies")
    parser.add_argument("--dataset-version-id", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    prepare(args.jobs, args.wheel, args.wheel_dataset, args.dataset_version_id, args.output)
