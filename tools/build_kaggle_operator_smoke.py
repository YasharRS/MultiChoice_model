"""Build six independent GPU smoke packages and the viewer's one-job manifest."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from tools.kaggle_operator_handoff import VIEWER
from tools.kaggle_parallel_vision import digest, write_json
from tools.research_dashboard import GOAL36_ACCOUNTS


NOTEBOOK_FILE = "gpu-smoke.ipynb"
TITLE = "Portal GPU handoff smoke"
STAMP_FORMAT = "%Y%m%dt%H%M%Sz"
SOURCE = '''from datetime import datetime, timezone
import json
from pathlib import Path

import torch


if not torch.cuda.is_available() or not torch.cuda.device_count():
    raise RuntimeError("Kaggle did not expose a CUDA GPU")

devices = []
for index in range(torch.cuda.device_count()):
    device = torch.device("cuda", index)
    values = torch.arange(16, device=device, dtype=torch.float64)
    checksum = values.square().sum().item()
    if checksum != 1240:
        raise RuntimeError(f"Unexpected CUDA checksum on {device}: {checksum}")
    devices.append({"index": index, "name": torch.cuda.get_device_name(index), "checksum": checksum})

result = {"status": "passed", "devices": devices, "measured_at_utc": datetime.now(timezone.utc).isoformat()}
output = Path("/kaggle/working/summary.json")
output.write_text(json.dumps(result, indent=2) + "\\n", encoding="utf-8")
print(json.dumps(result))
'''


def build(output, stamp=None):
    stamp = stamp or datetime.now(timezone.utc).strftime(STAMP_FORMAT)
    if datetime.strptime(stamp, STAMP_FORMAT).strftime(STAMP_FORMAT) != stamp:
        raise ValueError("Use a UTC stamp in YYYYMMDDtHHMMSSz format")
    title = f"{TITLE} {stamp}"
    run_id = title.lower().replace(" ", "-")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    notebook = {
        "cells": [{"cell_type": "code", "id": "cuda-smoke", "metadata": {}, "source": SOURCE.splitlines(keepends=True),
                   "execution_count": None, "outputs": []}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    notebook_bytes = (json.dumps(notebook, indent=2) + "\n").encode("utf-8")
    notebook_sha = digest(notebook_bytes)
    packages = []
    for owner in GOAL36_ACCOUNTS:
        ref = f"{owner}/{run_id}"
        metadata = {"id": ref, "title": title, "code_file": NOTEBOOK_FILE,
                    "language": "python", "kernel_type": "notebook", "is_private": True,
                    "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
                    "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
                    "kernel_sources": [], "model_sources": []}
        instructions = (
            f"Owner: {owner}\nNotebook: {ref}\n\n"
            "Extract this ZIP and run from its folder with the owner's Kaggle CLI session:\n"
            "  kaggle kernels push -p . --accelerator NvidiaTeslaT4\n\n"
            "Keep the notebook private. In Share, grant the portal viewer yasharrs view access if needed.\n"
            "Return the notebook URL and its visible Version number to the portal operator.\n"
            "The notebook writes summary.json on a successful CUDA calculation.\n"
        )
        archive_name = f"operator-smoke-{owner}.zip"
        archive = output / archive_name
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as package:
            package.writestr(NOTEBOOK_FILE, notebook_bytes)
            package.writestr("kernel-metadata.json", json.dumps(metadata, indent=2) + "\n")
            package.writestr("README.txt", instructions)
        packages.append({"owner": owner, "ref": ref, "archive": archive_name, "sha256": digest(archive.read_bytes())})
        if owner == VIEWER:
            directory = output / "viewer-notebook"
            directory.mkdir()
            (directory / NOTEBOOK_FILE).write_bytes(notebook_bytes)
            write_json(directory / "kernel-metadata.json", metadata)
            primary = {"job": "operator-smoke", "account": owner, "profile": owner, "kernel_slug": ref,
                       "directory": str(directory), "notebook_sha256": notebook_sha,
                       "expected_input_versions": {}, "expected_version_number": 1, "stage": "operator_handoff_smoke"}
    write_json(output / "operator-smoke.json", {"notebook_sha256": notebook_sha, "packages": packages})
    write_json(output / "viewer-jobs.json", {"schema": "parallel_vision_jobs_v1", "run_id": run_id, "jobs": [primary]})
    return primary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stamp", help="Reuse a round's UTC stamp when rebuilding local packages")
    args = parser.parse_args()
    primary = build(args.output, args.stamp)
    print(primary["kernel_slug"])


if __name__ == "__main__":
    main()
