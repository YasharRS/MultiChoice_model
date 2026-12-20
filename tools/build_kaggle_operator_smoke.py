"""Build six independent GPU smoke packages and the viewer's one-job manifest."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from tools.kaggle_operator_handoff import VIEWER
from tools.kaggle_operator_probe import CONFIG, probe_profile, valid_ref
from tools.kaggle_parallel_vision import digest, notebook_fingerprint, write_json
from tools.research_dashboard import GOAL36_ACCOUNTS


NOTEBOOK_FILE = "gpu-smoke.ipynb"
ROOT = Path(__file__).resolve().parents[1]
PROBE_FILES = ("tools/kaggle_operator_probe.py", "tools/kaggle_portal_cli.py", "tools/kaggle_parallel_vision.py")
TITLE = "Portal GPU handoff smoke"
STAMP_FORMAT = "%Y%m%dt%H%M%Sz"
SOURCE = '''from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

import torch


DEMO_SECONDS = 20


if not torch.cuda.is_available() or not torch.cuda.device_count():
    raise RuntimeError("Kaggle did not expose a CUDA GPU")

def observe_gpu():
    return subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True, timeout=10).stdout.strip()


before = observe_gpu()
started = datetime.now(timezone.utc).isoformat()
deadline = time.monotonic() + DEMO_SECONDS
while True:
    devices = []
    for index in range(torch.cuda.device_count()):
        device = torch.device("cuda", index)
        values = torch.arange(16, device=device, dtype=torch.float64)
        checksum = values.square().sum().item()
        if checksum != 1240:
            raise RuntimeError(f"Unexpected CUDA checksum on {device}: {checksum}")
        devices.append({"index": index, "name": torch.cuda.get_device_name(index), "checksum": checksum})
    if time.monotonic() >= deadline:
        break
    time.sleep(.25)
finished = datetime.now(timezone.utc).isoformat()
result = {"status": "passed", "devices": devices, "measured_at_utc": finished,
          "started_at_utc": started, "nvidia_smi": [before, observe_gpu()]}
output = Path("/kaggle/working/summary.json")
output.write_text(json.dumps(result, indent=2) + "\\n", encoding="utf-8")
print(json.dumps(result))
'''


def build(output, stamp=None, probe_refs=None, *, seconds=20):
    stamp = stamp or datetime.now(timezone.utc).strftime(STAMP_FORMAT)
    if datetime.strptime(stamp, STAMP_FORMAT).strftime(STAMP_FORMAT) != stamp:
        raise ValueError("Use a UTC stamp in YYYYMMDDtHHMMSSz format")
    if type(seconds) is not int or not 20 <= seconds <= 180:
        raise ValueError("Use a CUDA test duration of 20 to 180 seconds")
    title = f"{TITLE} {stamp}"
    run_id = title.lower().replace(" ", "-")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = SOURCE.replace("DEMO_SECONDS = 20", f"DEMO_SECONDS = {seconds}", 1)
    notebook = {
        "cells": [{"cell_type": "code", "id": "cuda-smoke", "metadata": {}, "source": source.splitlines(keepends=True),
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
        probe_ref = (probe_refs or {}).get(owner, ref)
        if not valid_ref(owner, probe_ref):
            raise ValueError("Probe notebook must belong to its package owner")
        metadata = {"id": ref, "title": title, "code_file": NOTEBOOK_FILE,
                    "language": "python", "kernel_type": "notebook", "is_private": True,
                    "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
                    "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
                    "kernel_sources": [], "model_sources": []}
        instructions = (
            f"Owner: {owner}\nNotebook: {ref}\n\n"
            "Extract this ZIP. From its folder, with the Python that has Kaggle CLI and Kagitch installed:\n"
            "  python -B -m tools.kaggle_operator_probe\n\n"
            f"This reads Kagitch profile {probe_profile(owner)} and checks {probe_ref}.\n"
            "Use --ref owner/slug to check another existing notebook of your own.\n"
            "Send only the printed JSON to the portal operator. No credentials are needed by the portal.\n\n"
            "Once the check succeeds, submit from the owner's own authenticated Kaggle CLI session:\n"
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
            package.writestr(CONFIG, json.dumps(dict(account=owner, profile=probe_profile(owner), ref=probe_ref)) + "\n")
            package.writestr("tools/__init__.py", "")
            for name in PROBE_FILES:
                package.write(ROOT / name, name)
        packages.append({"owner": owner, "ref": ref, "archive": archive_name, "sha256": digest(archive.read_bytes())})
        if owner == VIEWER:
            directory = output / "viewer-notebook"
            directory.mkdir()
            (directory / NOTEBOOK_FILE).write_bytes(notebook_bytes)
            write_json(directory / "kernel-metadata.json", metadata)
            primary = {"job": "operator-smoke", "account": owner, "profile": owner, "kernel_slug": ref,
                       "directory": str(directory), "notebook_sha256": notebook_sha,
                       "expected_input_versions": {}, "expected_version_number": 1, "stage": "operator_handoff_smoke"}
    write_json(output / "operator-smoke.json", {"notebook_sha256": notebook_sha,
               "notebook_fingerprint": notebook_fingerprint(notebook_bytes), "packages": packages})
    write_json(output / "viewer-jobs.json", {"schema": "parallel_vision_jobs_v1", "run_id": run_id, "jobs": [primary]})
    return primary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stamp", help="Reuse a round's UTC stamp when rebuilding local packages")
    parser.add_argument("--seconds", type=int, default=20, help="Duration of the CUDA test on each account")
    parser.add_argument("--probe-deployment", type=Path, help="Use known submitted notebook refs for CLI checks")
    args = parser.parse_args()
    refs = None
    if args.probe_deployment:
        jobs = json.loads(args.probe_deployment.read_text(encoding="utf-8"))["jobs"].values()
        refs = {job["account"]: job["ref"] for job in jobs if job.get("version_number")}
        if set(refs) != set(GOAL36_ACCOUNTS):
            parser.error("Probe deployment must contain a submitted notebook for each project account")
    primary = build(args.output, args.stamp, refs, seconds=args.seconds)
    print(primary["kernel_slug"])


if __name__ == "__main__":
    main()
