"""Build two Kaggle-hosted fitting notebooks and hashed private input bundles."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import nbformat as nb
import numpy as np

from behavioral.pilot.common import read, sha, write
from behavioral.research import final_wang_native as native
from tools import build_final_wang_repeats as repeats
from tools import final_wang_kaggle_objective as objective
from tools.final_wang_kaggle_gpu import coverage
from tools.run_final_wang_candidates import bind, checked, load_shard


ROOT = Path(__file__).resolve().parents[1]
CUDA_SETUP = ROOT / "tools/final_wang_kaggle_cuda.py"
MODULES = (
    "tools/final_wang_kaggle_entry.py", "tools/final_wang_kaggle_gpu.py",
    "tools/final_wang_kaggle_loop.py", "tools/final_wang_kaggle_objective.py",
    "tools/final_wang_kaggle_plots.py", "tools/propose_final_wang_fit.py",
    "behavioral/research/final_wang_repeats_native.py",
)
JOB_FIELDS = (
    "tasks", "n_choices", "native_plan", "native_seed", "native_execution", "circuit_variant",
    "recurrent_fitting", "human_data_uploaded", "raw_human_records_included", "human_fitting",
    "snn_training", "connector_weights_changed", "stimulus_envelope_ms", "decision_readout",
    "expected_checkpoint_sha256", "required_docker_image", "required_nvcc_version",
    "protected_anchor", "descriptive_evidence", "changed_parameters",
)


def schedule(task, job, registration, t11):
    _, bank, rows = repeats.reference(
        dict(task=task, repeat_ids=list(range(10)), reference_bank=bind(t11) if t11 else None),
        registration,
    )
    plan = job["native_plan"]
    original = native.PROTECTED[task]
    opening = dict(fixture=job["protected_anchor"], items=plan["batches"][2]["items"])
    anchors = {str(native.SEED): opening}
    calendar = [dict(repeat=0, seed=native.SEED, batches=[x["items"] for x in plan["batches"][4:]])]
    extras = {}
    for repeat in range(1, 10):
        groups = repeats.grouped_reference([row for row in rows if row["repeat"] == repeat])
        (_, _, _, seed), _ = groups[0]
        calendar.append(dict(repeat=repeat, seed=seed, batches=[repeats.items(block) for _, block in groups]))
        if str(seed) in anchors:
            continue
        native.require(bank is not None, "Unknown reference seed")
        fixture, sources, anchor = repeats.select_anchor(
            task, dict(protected_anchor=job["protected_anchor"]), plan, bank, groups)
        for role in ("raw", "readout"):
            source = checked(sources[role])
            name = f"repeat_anchors/{seed}/{source.name}"
            extras[name] = source.read_bytes()
            fixture[role]["relative_path"] = name
        anchors[str(seed)] = dict(fixture=fixture, items=anchor["items"])
    archived_zero = {r["index"]: r for r in rows if r["repeat"] == 0}
    for group in plan["batches"][4:]:
        for slot, row in enumerate(group["items"]):
            old = archived_zero[row["index"]]
            native.require(old["physical_native_path"] == dict(
                ref=group["protected_ref"], version=1, batch=group["protected_batch"],
                seed=native.SEED, slot=slot), "Paired R0 schedule differs from verified reference")
    coverage(calendar, task)
    native.require(len(rows) == original["images"] * 10, "Incomplete frozen reference corpus")
    return dict(repeats=calendar, anchors=anchors), extras


BOOT = r'''
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from shutil import copytree
from zipfile import ZipFile
import hashlib
import json
import os
import subprocess
import sys
import time

START = time.monotonic()
ROOT = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
if not ROOT.is_dir() or not INPUT.is_dir():
    raise RuntimeError("Run this notebook on Kaggle with the matching private input attached.")
def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

matches = [p for p in INPUT.rglob(PAYLOAD) if file_sha(p) == PAYLOAD_SHA256]
if len(matches) != 1:
    raise RuntimeError("Attach one exact private dataset containing " + PAYLOAD)
code = Path("/kaggle/temp") / ("wang-source-" + PAYLOAD_SHA256[:16])
code.mkdir(parents=True, exist_ok=True)
with ZipFile(matches[0]) as archive:
    manifest = json.loads(archive.read("hosted_manifest.json"))
    if (manifest["raw_human_records_included"] or manifest["image_level_human_outcomes_included"]
            or not manifest["aggregate_human_targets_included"]
            or len(archive.namelist()) != len(set(archive.namelist()))
            or set(archive.namelist()) != set(manifest["files"]) | {"hosted_manifest.json"}):
        raise ValueError("Unregistered archive content")
    for name, fingerprint in manifest["files"].items():
        member = PurePosixPath(name)
        if member.is_absolute() or ".." in member.parts or "\\" in name:
            raise ValueError("Unsafe archive path")
        data = archive.read(name)
        if hashlib.sha256(data).hexdigest() != fingerprint:
            raise ValueError("Input file hash mismatch: " + name)
        path = code / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

nvcc = subprocess.run(["nvcc", "--version"], check=True, capture_output=True, text=True, timeout=20)
gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
                     check=True, capture_output=True, text=True, timeout=20)
print(nvcc.stdout.strip(), gpu.stdout.strip(), sep="\n", flush=True)
if "V12.8.93" not in nvcc.stdout or len(gpu.stdout.strip().splitlines()) != 2:
    raise RuntimeError("Required environment: nvcc 12.8.93 and GPU T4 x2.")

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
packages = ["brian2==2.10.1", "brian2cuda==1.0b1", "botorch==0.18.1", "gpytorch==1.15.2", "linear_operator==0.6.1"]
with (ROOT / "dependency_install.log").open("w", encoding="utf-8") as log:
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-input", "--disable-pip-version-check", *packages],
                   stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200)
sys.path.insert(0, str(code))
os.environ["PYTHONPATH"] = str(code)
from tools import final_wang_kaggle_entry as hosted
from behavioral.pilot.common import write
if not Path(hosted.__file__).resolve().is_relative_to(code):
    raise RuntimeError("Unexpected local module shadowed the verified input capsule")
output = ROOT / "wang_fit"
if RESUME_FROM and not output.exists():
    old = Path(RESUME_FROM).resolve(strict=True)
    if not old.is_relative_to(INPUT) or not (old / "source_identity.json").is_file():
        raise ValueError("RESUME_FROM must point to a wang_fit folder in an attached previous output")
    copytree(old, output)
try:
    report = hosted.run(code, output, deadline=START + 43200 - 480, package_sha256=PAYLOAD_SHA256)
    print(json.dumps({"status": report["status"], "accepted": report["accepted"],
                      "recommended": report["recommended"], "outputs": str(output)}), flush=True)
except TimeoutError as error:
    write(output / "paused_checkpoint.json", dict(status="session_checkpoint_saved", detail=str(error),
          resume="Attach this version's output. Set RESUME_FROM to its wang_fit folder. Run All."))
    print("CHECKPOINT SAVED:", error, flush=True)
except Exception as error:
    write(output / "technical_failure.json", dict(status="technical_failure", detail=str(error)))
    raise
'''


def with_cuda_setup(source):
    start = 'nvcc = subprocess.run(["nvcc", "--version"]'
    end = 'for key in ("OMP_NUM_THREADS"'
    before, marker, remaining = source.partition(start)
    if not marker or end not in remaining:
        raise ValueError("Expected the original CUDA environment check")
    _, control, suffix = remaining.partition(end)
    return (before + CUDA_SETUP.read_text(encoding="utf-8")
            + '\nprepare_kaggle_cuda(ROOT, Path("/kaggle/temp"))\n\n' + control + suffix)


def patch_cuda_notebook(original, output):
    notebook = nb.read(original, as_version=4)
    boot, = (cell for cell in notebook.cells if cell.cell_type == "code" and "PAYLOAD_SHA256 =" in cell.source)
    boot.source = with_cuda_setup(boot.source)
    boot.outputs = []
    boot.execution_count = None
    notebook.cells[0].source += (
        "\n\nIf this Kaggle image defaults to CUDA 13, the notebook prepares NVIDIA's "
        "pinned CUDA 12.8.93 toolkit in session scratch and probes both T4 GPUs."
    )
    compile(boot.source, str(output), "exec")
    nb.validate(notebook)
    with Path(output).open("x", encoding="utf-8") as stream:
        nb.write(notebook, stream)


def build(task, preparation, registration, history, output, t11=None, reservations=()):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    shard = load_shard(preparation)
    job = shard.job
    native.require(job["tasks"] == [task], "Prepared source belongs to another task")
    study = read(history)["tasks"][task]
    target = objective.export_target(registration, task, t11_reference=t11)
    target["warm_start_measurements"] = objective.export_measurements(history, target)
    calendar, anchors = schedule(task, job, read(registration), t11)
    note = "t11" if task == "3class" else "W0"
    metadata = dict(schema="final_wang_hosted_study_v1", task=task,
                    registration_sha256=target["registration_sha256"],
                    search=dict(max_R1=4, initial_waves=2, wave_size=2, shortlist_limit=2,
                                allow_expansion=True,
                                reservations=[*study.get("reservations", []), *study.get("pending", []),
                                              *reservations]))
    def encode(value):
        return json.dumps(value, sort_keys=True, allow_nan=False).encode()

    additions = {name: (ROOT / name).read_bytes() for name in MODULES} | anchors | {
        "base_job.json": encode({key: job[key] for key in JOB_FIELDS}),
        "paired_plan.json": encode(calendar), "objective_summary.json": encode(target),
        "hosted_study.json": encode(metadata),
    }
    payload = output / f"{note}_wang_fit_input.bin"
    with ZipFile(job["bundle_path"]) as old, ZipFile(payload, "x", ZIP_DEFLATED, compresslevel=5) as new:
        files = json.loads(old.read("source_manifest.json"))["files"]
        native.require(set(old.namelist()) == {*files, "source_manifest.json"}, "Archived inputs changed")
        inventory = {}
        for name in sorted(set(files) | set(additions)):
            if name in additions:
                data = additions[name]
            else:
                data = old.read(name)
                native.require(hashlib.sha256(data).hexdigest() == files[name], "Archived input hash changed")
            new.writestr(name, data)
            inventory[name] = hashlib.sha256(data).hexdigest()
        new.writestr("hosted_manifest.json", encode(dict(
            task=task, files=inventory, frozen_native_parent_sha256=job["bundle_sha256"],
            raw_human_records_included=False, image_level_human_outcomes_included=False,
            aggregate_human_targets_included=True,
        )))
    payload_sha = sha(payload)
    title = f"{note} | full Wang fit on Kaggle GPU"
    notebook = nb.v4.new_notebook(
        cells=[nb.v4.new_markdown_cell(f"""# {title}

Attach the matching **private** input file `{payload.name}`. It includes frozen neural input
schedules and pooled class-by-noise human statistics. Select **GPU T4 x2**,
**Internet On**, the pinned CUDA environment, then **Save & Run All**.

This notebook measures new Wang settings, scores raw choices, DT and confidence,
asks BoTorch for further settings, confirms at R3 and evaluates the locked circuit at R10.
Artifacts appear in `/kaggle/working/wang_fit`. A session checkpoint can resume from the
previous output. Exact GPU environment: `nvcc 12.8.93`.
"""),
               nb.v4.new_code_cell(f"PAYLOAD = {payload.name!r}\nPAYLOAD_SHA256 = {payload_sha!r}\n"
                                   'RESUME_FROM = ""  # Optional path to an attached previous wang_fit folder\n'
                                   + with_cuda_setup(BOOT))],
        metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
    )
    nb.validate(notebook)
    compile(notebook.cells[1].source, f"{note}.ipynb", "exec")
    ipynb = output / f"{note}_Kaggle_Full_Wang_Fit.ipynb"
    nb.write(notebook, ipynb)
    guide = output / "README_FA.txt"
    guide.write_text(f"""{note} | برازش کامل ونگ روی GPU کگل

۱. فایل {payload.name} را در Kaggle به‌عنوان تنها فایل یک Dataset خصوصی بارگذاری کنید.
۲. فایل {ipynb.name} را در Kaggle وارد کنید، نوت‌بوک را خصوصی نگه دارید و Dataset را با Add Input وصل کنید.
۳. در Settings گزینهٔ GPU T4 ×2 و Internet On را انتخاب کنید. نوت‌بوک nvcc 12.8.93
   را انتخاب می‌کند یا ابزارهای رسمی NVIDIA را در فضای موقت نشست نصب و هر دو GPU را بررسی می‌کند.
۴. Save Version → Save & Run All را بزنید. پیوند نسخهٔ اجراشده را برای پیگیری بفرستید.

فایل ورودی شامل برنامه‌های عصبی، خلاصه‌های رفتاری کلاس × نویز، مقیاس و کالیبراسیون ثابت است.
ردیف‌های رفتاری افراد و پاسخ انسانی تصویر‌به‌تصویر داخل فایل وجود ندارند.

خروجی‌های Kaggle → Output → wang_fit: پارامترهای گزارش‌شده، امتیاز و معیارهای جدا،
نمودارهای PNG/PDF، تاریخچهٔ بهینه‌سازی و داده‌های عصبی ذخیره‌شده.
اگر نشست به محدودیت زمانی رسید، خروجی همان نسخه را به نشست جدید وصل کنید و
RESUME_FROM را روی پوشهٔ wang_fit آن خروجی قرار دهید. سپس دوباره Save & Run All بزنید.
""", encoding="utf-8-sig")
    bundle = output / f"{note}_Kaggle_Full_Wang_Fit.zip"
    with ZipFile(bundle, "x", ZIP_DEFLATED) as z:
        for item in (ipynb, payload, guide):
            z.write(item, item.name)
    with ZipFile(bundle) as z:
        native.require(z.testzip() is None, "Kaggle handoff ZIP is incomplete")
    with ZipFile(payload) as z:
        native.require(z.testzip() is None, "Private input payload is incomplete")
    write(output / "handoff.json", dict(task=task, files={f.name: sha(f) for f in (ipynb, payload, guide, bundle)},
          aggregate_human_targets_included=True, raw_human_records_included=False,
          remote_submissions=0, runtime_GPU_verified=False))
    return bundle


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("3class", "4class"), required=True)
    for name in ("preparation", "registration", "history", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--t11-reference", type=Path)
    p.add_argument("--reserve-request", action="append", default=[], type=Path)
    args = p.parse_args()
    reservations = [r["parameters"] for name in args.reserve_request for r in read(name)["requests"]
                    if r["task"] == args.task]
    print(build(args.task, args.preparation, args.registration, args.history, args.output,
                args.t11_reference, reservations))


if __name__ == "__main__":
    main()
