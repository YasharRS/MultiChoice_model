"""Prepare exactly two private, GPU-required Wang pilots; never authenticate."""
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
import zipfile

import nbformat as nbf

if __package__:
    from .prepare_t4_vision_retry import GPU_IMAGE
else:
    from prepare_t4_vision_retry import GPU_IMAGE

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_SHA256 = "42be5fc57892f0bf4eff9eea729f91ed4dd6eaaf1b6112a09d07c97c1fdcc1ba"
PACKAGES = ["numpy==2.2.6", "brian2==2.10.1", "brian2cuda==1.0b1", "matplotlib==3.10.7", "sympy==1.14.0"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_bundle(reference_root, n_choices=None):
    """Include only decision code, original reference and local validation data."""
    reference_root = Path(reference_root).resolve()
    required = ("decision/__init__.py", "decision/config.py", "decision/model.py", "decision/readout.py",
                "decision/runner.py", "decision/validation.py", "decision/source_oracle.py", "decision/reference/wang-2002.py")
    files = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in sorted((ROOT / "decision").rglob("*.py"))
             if p.is_file() and not p.is_symlink()}
    if not set(required).issubset(files):
        raise ValueError("Incomplete decision package: " + str(sorted(set(required) - set(files))))
    if digest(files["decision/reference/wang-2002.py"]) != REFERENCE_SHA256:
        raise ValueError("Original Wang reference changed")
    local = json.loads((reference_root / "report.json").read_text())
    if (local.get("status") != "passed" or local.get("passed") is not True or
            set(local.get("cases", {})) != {"2", "3", "4"} or
            not all(v.get("passed") is True for v in local["cases"].values()) or
            not local["cases"]["2"].get("supplied_script_vs_dense", {}).get("passed")):
        raise ValueError("Passing full-size local and literal-source parity is required")
    if not local.get("source_hashes"):
        raise ValueError("Local numerical evidence lacks source binding")
    for name, expected in local["source_hashes"].items():
        if digest(files.get("decision/" + name, b"")) != expected:
            raise ValueError("Local numerical evidence belongs to different source: " + name)
    replay_root = reference_root / "replay_reference"
    reference = json.loads((replay_root / "reference_manifest.json").read_text())
    if (reference.get("local_validation_passed") is not True or
            reference.get("local_report_sha256") != digest((reference_root / "report.json").read_bytes()) or
            reference.get("source_hashes") != local["source_hashes"] or
            set(reference.get("cases", {})) != {"2", "3", "4"}):
        raise ValueError("Replay reference is not bound to the passing local report")
    for case in reference["cases"].values():
        for info in case["files"].values():
            path = (replay_root / info["path"]).resolve()
            if not path.is_relative_to(replay_root) or digest(path.read_bytes()) != info["sha256"]:
                raise ValueError("Replay numerical artifact changed")
    evidence = [p for p in sorted(reference_root.rglob("*")) if p.is_file() and p.suffix in (".json", ".npz")]
    if not evidence or not any(p.suffix == ".npz" for p in evidence):
        raise ValueError("Local numerical parity evidence and replay data are required before submission")
    for path in evidence:
        if path.is_symlink() or path.stat().st_size > 64 * 1024**2:
            raise ValueError("Unexpected local validation artifact")
        files["validation_evidence/" + path.relative_to(reference_root).as_posix()] = path.read_bytes()
    if n_choices is not None:
        if n_choices not in (3, 4):
            raise ValueError("GPU bundle scope must be three or four choices")
        # The API caps notebook source at 1 MB. Keep all shared model code and
        # the complete passing local report, but send only this worker's two
        # exact CUDA fixtures. Numerical NPZ payloads are unchanged.
        scoped = copy.deepcopy(reference)
        scoped["cases"] = {str(k): copy.deepcopy(reference["cases"][str(k)]) for k in (2, n_choices)}
        scoped["cases"]["2"]["files"] = {name: info for name, info in scoped["cases"]["2"]["files"].items()
                                              if name in ("replay.npz", "reference.npz")}
        scoped["transport_scope"] = [2, n_choices]
        needed = {"validation_evidence/report.json", "validation_evidence/replay_reference/reference_manifest.json"}
        for case in scoped["cases"].values():
            needed.update("validation_evidence/replay_reference/" + info["path"] for info in case["files"].values())
        files = {name: data for name, data in files.items() if not name.startswith("validation_evidence/") or name in needed}
        files["validation_evidence/replay_reference/reference_manifest.json"] = json.dumps(scoped, sort_keys=True).encode()
    manifest = dict(schema="wang_pilot_source_v1", original_reference_sha256=REFERENCE_SHA256,
                    contains_vision_weights=False, contains_human_data=False,
                    files={name: digest(data) for name, data in sorted(files.items())})
    if n_choices is not None:
        manifest["gpu_validation_scope"] = [2, n_choices]
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            item = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            item.external_attr = 0o644 << 16
            archive.writestr(item, data)
        archive.writestr("source_manifest.json", json.dumps(manifest, sort_keys=True))
    return stream.getvalue(), manifest


BOOTSTRAP = r'''from pathlib import Path
from datetime import datetime, timezone
import base64, hashlib, io, json, os, platform, subprocess, sys, threading, time, traceback, zipfile
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
STARTED = time.monotonic()
DEADLINE = STARTED + JOB["wall_seconds"]
WORKING = Path("/kaggle/working")
OUTPUT = WORKING / "wang_outputs"
OUTPUT.mkdir(parents=True, exist_ok=True)
MANIFEST = WORKING / "remote_job_manifest.json"
def save_manifest():
    temporary = MANIFEST.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(job_manifest, indent=2, allow_nan=False))
    temporary.replace(MANIFEST)
job_manifest = dict(schema="wang_gpu_job_v1", job=JOB["job"], run_id=JOB["run_id"],
    account=JOB["account"], kernel_slug=JOB["kernel_slug"], version_number=1,
    bundle_sha256=JOB["bundle_sha256"], n_choices=JOB["n_choices"],
    started_at=datetime.now(timezone.utc).isoformat(), status="bootstrapping",
    gpu_required=True, vision_connected=False, human_fitting=False, snn_training=False)
save_manifest()
bundle = base64.b64decode(BUNDLE_BASE64, validate=True)
if hashlib.sha256(bundle).hexdigest() != JOB["bundle_sha256"]:
    raise ValueError("Source bundle hash mismatch")
CODE = WORKING / "wang_code" / JOB["bundle_sha256"][:16]
with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
    source_manifest = json.loads(archive.read("source_manifest.json"))
    for name, expected in source_manifest["files"].items():
        if hashlib.sha256(archive.read(name)).hexdigest() != expected:
            raise ValueError("Source/evidence hash mismatch: " + name)
    for name in archive.namelist():
        if not (CODE / name).resolve().is_relative_to(CODE.resolve()):
            raise ValueError("Unsafe source archive path")
    archive.extractall(CODE)
sys.path.insert(0, str(CODE))
os.environ["PYTHONPATH"] = str(CODE) + os.pathsep + os.environ.get("PYTHONPATH", "")
os.environ["WANG_BUILD_ROOT"] = "/kaggle/temp/wang_build_" + JOB["run_id"]
job_manifest["source_manifest"] = source_manifest
job_manifest["runtime"] = dict(python=platform.python_version(), platform=platform.platform())
job_manifest["status"] = "installing_dependencies"
save_manifest()
'''


EXECUTE = r"""stop_monitor = threading.Event()
def gpu_loop():
    folder = WORKING / "gpu_telemetry"
    folder.mkdir(exist_ok=True)
    while not stop_monitor.is_set():
        sample = dict(schema="wang_gpu_telemetry_v1", ref=JOB["kernel_slug"], version_number=1,
            measured_at=datetime.now(timezone.utc).isoformat(), source="notebook_nvidia_smi")
        try:
            import csv
            result = subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=3)
            sample["gpus"] = [dict(index=int(r[0]), name=r[1].strip(), utilization_percent=int(r[2]),
                memory_used_bytes=int(r[3])*1024**2, memory_total_bytes=int(r[4])*1024**2)
                for r in csv.reader(result.stdout.splitlines())]
        except Exception as exc:
            sample.update(gpus=[], status="unavailable", error=type(exc).__name__)
        (folder / "latest.json").write_text(json.dumps(sample))
        with (folder / "samples.jsonl").open("a") as stream:
            stream.write(json.dumps(sample) + "\n")
        print("WANG_GPU " + json.dumps(sample, separators=(",", ":")), flush=True)
        stop_monitor.wait(10)
monitor = threading.Thread(target=gpu_loop, daemon=True)
monitor.start()
try:
    print("WANG_STAGE installing_dependencies", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
        "--retries", "2", "--timeout", "30", *JOB["packages"]], check=True,
        timeout=min(600, max(1, DEADLINE-time.monotonic()-300)))
    request = dict(job=JOB, deadline=DEADLINE, output_dir=str(OUTPUT), code_root=str(CODE))
    request_path = WORKING / "wang_request.json"
    request_path.write_text(json.dumps(request))
    worker = WORKING / "run_wang_worker.py"
    worker.write_text('''import json, sys
from pathlib import Path
from decision.config import WangConfig
from decision.runner import run_pilot
r = json.loads(Path(sys.argv[1]).read_text())
j = r["job"]
config = WangConfig(n_choices=j["n_choices"], batch_size=20, seed=j["seed"])
result = run_pilot(config, r["output_dir"], deadline=r["deadline"],
    provenance={"run_id":j["run_id"], "ref":j["kernel_slug"], "version":1,
        "bundle_sha256":j["bundle_sha256"], "source_reference_sha256":j["original_reference_sha256"]},
    validation_evidence={"reference_dir":str(Path(r["code_root"])/"validation_evidence")})
raise SystemExit(0 if result.get("status") == "complete" else 2)
''')
    job_manifest["status"] = "running_cuda_pilot"
    save_manifest()
    process = subprocess.Popen([sys.executable, "-u", str(worker), str(request_path)],
        start_new_session=True)
    while process.poll() is None and time.monotonic() < DEADLINE-295:
        time.sleep(1)
    if process.poll() is None:
        import signal
        # The controller owns isolated compile/run subprocess groups. Stop its
        # live descendants too if the controller itself stops responding.
        try:
            import psutil
            children = psutil.Process(process.pid).children(recursive=True)
            for child in reversed(children):
                try:
                    child.terminate()
                except psutil.Error:
                    pass
            _, alive = psutil.wait_procs(children, timeout=3)
            for child in alive:
                try:
                    child.kill()
                except psutil.Error:
                    pass
        except (ImportError, ProcessLookupError):
            pass
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
        job_manifest["status"] = "budget_exhausted"
    else:
        report_path = OUTPUT / "report.json"
        result = json.loads(report_path.read_text()) if report_path.exists() else {}
        job_manifest.update(status=result.get("status", "failed"), worker_exit_code=process.returncode,
            result_summary=dict(status=result.get("status"),
                n_choices=result.get("config", {}).get("n_choices"),
                conditions_complete=len(result.get("conditions", [])),
                conditions_expected=result.get("condition_total"),
                validation=result.get("gpu_validation", {}).get("status")))
        if process.returncode != 0 and job_manifest["status"] == "complete":
            job_manifest["status"] = "failed"
except Exception as exc:
    job_manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    (OUTPUT / "notebook_failure.txt").write_text(traceback.format_exc())
    print("WANG_FAILED", type(exc).__name__, str(exc), flush=True)
finally:
    stop_monitor.set()
    monitor.join(timeout=4)
    job_manifest.update(ended_at=datetime.now(timezone.utc).isoformat(),
        notebook_wall_seconds=time.monotonic()-STARTED)
    save_manifest()
    destination = WORKING / "wang_pilot_outputs.zip"
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(MANIFEST, MANIFEST.name)
        archive.write(CODE / "source_manifest.json", "source_manifest.json")
        for folder in (OUTPUT, WORKING / "gpu_telemetry"):
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    archive.write(path, folder.name + "/" + path.relative_to(folder).as_posix())
    print("WANG_NOTEBOOK_FINISHED", job_manifest["status"], flush=True)
if job_manifest["status"] != "complete":
    raise RuntimeError("Wang GPU pilot ended with status: " + job_manifest["status"])
"""


def build(reference_root, run_id=None, output_root=None, machine_shape="NvidiaTeslaP100"):
    if machine_shape not in ("NvidiaTeslaP100", "NvidiaTeslaT4"):
        raise ValueError("Only the planned P100 or T4 GPU shapes are allowed")
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ").lower()
    if len(run_id) != 16 or not run_id[:8].isdigit() or run_id[8] != "t" or not run_id[9:15].isdigit() or run_id[-1] != "z":
        raise ValueError("Expected UTC run identifier")
    destination = Path(output_root or ROOT / "dist/kaggle_wang_pilot" / run_id).resolve()
    if destination.exists():
        raise FileExistsError("Never overwrite a prepared Wang deployment")
    full_bundle, full_manifest = source_bundle(reference_root)
    shared_code_hash = digest(json.dumps({name: sha for name, sha in full_manifest["files"].items()
        if name.startswith("decision/")}, sort_keys=True).encode())
    destination.mkdir(parents=True)
    bundle_path = destination / "wang_source_bundle.zip"
    bundle_path.write_bytes(full_bundle)
    jobs = []
    source_manifests = {}
    for k, account, profile in ((3, "yasharrs", "yasharrs"), (4, "yasharrshahir", "personal")):
        bundle, manifest = source_bundle(reference_root, n_choices=k)
        bundle_sha = digest(bundle)
        scoped_path = destination / f"wang_source_bundle_K{k}.zip"
        scoped_path.write_bytes(bundle)
        source_manifests[str(k)] = manifest
        job_name = f"wang-{k}choice-gpu"
        folder = destination / job_name
        folder.mkdir()
        slug = account + "/" + job_name + "-" + run_id
        job = dict(job=job_name, account=account, profile=profile, n_choices=k, tasks=[f"{k}class"],
            profiles=["wang2002_reference"], stage="wang_gpu_pilot", run_id=run_id,
            directory=str(folder), kernel_slug=slug, expected_version_number=1,
            expected_input_versions={}, expected_checkpoint_sha256={}, bundle_sha256=bundle_sha,
            shared_code_sha256=shared_code_hash, bundle_path=str(scoped_path),
            original_reference_sha256=REFERENCE_SHA256, packages=PACKAGES, seed=1729,
            wall_seconds=3600, batch_size=20, conditions_expected=2+2*k,
            gpu_required=True, requested_machine_shape=machine_shape,
            execution=dict(vision_connected=False, human_fitting=False, snn_training=False,
                           n_neurons_per_trial=2000, dt_ms=.1, duration_ms=3000, float_dtype="float64"))
        metadata = dict(id=slug, title=slug.split("/")[1], code_file="wang_pilot.ipynb", language="python",
            kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
            dataset_sources=[], competition_sources=[], kernel_sources=[], machine_shape=machine_shape,
            docker_image=GPU_IMAGE, docker_image_pinning_type="original")
        notebook = nbf.v4.new_notebook(metadata={"kernelspec":dict(display_name="Python 3", language="python", name="python3")})
        notebook.cells = [nbf.v4.new_markdown_cell(f"# Wang {k}-choice GPU pilot\n\n"
            "20 independent full 2,000-neuron circuits per condition. Float64, dt=0.1 ms, source-faithful "
            "AMPA/NMDA/GABA with exact population factoring. CUDA is required; no CPU fallback. "
            "No vision weights or human behavioral data are used. One-hour total budget."),
            nbf.v4.new_code_cell("import json\nJOB = json.loads(" + repr(json.dumps(job)) + ")\n"
                + "BUNDLE_BASE64 = " + repr(base64.b64encode(bundle).decode()) + "\n" + BOOTSTRAP),
            nbf.v4.new_code_cell(EXECUTE)]
        for cell in notebook.cells:
            if cell.cell_type == "code":
                ast.parse(cell.source)
        nbf.validate(notebook)
        notebook_path = folder / "wang_pilot.ipynb"
        nbf.write(notebook, notebook_path)
        if notebook_path.stat().st_size >= 950000:
            raise ValueError("Prepared notebook exceeds the Kaggle source-size safety limit")
        job["notebook_sha256"] = digest(notebook_path.read_bytes())
        for path, data in ((folder / "kernel-metadata.json", metadata), (folder / "job-spec.json", job)):
            path.write_text(json.dumps(data, indent=2)+"\n")
        jobs.append(job)
    result = dict(schema="parallel_vision_jobs_v1", stage="wang_gpu_pilot", run_id=run_id,
        shared_code_sha256=shared_code_hash, bundle_path=str(bundle_path),
        source_manifests=source_manifests, complete_local_source_manifest=full_manifest, jobs=jobs)
    path = destination / "jobs_manifest.json"
    path.write_text(json.dumps(result, indent=2)+"\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--machine-shape", choices=("NvidiaTeslaP100", "NvidiaTeslaT4"), default="NvidiaTeslaP100")
    args = parser.parse_args()
    print(build(args.reference_root, args.run_id, args.output_root, args.machine_shape))
