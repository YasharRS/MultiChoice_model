"""Prepare an offline five-image K4 CUDA replay of the exact frozen Conv3 route."""
from argparse import ArgumentParser
import ast
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
from shutil import disk_usage
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from tools.kaggle_parallel_vision import prepare_job
from tools.protected_kinetic_api import bind, read, sha
from tools.validate_goal38_reporting_folds import checked, require


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
TASK = "4class"
OLD_ID = "20261031t201300z-frozen-cases-4c"
OLD = ROOT.parent / "Multichoice_model/dist/kaggle_parallel_vision" / OLD_ID
ARCHIVE = WORK / "kaggle_parallel_vision" / OLD_ID
OUT = WORK / "pooled_human_fit_20261112_v40"
OLD_MANIFEST_SHA = "ca42bbdd7282c31af41c3274d02b33ef6923a3a0ae2fdd7c06041979fab36eb5"
SOURCE_SHA = "51ed4ca72cb0596f33c0c82cdb1ce2521d4fe61bf6e3fba00f5969baaba0ed80"
VENDOR_SHA = "9af22cb2b52cceb24630b0659dd868900aa39a17e812913ee289496f15a67bcb"
FIXTURE_SHA = "bf1abe21e527a1ddc951b23c70b99495ba94a7ad2d5dfb1d8a3d5c5cfe5f2eb4"
CPU_RECEIPT_SHA = "be94902f72464975ce6dc23c0980e484505a0fb184159142c64e983eec03b5ba"
OLD_REMOTE_REPORT_SHA = "69611bf371022c699fc48f564945b1c181373b764af2c18e42ccf014a219e0ca"
OLD_DOCKER = "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435"
DATA_PINS = {
    "multi-choice": dict(owner="yasharrs", version=21, version_id=18653442),
    "eth-animal": dict(owner="yasharrs", version=32, version_id=18624252),
}
TRAINED_INPUT = "aahm18766/snn-4c-k8teach-20261031t201300z/1"
PREFIX = "goal40-k4-lower-layer-cuda-canary-"
JOB_NAME = "vision-g40-k4-conv2-canary"
STAGE = "research_goal40_k4_lower_layer_cuda_canary"
SCHEMA = "goal40_k4_lower_layer_cuda_canary_v1"
FLAGS = ("torch.cuda.set_device(torch.device(device));torch.set_num_threads(1)",
         "torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True",
         "torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False")


WORKER = r'''
from pathlib import Path
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

start = time.monotonic()
root = Path("/kaggle/working/goal40_k4_lower_layer_canary")
root.mkdir(parents=True, exist_ok=False)
code = Path("/tmp/goal40_k4_frozen_case_source")
report_path = root / "report.json"
report = dict(schema=FIXTURE["schema"], ref=JOB["kernel_slug"], version_number=1,
              status="starting", rows=[], images_planned=5, forwards_completed=0,
              fixture_sha256=JOB["fixture_sha256"], source_sha256=JOB["bundle_sha256"],
              vendor_sha256=JOB["vendor_sha256"], human_outcomes_opened=False,
              human_data_uploaded=False, snn_training=False, full_maps_saved=False,
              all_rows_bit_exact=False, neural_decision_runs=0)

def require(ok, message):
    if not ok:
        raise ValueError(message)

def digest_bytes(raw):
    return hashlib.sha256(raw).hexdigest()

def digest_path(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def save():
    report["elapsed_seconds"] = time.monotonic() - start
    temporary = report_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(report_path)

def unpack(payload, expected, target):
    raw = base64.b64decode(payload, validate=True)
    require(digest_bytes(raw) == expected, "Immutable source bytes differ")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        require(len(archive.namelist()) == len(set(archive.namelist())), "Duplicate source member")
        for name in archive.namelist():
            require((target / name).resolve().is_relative_to(target.resolve()), "Unsafe source member")
        archive.extractall(target)

def array_identity(value):
    return dict(shape=list(value.shape), dtype=str(value.dtype),
                sha256=digest_bytes(np.ascontiguousarray(value).tobytes()))

save()
try:
    require(digest_bytes(json.dumps(FIXTURE, sort_keys=True, separators=(",", ":")).encode()) ==
            JOB["fixture_sha256"], "Embedded canary fixture changed")
    code.mkdir(exist_ok=False)
    unpack(SOURCE, JOB["bundle_sha256"], code)
    unpack(VENDOR, JOB["vendor_sha256"], code / "_vendor")
    sys.path[:0] = [str(code / "_vendor"), str(code)]
    import numpy as np
    import PIL
    from PIL import Image, features
    import torch
    import torchvision
    import SpykeTorch
    from vision.checkpoints import state_sha256
    from vision.config import get_task, resolve_roots
    from vision.data import task_manifests
    from vision.frozen_case_cache import bind_input
    from vision.frozen_cases import SharedFrozenExtractor, event_summaries, restore_learned_case
    from vision.layer_audit import summarize_wave
    from vision.model import Conv3Activity, _latched_first_crossings
    from vision.preprocessing import S1Transform
    from vision.threshold_sweep import sample_identity

    modules = {name: module for name, module in sys.modules.items()
               if name.split(".")[0] in ("vision", "SpykeTorch") and getattr(module, "__file__", None)}
    require(modules and all(Path(module.__file__).resolve().is_relative_to(code.resolve())
                            for module in modules.values()), "An imported vision module escaped the original bundle")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10, check=True)
    runtime = report["runtime"] = dict(python=sys.version, torch=str(torch.__version__),
        torchvision=str(torchvision.__version__), numpy=np.__version__, pillow=PIL.__version__,
        jpeg_library=features.version_codec("jpg"), cuda_runtime=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(), devices=torch.cuda.device_count(),
        nvidia_smi=gpu.stdout.strip(), source_imports_verified=True,
        vendored_spyketorch=FIXTURE["vendored_spyketorch"])
    save()
    require(torch.cuda.is_available() and torch.cuda.device_count() >= 1
            and runtime["torch"] == "2.11.0+cu128" and runtime["cuda_runtime"] == "12.8",
            "Expected the original actual PyTorch and CUDA runtime")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime.update(gpu_name=torch.cuda.get_device_name(device), capability=list(torch.cuda.get_device_capability(device)),
                   cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
                   cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                   matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                   deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                   torch_threads=torch.get_num_threads())
    require(runtime["gpu_name"] in ("Tesla T4", "NVIDIA T4") and runtime["capability"] == [7, 5],
            "The canary must use the original actual T4 backend")
    data, _ = resolve_roots()
    spec = get_task("4class")
    manifest = task_manifests(spec, data)["test_noisy"]
    require(len(manifest) == 720 and sample_identity(manifest) == FIXTURE["sample_order_sha256"],
            "The exact original stimulus indexing differs")
    expected = FIXTURE["model"]
    weights = bind_input("/kaggle/input", "best.net", expected["checkpoint_sha256"])
    metadata = bind_input("/kaggle/input", "best.json", expected["checkpoint_metadata_sha256"])
    model, identity = restore_learned_case(weights, metadata, "4class", device,
        expected_metadata_sha256=expected["checkpoint_metadata_sha256"])
    require(identity == expected, "Exact learned weights or saved channel thresholds changed")
    activation = SharedFrozenExtractor.activation_signature(model)
    transform = S1Transform("gray_background", timesteps=30)
    widths = np.diff(np.rint(np.linspace(50., 1050., 31) / .1))
    report.update(status="running", identity=identity, preprocessing=transform.metadata(),
                  original_order_sha256=FIXTURE["sample_order_sha256"])
    save()

    for fixture in FIXTURE["rows"]:
        if time.monotonic() - start > JOB["wall_seconds"] - JOB["save_reserve_seconds"]:
            raise TimeoutError("Canary watchdog reached before another fixture")
        index = fixture["index"]
        original = manifest[index]
        require((original.source_id, original.label, original.noise_level, original.relative_path) ==
                (fixture["source_id"], fixture["label"], fixture["noise_level"], fixture["relative_path"])
                and digest_path(original.path) == fixture["jpeg_sha256"], "Exact selected JPEG identity differs")
        before = time.monotonic()
        with Image.open(original.path) as image:
            require(image.size == (256, 256), "Expected original JPEG geometry")
            spikes = transform(image).to(device)
        with torch.no_grad():
            layers = model.intermediate(spikes)
            raw, wave, _ = layers[3]
            latch, first = _latched_first_crossings(wave)
            pooled3 = event_summaries(Conv3Activity(raw, latch, first))
            pooled2, stats = summarize_wave(layers[2][1])
        report["forwards_completed"] += 1
        actual = {name: array_identity(pooled3[name]) for name in ("global_sum", "regional_sum")}
        exact = actual == fixture["expected_conv3"]
        row = dict(index=index, noise_level=fixture["noise_level"], jpeg_sha256=fixture["jpeg_sha256"],
                   observed_conv3=actual, archived_conv3=fixture["expected_conv3"], exact_conv3=exact,
                   conv2_first_crossings=stats, seconds=time.monotonic()-before)
        if exact:
            cumulative = np.cumsum(pooled2["regional_sum"], axis=0, dtype=np.float64)
            epochs = np.stack([np.average(cumulative[a:b], axis=0, weights=widths[a:b])
                               for a, b in FIXTURE["epochs"]]).astype(np.float32)
            require(epochs.shape[0] == 3 and epochs.shape[-2:] == (3, 3) and np.isfinite(epochs).all(),
                    "Invalid Conv2 epoch summary")
            artifact = root / f"conv2_{index:03d}.npz"
            np.savez_compressed(artifact, conv2_epoch_regional=epochs)
            row["conv2_epoch_regional"] = dict(file=artifact.name, sha256=digest_path(artifact),
                                              array=array_identity(epochs))
        report["rows"].append(row)
        save()
        print(f"VISION_CANARY row={index} Conv3_exact={exact}", flush=True)
    require(state_sha256(model) == identity["parameter_sha256"]
            and SharedFrozenExtractor.activation_signature(model) == activation,
            "Frozen weights or activation changed during replay")
    report["weights_and_activation_unchanged"] = True
    report["all_rows_bit_exact"] = report["forwards_completed"] == 5 and all(row["exact_conv3"] for row in report["rows"])
    report["status"] = "verified_exact_cuda_canary" if report["all_rows_bit_exact"] else "CUDA_feature_mismatch"
except Exception as error:
    report.update(status="execution_failed", error_type=type(error).__name__, error=str(error))
    save()
    raise
finally:
    save()
if not report["all_rows_bit_exact"]:
    raise RuntimeError("CUDA Conv3 hashes did not reproduce the complete canary")
'''


def sealed(path, expected):
    ref = bind(path)
    require(ref["sha256"] == expected, "Unexpected archived artifact hash: " + path.name)
    return ref


def notebook_source(path):
    code = read(path)["cells"][1]["source"]
    return "".join(code) if isinstance(code, list) else code


def array_identity(value):
    return dict(shape=list(value.shape), dtype=str(value.dtype),
                sha256=sha256(np.ascontiguousarray(value).tobytes()).hexdigest())


def selected_fixture(old, manifest, lock, cpu):
    case = lock["cases"][TASK]
    cpu_case = cpu["tasks"][TASK]
    cache = read(checked(case["frozen_conv3_manifest"]))
    require(lock["status"] == "locked_before_forward" and not lock["human_outcomes_opened"]
            and cpu["status"] == "CPU_GPU_feature_mismatch" and not cpu["human_outcomes_opened"]
            and cpu_case["identity"] == case["model"] == cache["cases"]["trained"]
            and case["model"]["parameter_sha256"] == old["trained_case"]["parameter_sha256"]
            and case["checkpoint"]["sha256"] == old["trained_case"]["weight_sha256"]
            and case["metadata"]["sha256"] == old["trained_case"]["metadata_sha256"]
            and manifest["vendor_provenance"]["commit_id"] == "aa302c77cb61de6ec64e40927313137a9855ec6a",
            "Original frozen identities or exact mismatch fixture changed")
    order = old["reference_test"]["test_noisy"]
    require(len(case["rows"]) == len(cpu_case["rows"]) == 5
            and [row["noise_level"] for row in case["rows"]] == [.68, .74, .8, .86, .92],
            "Expected the five already registered K4 fixture stimuli")
    portable = []
    for row, observed in zip(case["rows"], cpu_case["rows"], strict=True):
        index = row["index"]
        archived = row["archived_conv3"]
        expected_row = read(checked(archived["row_file"]))[archived["offset"]]
        require(all(row[key] == observed[key] for key in ("index", "source_id", "label", "noise_level"))
                and all(row[key] == expected_row[key] for key in ("source_id", "label", "noise_level"))
                and expected_row["split"] == "test_noisy" and expected_row["row_index"] == index
                and expected_row["input"]["kind"] == "original_TEST_file"
                and row["jpeg"]["sha256"] == order["image_sha256"][index] == expected_row["input"]["image_sha256"],
                "Original selected stimulus or cache indexing changed")
        checked(row["jpeg"])
        relative = PurePosixPath(expected_row["input"]["relative_path"])
        require(not relative.is_absolute() and ".." not in relative.parts, "Unsafe dataset-relative path")
        with np.load(checked(archived["array"]), allow_pickle=False) as arrays:
            expected = {name: array_identity(arrays[f"trained__{name}"][archived["offset"]])
                        for name in ("global_sum", "regional_sum")}
        require(all(expected[name]["sha256"] == observed["conv3"][name]["archived_sha256"] for name in expected)
                and expected["global_sum"]["shape"] == [30, 400]
                and expected["regional_sum"]["shape"] == [30, 400, 3, 3],
                "Exact archived Conv3 stimulus target differs")
        portable.append(dict(index=index, source_id=row["source_id"], label=row["label"], noise_level=row["noise_level"],
                             relative_path=str(relative), jpeg_sha256=row["jpeg"]["sha256"], expected_conv3=expected))
    return dict(schema=SCHEMA, model=case["model"], rows=portable, epochs=lock["epochs"],
                sample_order_sha256=order["sample_order_sha256"],
                vendored_spyketorch={key: manifest["vendor_provenance"][key]
                                    for key in ("distribution", "version", "commit_id")})


def check_source(raw, vendor, workspace):
    require(all(flag in ZipFile(BytesIO(raw)).read("vision/frozen_case_cache.py").decode() for flag in FLAGS),
            "The original runtime flags changed")
    with TemporaryDirectory(dir=workspace, prefix="cold-") as temp:
        root = Path(temp).resolve()
        require(root.is_relative_to(workspace.resolve()), "Unsafe temporary import directory")
        for data, target in ((raw, root), (vendor, root / "_vendor")):
            with ZipFile(BytesIO(data)) as archive:
                require(len(archive.namelist()) == len(set(archive.namelist())), "Duplicate archive entry")
                for name in archive.namelist():
                    require((target / name).resolve().is_relative_to(target.resolve()), "Archive member escaped")
                archive.extractall(target)
        snippet = """import pathlib,sys
p=pathlib.Path(sys.argv[1])
sys.path[:0]=[str(p/'_vendor'),str(p)]
import vision.frozen_case_cache,vision.frozen_cases,vision.layer_audit,vision.preprocessing,SpykeTorch
assert all(pathlib.Path(m.__file__).resolve().is_relative_to(p) for n,m in sys.modules.items()
           if n.split('.')[0] in ('vision','SpykeTorch') and getattr(m,'__file__',None))
print('K4_CANARY_ISOLATED_IMPORTS_PASS')
"""
        result = subprocess.run([sys.executable, "-I", "-B", "-c", snippet, str(root)], cwd=root,
                                capture_output=True, text=True, timeout=60)
        require(result.returncode == 0 and result.stdout.strip() == "K4_CANARY_ISOLATED_IMPORTS_PASS",
                "Exact archived source failed its isolated local import: " + result.stderr)
    return result.stdout.strip()


def json_write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return bind(path)


def build(run_id):
    require(re.fullmatch(PREFIX + r"\d{8}t\d{6}z", run_id) is not None, "Use a fresh timestamped canary run ID")
    dist, work = ROOT / "dist/kaggle_parallel_vision" / run_id, WORK / "kaggle_parallel_vision" / run_id
    require(not dist.exists() and not work.exists() and disk_usage(WORK).free >= 128 * 2**20,
            "Expected fresh output and local room for the canary")
    old_manifest_ref = sealed(OLD / "jobs_manifest.json", OLD_MANIFEST_SHA)
    original_manifest = read(checked(old_manifest_ref))
    old, = original_manifest["jobs"]
    old_meta = read(OLD / "vision-cases-4c/kernel-metadata.json")
    old_note = Path(old["directory"]) / old_meta["code_file"]
    original_validation = bind(ARCHIVE / "source_validation.json")
    source_validation = read(checked(original_validation))
    require(old["account"] == "yasharrshahir" and old["profile"] == "personal"
            and old["expected_input_versions"] == DATA_PINS and old_meta["docker_image"] == OLD_DOCKER
            and old_meta["docker_image_pinning_type"] == "original"
            and old_meta["kernel_sources"] == [TRAINED_INPUT] and old["exact_trained_kernel_input"] == TRAINED_INPUT
            and source_validation["status"] == "verified_exact_private_v1"
            and source_validation["ref"] == old["kernel_slug"] and source_validation["version"] == 1,
            "Exact historical private notebook inputs changed")
    old_notebook_ref = sealed(old_note, old["notebook_sha256"])
    original_report = read(checked(sealed(
        ARCHIVE / "artifact_backups/vision-cases-4c/125de3b05211/v1/report-0aeb6a0e442e4d.json",
        OLD_REMOTE_REPORT_SHA)))
    require(original_report["status"] == "complete"
            and original_report["torch"] == dict(version="2.11.0+cu128", cuda_runtime="12.8",
                                                 cuda_available=True, devices=2)
            and original_report["ref"] == old["kernel_slug"] and original_report["version_number"] == 1,
            "Original reported Torch and CUDA runtime differs")
    inventory_ref = bind(ARCHIVE / "artifact_inventory/vision-cases-4c.json")
    inventory = read(checked(inventory_ref))
    devices = []
    for row in inventory["files"]:
        if row["name"] in [f"research_outputs/feature_cache/shard{i}/cache_manifest.json" for i in range(2)]:
            report = read(checked(dict(path=row["local_path"], sha256=row["sha256"])))
            require(report["status"] == "complete" and report["gpu_name"] == "Tesla T4",
                    "Original actual device did not match T4")
            devices.append(report["device"])
    require(sorted(devices) == ["cuda:0", "cuda:1"] and inventory["backup_complete"],
            "Expected both actual original CUDA shard records")

    source = sealed(OLD / "source.zip", SOURCE_SHA)
    vendor = sealed(OLD / "vendor.zip", VENDOR_SHA)
    raw, vendored = (checked(ref).read_bytes() for ref in (source, vendor))
    for name, encoded, expected in zip(("SOURCE", "VENDOR"), notebook_source(old_note).splitlines()[1:3],
                                       (raw, vendored), strict=True):
        lhs, rhs = encoded.split("=", 1)
        require(lhs == name and base64.b64decode(ast.literal_eval(rhs), validate=True) == expected,
                "Historical embedded source differs from the archived bytes")
    lock_ref = sealed(OUT / "lower_layer_forward_registration_01.json", FIXTURE_SHA)
    cpu_ref = sealed(OUT / "lower_layer_forward_01/report.json", CPU_RECEIPT_SHA)
    fixture = selected_fixture(old, original_manifest, read(checked(lock_ref)), read(checked(cpu_ref)))
    fixture_hash = sha256(json.dumps(fixture, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    work.mkdir(parents=True)
    cold_import = check_source(raw, vendored, work)
    dist.mkdir(parents=True)
    (dist / "source.zip").write_bytes(raw)
    (dist / "vendor.zip").write_bytes(vendored)
    fixture_ref = json_write(dist / "fixture.json", fixture)
    directory = dist / JOB_NAME
    directory.mkdir()
    slug = f"yasharrshahir/{JOB_NAME}-{run_id.removeprefix(PREFIX)}"
    job = dict(job=JOB_NAME, account="yasharrshahir", profile="personal", tasks=[TASK], profiles=["gray_background"],
               run_id=run_id, round_id=run_id, stage=STAGE, operation="extract", family="Frozen K4 five-image Conv2 CUDA canary",
               directory=str(directory.resolve()), kernel_slug=slug, expected_version_number=1, expected_input_versions=DATA_PINS,
               expected_checkpoint_sha256={TASK: fixture["model"]["checkpoint_sha256"]},
               exact_trained_kernel_input=TRAINED_INPUT, fixture_sha256=fixture_hash, bundle_sha256=SOURCE_SHA,
               bundle_path=str((dist / "source.zip").resolve()), vendor_sha256=VENDOR_SHA,
               requested_machine_shape="NvidiaTeslaT4", gpu_required=True, wall_seconds=600, save_reserve_seconds=45,
               snn_training=False, human_data_uploaded=False, human_fit_accepted=False)
    code = ("JOB=" + repr(job) + "\nFIXTURE=" + repr(fixture) + "\nSOURCE=" + repr(base64.b64encode(raw).decode()) +
            "\nVENDOR=" + repr(base64.b64encode(vendored).decode()) + "\n" + WORKER)
    compile(code, "<goal40-k4-canary>", "exec")
    document = dict(cells=[
        dict(cell_type="markdown", id="canary-scope", metadata={}, source="# Frozen K4 Conv2 CUDA canary"),
        dict(cell_type="code", id="canary-run", execution_count=None, metadata={}, outputs=[], source=code)],
        metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")),
        nbformat=4, nbformat_minor=5)
    notebook = directory / "canary.ipynb"
    notebook_ref = json_write(notebook, document)
    require(notebook.stat().st_size < 950000, "Canary exceeds original notebook size cap")
    job["notebook_sha256"] = notebook_ref["sha256"]
    metadata = dict(id=slug, title=slug.split("/")[1], code_file=notebook.name, language="python",
                    kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
                    machine_shape="NvidiaTeslaT4", docker_image=OLD_DOCKER, docker_image_pinning_type="original",
                    dataset_sources=old_meta["dataset_sources"], kernel_sources=[TRAINED_INPUT], competition_sources=[])
    metadata_ref = json_write(directory / "kernel-metadata.json", metadata)
    json_write(directory / "job-spec.json", job)
    prepared, _, fingerprint = prepare_job(job)
    require(prepared == metadata, "Offline Kaggle request metadata changed")
    jobs = json_write(dist / "jobs_manifest.json", dict(schema="parallel_vision_jobs_v1", stage=STAGE,
                      run_id=run_id, round_id=run_id, jobs=[job], raw_human_upload=False))
    state = json_write(work / "deployment.json", dict(schema="parallel_vision_deployment_v1",
                       run_id=run_id, jobs_manifest=jobs["path"], jobs={JOB_NAME: dict(job=JOB_NAME, ref=slug,
                       account=job["account"], profile=job["profile"], status="PREPARED_NOT_SUBMITTED")}))
    return json_write(work / "cold_source_preflight.json", dict(
        schema=SCHEMA, status="offline_prepared_not_submitted", run_id=run_id, builder=bind(__file__),
        jobs=jobs, deployment=state, notebook=notebook_ref, metadata=metadata_ref, source_fingerprint=fingerprint,
        original_manifest=old_manifest_ref, original_source_validation=original_validation, original_notebook=old_notebook_ref,
        original_report_sha256=OLD_REMOTE_REPORT_SHA, original_inventory=inventory_ref, exact_original_source=source,
        exact_original_vendor=vendor, registered_ownTRAIN_fixture=lock_ref, prior_cpu_mismatch=cpu_ref,
        fixture=fixture_ref, canonical_fixture_sha256=fixture_hash, cold_import=cold_import, code_compiles=True,
        five_archived_conv3_rows_verified=True, original_reported_torch=original_report["torch"],
        original_actual_GPU_names=["Tesla T4", "Tesla T4"], exact_original_deterministic_flags=list(FLAGS),
        original_pillow_and_cudnn_versions_logged=False, original_docker_requested=OLD_DOCKER,
        real_runtime_and_conv3_array_verification_pending=True, gpu_submitted=False,
        dataset_or_notebook_uploads=0, access_changes=0, humans_uploaded=False, fresh_forwards=0,
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    print(json.dumps(build(parser.parse_args().run_id), indent=2))

