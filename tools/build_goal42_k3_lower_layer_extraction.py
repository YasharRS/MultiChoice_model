"""Build an offline private K3 Conv2 extraction gated by five exact Conv3 replays."""

from argparse import ArgumentParser
import ast
import base64
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from shutil import disk_usage
import zlib

from tools import build_goal40_k4_lower_layer_cuda_canary as archived
from tools import build_goal40_k4_lower_layer_extraction as shared
from tools.kaggle_parallel_vision import prepare_job
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


ROOT, WORK = archived.ROOT, archived.WORK
TASK = "3class"
NAME = "vision-g42-k3-conv2-source0"
PREFIX = "goal42-k3-lower-layer-extract-"
STAGE = "research_goal42_k3_lower_layer_source0"
SCHEMA = "goal42_k3_lower_layer_source0_cuda_v1"
REPORT_ROOT = "goal42_k3_lower_layer_extraction/"
TRAINED_KERNEL = "ibrainbytes/snn-3c-k8teach-20261031t201300z/1"
SOURCE_SHA = "aac2adb425e05668bc83b5fbc5f905534ecf730f998c3ab8d077ac9266dc1853"
VENDOR_SHA = archived.VENDOR_SHA
DATA_PINS = archived.DATA_PINS
DOCKER = archived.OLD_DOCKER
ORIGINAL_ID = "20261031t201300z-frozen-cases-3c"
OLD = ROOT.parent / "Multichoice_model" / "dist/kaggle_parallel_vision" / ORIGINAL_ID
OLD_WORK = WORK / "kaggle_parallel_vision" / ORIGINAL_ID
OLD_MANIFEST_SHA = "3cdb864a9edea69664bb0644e9bdcf162aab3efa3aaf10fd9e7567272bcfae6a"
ORIGINAL_REPORT_SHA = "c7b5cd79e26b09e6a3817afd57ba6cbbf868147e33724435d853f4eb6d4bcaff"
PIXEL_SHA = "caeedc99b5378e8d398840e38d6479074eed69355f55f3d28692aef4d27f5100"
FROZEN_SHA = "94123d98c5f6323ec1e4bee26fe733df4717e021dc6ca8a9e948c9e4399410ad"
CHECKPOINT_SHA = "616ebd934558704b008775f0004190416cc52743733284bab47b030aded5a966"
SIGNATURE = "c7a195f91c4bb112ed11280be60c8cbda40eaffb62c1cc2a8e6d403e74f8477d"
PROTOCOL_SHA = shared.PROTOCOL_SHA
LEVELS = shared.LEVELS
EPOCHS = [[0, 5], [5, 15], [15, 30]]
CANARY_ROWS, IMAGES, CHUNK = 5, 420, 20
PIXEL_ROOT = PurePosixPath("3-class_sim/3-class_sim/test_noisy")
IDENTITY_FIELDS = ("source_id", "label", "noise_level")
canonical = shared.canonical


def original_source():
    manifest = archived.sealed(OLD / "jobs_manifest.json", OLD_MANIFEST_SHA)
    job, = read(checked(manifest))["jobs"]
    meta_ref = bind(OLD / "vision-cases-3c/kernel-metadata.json")
    meta = read(checked(meta_ref))
    notebook = archived.sealed(Path(job["directory"]) / meta["code_file"], job["notebook_sha256"])
    official = bind(OLD_WORK / "source_validation.json")
    official_data = read(checked(official))
    inventory_ref = bind(OLD_WORK / "artifact_inventory/vision-cases-3c.json")
    inventory = read(checked(inventory_ref))
    require(job["job"] == "vision-cases-3c" and job["expected_input_versions"] == DATA_PINS
            and job["kernel_slug"] == meta["id"] == inventory["ref"] == official_data["ref"]
            and official_data["version"] == inventory["version_number"] == 1
            and official_data["status"] == "verified_exact_private_v1" and inventory["backup_complete"]
            and meta["docker_image"] == DOCKER and meta["docker_image_pinning_type"] == "original"
            and meta["kernel_sources"] == [TRAINED_KERNEL]
            and job["exact_trained_kernel_input"] == official_data["trained_input_requested"] == TRAINED_KERNEL
            and official_data["source_bundle_sha256"] == SOURCE_SHA,
            "The exact original K3 source, runtime or inputs changed")
    published = {r["name"]: {"path": r["local_path"], "sha256": r["sha256"]}
                 for r in inventory["files"] if r["currently_published"] and r["backup_status"] in ("downloaded", "verified")}
    report_ref = published["research_outputs/report.json"]
    report = read(checked(report_ref))
    require(report_ref["sha256"] == ORIGINAL_REPORT_SHA and report["status"] == "complete"
            and report["version_number"] == 1 and report["ref"] == inventory["ref"]
            and report["torch"] == dict(version="2.11.0+cu128", cuda_runtime="12.8",
                                        cuda_available=True, devices=2),
            "Require the actual original K3 CUDA runtime proof")
    devices = [published[f"research_outputs/feature_cache/shard{i}/cache_manifest.json"] for i in range(2)]
    for i, ref in enumerate(devices):
        observed = read(checked(ref))
        require(observed["status"] == "complete" and observed["device"] == f"cuda:{i}"
                and observed["gpu_name"] == "Tesla T4", "Require both original actual T4 shard records")
    source = archived.sealed(OLD / "source.zip", SOURCE_SHA)
    vendor = archived.sealed(OLD / "vendor.zip", VENDOR_SHA)
    raw, vendored = (checked(ref).read_bytes() for ref in (source, vendor))
    for name, line, expected in zip(("SOURCE", "VENDOR"), archived.notebook_source(checked(notebook)).splitlines()[1:3],
                                    (raw, vendored), strict=True):
        lhs, rhs = line.split("=", 1)
        require(lhs == name and base64.b64decode(ast.literal_eval(rhs), validate=True) == expected,
                "Original notebook embedded archive does not match the immutable bytes")
    original = read(checked(manifest))
    proof = dict(manifest=manifest, metadata=meta_ref, notebook=notebook, source_validation=official,
                 inventory=inventory_ref, worker_report=report_ref, devices=devices,
                 exact_original_source=source, exact_original_vendor=vendor)
    return job, original["vendor_provenance"], raw, vendored, proof


def make_fixture(job, vendor):
    lock_ref = archived.sealed(archived.OUT / "lower_layer_forward_registration_01.json", archived.FIXTURE_SHA)
    lock = read(checked(lock_ref))
    case = lock["cases"][TASK]
    refs = dict(fixture_registration=lock_ref, frozen=case["frozen_conv3_manifest"],
                pixels=case["original_JPEG_manifest"], protocol=lock["protocol"])
    require(refs["frozen"]["sha256"] == FROZEN_SHA and refs["pixels"]["sha256"] == PIXEL_SHA
            and refs["protocol"]["sha256"] == PROTOCOL_SHA and lock["epochs"] == EPOCHS
            and not lock["human_outcomes_opened"], "The original K3 source and event summary lock changed")
    frozen, pixels, protocol = (read(checked(refs[k])) for k in ("frozen", "pixels", "protocol"))
    fold = protocol["tasks"][TASK]["folds"]["source"][0]
    model = case["model"]
    model_old = job["trained_case"]
    require(frozen["cases"]["trained"] == model and model["checkpoint_sha256"] == CHECKPOINT_SHA
            and model_old["weight_sha256"] == case["checkpoint"]["sha256"] == CHECKPOINT_SHA
            and model_old["metadata_sha256"] == case["metadata"]["sha256"] == model["checkpoint_metadata_sha256"]
            and model_old["parameter_sha256"] == model["parameter_sha256"]
            and model["profile"] == "gray_background"
            and model["model_settings"] == dict(conv1_t=5., conv2_t=5., conv3_t=10.)
            and vendor["commit_id"] == "aa302c77cb61de6ec64e40927313137a9855ec6a"
            and pixels["status"] == "original_JPEGs_verified" and pixels["version"] == 32
            and pixels["case_manifest"] == refs["frozen"] and pixels["protocol"] == refs["protocol"]
            and not pixels["raw_human_data_read"] and not pixels["held_human_outcomes_read"]
            and fold["train_signature"] == SIGNATURE and fold["train_rows"] == 8400
            and not set(fold["train_ids"]) & set(fold["validation_ids"]),
            "K3 weights, activation, original JPEGs or source_0 ownership changed")
    for key in ("checkpoint", "metadata"):
        checked(case[key])
    original = job["reference_test"]["test_noisy"]
    wanted = {row["index"]: row for row in pixels["rows"]}
    require(len(wanted) == len(pixels["rows"]) == IMAGES
            and set(r["source_id"] for r in wanted.values()) == set(fold["train_ids"])
            and len(fold["train_ids"]) == 84
            and Counter((r["source_id"], r["noise_level"]) for r in wanted.values()) ==
                Counter({(s,n):1 for s in fold["train_ids"] for n in LEVELS})
            and Counter((r["label"], r["noise_level"]) for r in wanted.values()) ==
                Counter({(i,n):28 for i in range(3) for n in LEVELS}),
            "Original 84 sources, five masks and 420 K3 inputs required")
    output, archive_refs = {}, []
    for chunk in frozen["chunks"]:
        row_ref = dict(path=chunk["rows_path"], sha256=chunk["rows_sha256"])
        rows = read(checked(row_ref))
        positions = {}
        for offset, row in enumerate(rows):
            i = row["row_index"]
            if row["split"] != "test_noisy" or i not in wanted:
                continue
            pixel = wanted[i]
            origin = row["input"]
            relative = PurePosixPath(origin["relative_path"])
            require(i not in output and not relative.is_absolute() and ".." not in relative.parts
                    and all(row[k] == pixel[k] for k in IDENTITY_FIELDS)
                    and origin["kind"] == "original_TEST_file"
                    and PurePosixPath(pixel["relative_path"]) == PIXEL_ROOT / relative
                    and pixel["sha256"] == origin["image_sha256"] == original["image_sha256"][i],
                    "Original JPEG or frozen Conv3 row alignment changed")
            checked(dict(path=pixel["path"], sha256=pixel["sha256"]))
            positions[i] = offset
            output[i] = dict(index=i, relative_path=str(relative), jpeg_sha256=pixel["sha256"],
                             **{k:pixel[k] for k in IDENTITY_FIELDS})
        if not positions:
            continue
        array_ref = dict(path=chunk["array_path"], sha256=chunk["sha256"])
        for i, expected in shared.digest_selected_rows(checked(array_ref), positions, len(rows)).items():
            output[i]["expected_conv3"] = expected
        archive_refs.append(dict(array=array_ref, rows=row_ref, selected_indices=sorted(positions)))
    first = [row["index"] for row in case["rows"]]
    require(len(first) == len(set(first)) == CANARY_ROWS and set(first) <= output.keys()
            and output.keys() == wanted.keys()
            and [output[i]["noise_level"] for i in first] == list(LEVELS),
            "Require all 420 exact Conv3 references and original five-row gate order")
    fixture = dict(schema=SCHEMA, model=model, epochs=EPOCHS,
                   sample_order_sha256=original["sample_order_sha256"], gate_indices=first,
                   rows=[output[i] for i in first + sorted(output.keys() - set(first))],
                   vendored_spyketorch={k:vendor[k] for k in ("distribution", "version", "commit_id")})
    return fixture, refs, archive_refs


def worker_source():
    """Use the validated K4 worker mechanics with an in-run K3 parity gate."""
    source = shared.full_worker(archived.WORKER)
    changes = (
        ("goal40_k4_lower_layer_extraction", REPORT_ROOT.rstrip("/")),
        ("goal40_k4_source0_frozen_case_source", "goal42_k3_source0_frozen_case_source"),
        ('get_task("4class")', 'get_task("3class")'),
        ('len(manifest) == 720', 'len(manifest) == 540'),
        ('metadata, "4class", device', 'metadata, "3class", device'),
        ('images_planned=560, forwards_completed=0,',
         'images_planned=420, forwards_completed=0, canary_passed=False,'),
        ('    require(all(runtime[k] == v for k, v in FIXTURE["runtime_gate"].items()),\n'
         '            "Numerical runtime differs from verified five-image canary")\n', ''),
        ('    for fixture in FIXTURE["rows"]:\n',
         '    for fixture in FIXTURE["rows"]:\n'
         '        if report["forwards_completed"] >= 5:\n'
         '            require(report["canary_passed"], "Full extraction reached before the parity gate")\n'),
        ('        if len(batch_arrays) == JOB["chunk_size"]:\n',
         '        if report["forwards_completed"] == 5:\n'
         '            require([row["index"] for row in report["rows"]] == FIXTURE["gate_indices"]\n'
         '                    and all(row["exact_conv3"] for row in report["rows"]), "Five-image parity gate failed")\n'
         '            gate = root / "canary_gate.json"\n'
         '            gate_tmp = gate.with_suffix(".tmp")\n'
         '            gate_tmp.write_text(json.dumps(dict(status="verified_exact_cuda_canary",\n'
         '                fixture_sha256=JOB["fixture_sha256"], ref=JOB["kernel_slug"], version_number=1,\n'
         '                forwards_completed=5, indices=FIXTURE["gate_indices"], rows=report["rows"],\n'
         '                runtime=runtime, elapsed_seconds=time.monotonic()-start), allow_nan=False) + "\\n",\n'
         '                encoding="utf-8")\n'
         '            gate_tmp.replace(gate)\n'
         '            report["canary_passed"] = True\n'
         '            report["canary_gate_sha256"] = digest_path(gate)\n'
         '            save()\n'
         '            print("VISION_K3_CONV2 gate=5/5 exact", flush=True)\n'
         '        if len(batch_arrays) == JOB["chunk_size"]:\n'),
        ('VISION_K4_CONV2 done={report[\'forwards_completed\']} total=560',
         'VISION_K3_CONV2 done={report[\'forwards_completed\']} total=420'),
        ('report["forwards_completed"] == 560 and',
         'report["canary_passed"] and report["forwards_completed"] == 420 and'),
        ('CUDA Conv3 hashes did not reproduce the complete canary',
         'CUDA Conv3 hashes did not reproduce the complete K3 extraction'),
    )
    for before, after in changes:
        require(source.count(before) == 1, "K4 worker reuse anchor changed: " + before)
        source = source.replace(before, after, 1)
    return source


def build(run_id, account="aahm18766", profile="aahm18766"):
    require(re.fullmatch(PREFIX + r"\d{8}t\d{6}z", run_id) is not None
            and re.fullmatch(r"[a-z0-9][a-z0-9-]{1,29}", account) and profile,
            "Use a fresh Goal42 extraction ID and isolated account/profile")
    dist, work = ROOT / "dist/kaggle_parallel_vision" / run_id, WORK / "kaggle_parallel_vision" / run_id
    require(not dist.exists() and not work.exists() and disk_usage(WORK).free >= 128 * 2**20,
            "Require fresh paths and enough room for complete artifact preservation")
    prior_job, vendor_info, raw, vendor, original = original_source()
    fixture, references, archives = make_fixture(prior_job, vendor_info)
    fixture_bytes = canonical(fixture)
    digest = sha256(fixture_bytes).hexdigest()
    packed = base64.b64encode(zlib.compress(fixture_bytes, level=9)).decode()
    require(json.loads(zlib.decompress(base64.b64decode(packed, validate=True))) == fixture,
            "Exact portable K3 fixture did not roundtrip")
    work.mkdir(parents=True)
    archived.check_source(raw, vendor, work)
    dist.mkdir(parents=True)
    (dist / "source.zip").write_bytes(raw)
    (dist / "vendor.zip").write_bytes(vendor)
    fixture_ref = archived.json_write(dist / "fixture.json", fixture)
    directory = dist / NAME
    directory.mkdir()
    slug = f"{account}/{NAME}-{run_id.removeprefix(PREFIX)}"
    job = dict(job=NAME, account=account, profile=profile, tasks=[TASK], profiles=["gray_background"],
               run_id=run_id, round_id=run_id, stage=STAGE, operation="extract",
               family="Frozen K3 Conv2 extraction with exact Conv3 canary",
               directory=str(directory.resolve()), kernel_slug=slug, expected_version_number=1,
               expected_input_versions=DATA_PINS, expected_checkpoint_sha256={TASK:CHECKPOINT_SHA},
               exact_trained_kernel_input=TRAINED_KERNEL, fixture_sha256=digest, bundle_sha256=SOURCE_SHA,
               bundle_path=str((dist / "source.zip").resolve()), vendor_sha256=VENDOR_SHA, chunk_size=CHUNK,
               requested_machine_shape="NvidiaTeslaT4", gpu_required=True, wall_seconds=900, save_reserve_seconds=60,
               snn_training=False, human_data_uploaded=False, human_fit_accepted=False)
    code = ("JOB=" + repr(job) + "\nFIXTURE_ZLIB=" + repr(packed) + "\nSOURCE="
            + repr(base64.b64encode(raw).decode()) + "\nVENDOR=" + repr(base64.b64encode(vendor).decode())
            + "\n" + worker_source())
    compile(code, "<goal42-k3-source0-extraction>", "exec")
    notebook = directory / "extract.ipynb"
    notebook_ref = archived.json_write(notebook, dict(cells=[
        dict(cell_type="markdown", id="k3-conv2-scope", metadata={}, source="# K3 source_0 frozen Conv2 extraction"),
        dict(cell_type="code", id="k3-conv2-run", execution_count=None, metadata={}, outputs=[], source=code)],
        metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")),
        nbformat=4, nbformat_minor=5))
    require(notebook.stat().st_size < 950000, "Notebook exceeds the proven upload bound")
    job["notebook_sha256"] = notebook_ref["sha256"]
    metadata = dict(id=slug, title=slug.split("/")[1], code_file=notebook.name, language="python",
                    kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
                    machine_shape="NvidiaTeslaT4", docker_image=DOCKER, docker_image_pinning_type="original",
                    dataset_sources=[f"{pin['owner']}/{name}" for name,pin in DATA_PINS.items()],
                    kernel_sources=[TRAINED_KERNEL], competition_sources=[])
    metadata_ref = archived.json_write(directory / "kernel-metadata.json", metadata)
    archived.json_write(directory / "job-spec.json", job)
    prepared, _, fingerprint = prepare_job(job)
    require(prepared == metadata, "Offline Kaggle request metadata differs")
    jobs = archived.json_write(dist / "jobs_manifest.json", dict(schema="parallel_vision_jobs_v1", stage=STAGE,
                 run_id=run_id, round_id=run_id, jobs=[job], raw_human_upload=False))
    state = archived.json_write(work / "deployment.json", dict(schema="parallel_vision_deployment_v1",
                 run_id=run_id, jobs_manifest=jobs["path"], jobs={NAME:dict(job=NAME, ref=slug, account=account,
                 profile=profile, status="PREPARED_NOT_SUBMITTED")}))
    return archived.json_write(work / "cold_source_preflight.json", dict(
        schema=SCHEMA, status="offline_prepared_not_submitted", run_id=run_id, builder=bind(__file__),
        jobs=jobs, deployment=state, notebook=notebook_ref, metadata=metadata_ref, source_fingerprint=fingerprint,
        fixture=fixture_ref, canonical_fixture_sha256=digest, original_source=original,
        exact_bound_references=references, archived_row_chunks=archives, fixture_rows=IMAGES,
        ownTRAIN_sources=84, gate_rows=CANARY_ROWS, expected_output_chunks=IMAGES//CHUNK,
        notebook_bytes=notebook.stat().st_size, local_free_bytes=disk_usage(WORK).free,
        cold_import="archived_source_isolated_imports_pass", code_compiles=True,
        human_outcomes_opened=False, held_outcomes_opened=False, human_data_uploaded=False,
        dataset_or_notebook_uploads=0, access_changes=0, gpu_submitted=False,
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--account", default="aahm18766")
    parser.add_argument("--profile", default="aahm18766")
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))
