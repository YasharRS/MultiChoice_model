"""Prepare the exact private K4 Conv2 replay for original source_0 ownTRAIN."""
from argparse import ArgumentParser
import ast
import base64
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from shutil import disk_usage
from zipfile import ZipFile
import zlib

import numpy as np

from tools import build_goal40_k4_lower_layer_cuda_canary as base
from tools.kaggle_parallel_vision import prepare_job
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


CANARY_ID = base.PREFIX + "20261112t041632z"
CANARY_REVIEW = base.WORK / "kaggle_parallel_vision" / CANARY_ID / "independent_terminal_review_01.json"
CANARY_SHA = "8493f2876163adf3fbd25ad5060a2de3cf1200dd41d33c714398cf4371df6f81"
SAMPLE_SHA = "5604a5ca9a4c2f456e2c8dc640bea79c929701881f5efdd7ad6ec64e45c56162"
FROZEN_SHA = "a79fa5996a670e2a91acf1bc824bc82cc2ca5341e5e2c9c1c0357f54cab01b98"
PROTOCOL_SHA = "a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518"
SIGNATURE = "be3b98d268aff6b11d5a1eccb38d41fc5f9d0de5d9e9ae627181dbc58e418c76"
PREFIX = "goal40-k4-lower-layer-extract-"
NAME = "vision-g40-k4-conv2-source0"
STAGE = "research_goal40_k4_lower_layer_source0"
SCHEMA = "goal40_k4_lower_layer_source0_cuda_v1"
N = 560
CHUNK = 20
RAW_OUTPUT_BYTES = N * 3 * 400 * 3 * 3 * 4
SCOPE = "Original protocol_01 source_0 ownTRAIN only"
LEVELS = (.68, .74, .8, .86, .92)
DIMS = {"global_sum": ((30, 400), np.dtype("<u2")), "regional_sum": ((30, 400, 3, 3), np.dtype("u1"))}
RUNTIME_FIELDS = ("python", "torch", "torchvision", "numpy", "pillow", "jpeg_library", "cuda_runtime", "cudnn",
                  "gpu_name", "capability", "cudnn_benchmark", "cudnn_deterministic", "cudnn_allow_tf32",
                  "matmul_allow_tf32", "deterministic_algorithms", "torch_threads", "vendored_spyketorch")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def canary():
    ref = base.sealed(CANARY_REVIEW, CANARY_SHA)
    receipt = read(checked(ref))
    require(receipt["classification"] == "exact_cuda_conv3_parity_verified" and receipt["fixture_passed"]
            and receipt["terminal_status"] == "COMPLETE" and receipt["version"] == 1
            and receipt["exact_rows"] == receipt["forwards_completed"] == 5
            and receipt["five_expected_Conv3_rows_rehashed"] and receipt["published_backup"]["files"] == 6
            and not receipt["human_outcomes_opened"], "The corrected exact v1 CUDA canary has not been independently verified")
    evidence = receipt["provenance"]
    job, = read(checked(evidence["jobs_manifest"]))["jobs"]
    cold = read(checked(evidence["cold_build"]))
    path = checked(cold["notebook"])
    require(job["notebook_sha256"] == cold["notebook"]["sha256"] and job["profile"] == "personal"
            and job["account"] == "yasharrshahir" and job["expected_input_versions"] == base.DATA_PINS
            and job["exact_trained_kernel_input"] == base.TRAINED_INPUT
            and job["bundle_sha256"] == base.SOURCE_SHA and job["vendor_sha256"] == base.VENDOR_SHA,
            "The independently verified canary source or inputs changed")
    source = base.notebook_source(path)
    values = {}
    lines = source.splitlines(keepends=True)
    for line in lines[:4]:
        name, value = line.split("=", 1)
        values[name] = ast.literal_eval(value)
    require(set(values) == {"JOB", "FIXTURE", "SOURCE", "VENDOR"} and values["JOB"]["kernel_slug"] == receipt["ref"]
            and sha256(canonical(values["FIXTURE"])).hexdigest() == job["fixture_sha256"],
            "Canary embedded fixture differs from the verified notebook")
    metadata = read(checked(cold["metadata"]))
    require(metadata["docker_image"] == base.OLD_DOCKER and metadata["is_private"] and metadata["enable_gpu"]
            and metadata["machine_shape"] == "NvidiaTeslaT4" and metadata["kernel_sources"] == [base.TRAINED_INPUT],
            "Keep the original private canary request metadata")
    raw, vendor = (base64.b64decode(values[key], validate=True) for key in ("SOURCE", "VENDOR"))
    require(sha256(raw).hexdigest() == base.SOURCE_SHA and sha256(vendor).hexdigest() == base.VENDOR_SHA,
            "Canary embedded source archive bytes changed")
    return ref, receipt, cold["notebook"], metadata, values["FIXTURE"], raw, vendor, "".join(lines[4:])


def digest_selected_rows(path, positions, rows):
    result = {i: {} for i in positions}
    with ZipFile(path) as archive:
        for name, (tail, expected_dtype) in DIMS.items():
            with archive.open(f"trained__{name}.npy") as member:
                version = np.lib.format.read_magic(member)
                require(version in ((1, 0), (2, 0)), "Unexpected archived NumPy array format")
                header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                shape, fortran, dtype = header(member)
                require(shape == (rows, *tail) and not fortran and dtype == expected_dtype,
                        "Frozen Conv3 dtype, geometry or order changed")
                start = member.tell()
                item_size = int(np.prod(tail)) * dtype.itemsize
                for offset, i in sorted((off, i) for i, off in positions.items()):
                    member.seek(start + offset * item_size)
                    payload = member.read(item_size)
                    require(len(payload) == item_size, "Archived Conv3 row incomplete")
                    result[i][name] = dict(shape=list(tail), dtype=str(dtype), sha256=sha256(payload).hexdigest())
    return result


def extraction_fixture(original, receipt):
    lock_ref = base.sealed(base.OUT / "lower_layer_forward_registration_01.json", base.FIXTURE_SHA)
    lock = read(checked(lock_ref))
    case = lock["cases"]["4class"]
    references = dict(registration=lock_ref, pixels=case["original_JPEG_manifest"], frozen=case["frozen_conv3_manifest"],
                      protocol=lock["protocol"])
    require(references["pixels"]["sha256"] == SAMPLE_SHA and references["frozen"]["sha256"] == FROZEN_SHA
            and references["protocol"]["sha256"] == PROTOCOL_SHA
            and case["model"] == original["model"] and lock["epochs"] == original["epochs"] == [[0, 5], [5, 15], [15, 30]],
            "Original protected data or fixed temporal summary differs")
    pixels, frozen, protocol = (read(checked(references[key])) for key in ("pixels", "frozen", "protocol"))
    fold = protocol["tasks"]["4class"]["folds"]["source"][0]
    require(pixels["status"] == "original_JPEGs_verified" and pixels["version"] == 32
            and not pixels["raw_human_data_read"] and not pixels["held_human_outcomes_read"]
            and pixels["case_manifest"] == references["frozen"] and pixels["protocol"] == references["protocol"]
            and fold["train_signature"] == SIGNATURE and fold["train_rows"] == 11200
            and not set(fold["train_ids"]) & set(fold["validation_ids"]),
            "Original outcome-free ownTRAIN pixels and source fold required")
    wanted = {row["index"]: row for row in pixels["rows"]}
    groups = defaultdict(list)
    for row in wanted.values():
        groups[row["source_id"]].append((row["label"], row["noise_level"]))
    require(len(wanted) == len(pixels["rows"]) == N and set(groups) == set(fold["train_ids"])
            and len(groups) == 112 and all(len(set(label for label, _ in cells)) == 1
                and sorted(noise for _, noise in cells) == list(LEVELS) for cells in groups.values())
            and Counter((r["label"], r["noise_level"]) for r in wanted.values())
            == {(i, noise): 28 for i in range(4) for noise in LEVELS}, "Original ownTRAIN stimulus coverage differs")
    output = {}
    archive_refs = []
    for chunk in frozen["chunks"]:
        row_ref = dict(path=chunk["rows_path"], sha256=chunk["rows_sha256"])
        rows = read(checked(row_ref))
        positions = {}
        for offset, old in enumerate(rows):
            i = old["row_index"]
            if old["split"] != "test_noisy" or i not in wanted:
                continue
            row = wanted[i]
            relative = PurePosixPath(old["input"]["relative_path"])
            require(i not in output and i not in positions and not relative.is_absolute() and ".." not in relative.parts
                    and PurePosixPath(row["relative_path"]) == PurePosixPath("4-class/4-class/test_noisy") / relative
                    and all(row[k] == old[k] for k in ("source_id", "label", "noise_level"))
                    and old["input"]["kind"] == "original_TEST_file"
                    and row["sha256"] == old["input"]["image_sha256"],
                    "Original image identity or cached row alignment changed")
            checked(dict(path=row["path"], sha256=row["sha256"]))
            positions[i] = offset
            output[i] = dict(index=i, source_id=row["source_id"], label=row["label"], noise_level=row["noise_level"],
                             relative_path=str(relative), jpeg_sha256=row["sha256"])
        if positions:
            array = dict(path=chunk["array_path"], sha256=chunk["sha256"])
            require(len(rows) == chunk["n"], "Frozen row counts differ")
            for i, expected in digest_selected_rows(checked(array), positions, len(rows)).items():
                output[i]["expected_conv3"] = expected
            archive_refs.append(dict(array=array, rows=row_ref, selected_indices=sorted(positions)))
    require(set(output) == set(wanted), "Missing original Conv3 cache rows")
    first = [row["index"] for row in original["rows"]]
    require(len(first) == len(set(first)) == 5 and [row["index"] for row in receipt["rows"]] == first,
            "Existing successful canary order changed")
    for row, verified in zip(original["rows"], receipt["rows"], strict=True):
        index = row["index"]
        require(row == output[index] and verified["exact_conv3"]
                and verified["archived_conv3"] == row["expected_conv3"], "Exact canary hashes changed")
    return dict(original, schema=SCHEMA,
                rows=[output[i] for i in first + sorted(set(output) - set(first))],
                runtime_gate={k: receipt["runtime"][k] for k in RUNTIME_FIELDS}), references, archive_refs


FLUSH = '''
def flush_chunk():
    if not batch_arrays:
        return
    filename = f"conv2_chunk_{len(report['chunks']):03d}.npz"
    artifact = root / filename
    pending = artifact.with_suffix(".tmp")
    with pending.open("xb") as handle:
        np.savez_compressed(handle, indices=np.asarray(batch_indices, dtype=np.int32),
                            conv2_epoch_regional=np.stack(batch_arrays))
    pending.replace(artifact)
    report["chunks"].append(dict(file=filename, sha256=digest_path(artifact), bytes=artifact.stat().st_size,
                                 indices=batch_indices.copy(), n=len(batch_arrays)))
    batch_indices.clear()
    batch_arrays.clear()
'''


def full_worker(verified):
    before = '            artifact = root / f"conv2_{index:03d}.npz"'
    after = '    require(state_sha256(model) == identity["parameter_sha256"]'
    start = verified.index(before)
    stop = verified.index(after, start)
    replacement = '''            batch_arrays.append(epochs)
            batch_indices.append(index)
            row["conv2_epoch_regional"] = array_identity(epochs)
        report["rows"].append(row)
        if not exact:
            flush_chunk()
            save()
            raise ValueError(f"Conv3 parity failed for bound source_0 row {index}")
        if len(batch_arrays) == JOB["chunk_size"]:
            flush_chunk()
            save()
            print(f"VISION_K4_CONV2 done={report['forwards_completed']} total=560", flush=True)
    flush_chunk()
    require([row["index"] for row in report["rows"]] == [row["index"] for row in FIXTURE["rows"]]
            and [i for chunk in report["chunks"] for i in chunk["indices"]] ==
                [row["index"] for row in FIXTURE["rows"]], "Exact source_0 output coverage differs")
'''
    source = verified[:start] + replacement + verified[stop:]
    substitutions = (
        ("import zipfile", "import zipfile\nimport zlib\n\nFIXTURE = json.loads(zlib.decompress(base64.b64decode(FIXTURE_ZLIB, validate=True)))"),
        ("goal40_k4_lower_layer_canary", "goal40_k4_lower_layer_extraction"),
        ("goal40_k4_frozen_case_source", "goal40_k4_source0_frozen_case_source"),
        ('rows=[], images_planned=5, forwards_completed=0,', 'rows=[], chunks=[], images_planned=560, forwards_completed=0,'),
        ('    report.update(status="running", identity=identity,', '    require(all(runtime[k] == v for k, v in FIXTURE["runtime_gate"].items()),\n'
         '            "Numerical runtime differs from verified five-image canary")\n'
         '    batch_indices, batch_arrays = [], []\n'
         '    report.update(status="running", identity=identity,'),
        ('    for fixture in FIXTURE["rows"]:', FLUSH + '\n    for fixture in FIXTURE["rows"]:'),
        ('report["forwards_completed"] == 5 and', 'report["forwards_completed"] == 560 and'),
        ('"verified_exact_cuda_canary" if report["all_rows_bit_exact"]', '"verified_exact_cuda_source0_extraction" if report["all_rows_bit_exact"]'),
    )
    # The chunk writer closes over the original worker's NumPy import and report.
    for old, new in substitutions:
        if old == '    for fixture in FIXTURE["rows"]:':
            new = "\n".join("    " + line if line else line for line in FLUSH.splitlines()) + "\n\n" + old
        require(source.count(old) == 1, "Verified canary worker anchor changed: " + old)
        source = source.replace(old, new, 1)
    return source


def build(run_id):
    require(re.fullmatch(PREFIX + r"\d{8}t\d{6}z", run_id) is not None, "Use a fresh timestamped extraction run ID")
    dist, work = base.ROOT / "dist/kaggle_parallel_vision" / run_id, base.WORK / "kaggle_parallel_vision" / run_id
    require(not dist.exists() and not work.exists() and disk_usage(base.WORK).free >= 128 * 2**20,
            "Expected fresh output and 128 MiB free for artifact preservation")
    receipt_ref, receipt, canary_notebook, metadata, original, source, vendor, worker = canary()
    fixture, references, archives = extraction_fixture(original, receipt)
    packed = base64.b64encode(zlib.compress(canonical(fixture), level=9)).decode()
    require(json.loads(zlib.decompress(base64.b64decode(packed, validate=True))) == fixture,
            "Portable source_0 capsule roundtrip changed")
    fixture_sha = sha256(canonical(fixture)).hexdigest()
    work.mkdir(parents=True)
    import_result = base.check_source(source, vendor, work)
    dist.mkdir(parents=True)
    (dist / "source.zip").write_bytes(source)
    (dist / "vendor.zip").write_bytes(vendor)
    fixture_ref = base.json_write(dist / "fixture.json", fixture)
    directory = dist / NAME
    directory.mkdir()
    slug = f"yasharrshahir/{NAME}-{run_id.removeprefix(PREFIX)}"
    job = dict(job=NAME, account="yasharrshahir", profile="personal", tasks=["4class"], profiles=["gray_background"],
               run_id=run_id, round_id=run_id, stage=STAGE, operation="extract",
               family="Frozen K4 source_0 Conv2 extraction", directory=str(directory.resolve()), kernel_slug=slug,
               expected_version_number=1, expected_input_versions=base.DATA_PINS,
               expected_checkpoint_sha256={"4class": fixture["model"]["checkpoint_sha256"]},
               exact_trained_kernel_input=base.TRAINED_INPUT, fixture_sha256=fixture_sha, bundle_sha256=base.SOURCE_SHA,
               bundle_path=str((dist / "source.zip").resolve()), vendor_sha256=base.VENDOR_SHA, chunk_size=CHUNK,
               requested_machine_shape="NvidiaTeslaT4", gpu_required=True, wall_seconds=900, save_reserve_seconds=60,
               snn_training=False, human_data_uploaded=False, human_fit_accepted=False)
    code = ("JOB=" + repr(job) + "\nFIXTURE_ZLIB=" + repr(packed) + "\nSOURCE=" + repr(base64.b64encode(source).decode())
            + "\nVENDOR=" + repr(base64.b64encode(vendor).decode()) + "\n" + full_worker(worker))
    compile(code, "<goal40-k4-source0-extraction>", "exec")
    document = dict(cells=[
        dict(cell_type="markdown", id="k4-conv2-scope", metadata={}, source="# K4 source_0 Conv2 feature extraction"),
        dict(cell_type="code", id="k4-conv2-run", execution_count=None, metadata={}, outputs=[], source=code)],
        metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")),
        nbformat=4, nbformat_minor=5)
    notebook = directory / "extract.ipynb"
    notebook_ref = base.json_write(notebook, document)
    require(notebook.stat().st_size < 950000, "Prepared notebook exceeds the existing 950 kB source cap")
    job["notebook_sha256"] = notebook_ref["sha256"]
    metadata.update(id=slug, title=slug.split("/")[1], code_file=notebook.name)
    metadata_ref = base.json_write(directory / "kernel-metadata.json", metadata)
    base.json_write(directory / "job-spec.json", job)
    prepared, _, fingerprint = prepare_job(job)
    require(prepared == metadata, "Offline Kaggle request differs")
    jobs = base.json_write(dist / "jobs_manifest.json", dict(schema="parallel_vision_jobs_v1", stage=STAGE,
                            run_id=run_id, round_id=run_id, jobs=[job], raw_human_upload=False))
    state = base.json_write(work / "deployment.json", dict(schema="parallel_vision_deployment_v1",
                    run_id=run_id, jobs_manifest=jobs["path"], jobs={NAME: dict(job=NAME, ref=slug,
                    account=job["account"], profile=job["profile"], status="PREPARED_NOT_SUBMITTED")}))
    return base.json_write(work / "cold_source_preflight.json", dict(
        schema=SCHEMA, status="offline_prepared_not_submitted", run_id=run_id, builder=bind(__file__),
        jobs=jobs, deployment=state, notebook=notebook_ref, metadata=metadata_ref, source_fingerprint=fingerprint,
        parent_canary_review=receipt_ref, exact_canary_notebook=canary_notebook,
        fixture=fixture_ref, canonical_fixture_sha256=fixture_sha, compressed_fixture_base64_bytes=len(packed),
        exact_bound_references=references, archived_row_chunks=archives, fixture_rows=N, ownTRAIN_sources=112,
        expected_output_chunks=N//CHUNK, uncompressed_Conv2_output_bytes=RAW_OUTPUT_BYTES,
        notebook_bytes=notebook.stat().st_size, local_free_bytes=disk_usage(base.WORK).free,
        exact_original_source_sha256=base.SOURCE_SHA, exact_original_vendor_sha256=base.VENDOR_SHA,
        cold_import=import_result, code_compiles=True, no_held_data_used=True, held_metadata_only_for_membership_check=True,
        human_outcomes_opened=False, dataset_or_notebook_uploads=0, access_changes=0, gpu_submitted=False,
        actual_GPU_bank_verification_pending=True, new_fits=0, fresh_forwards=0,
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    print(json.dumps(build(parser.parse_args().run_id), indent=2))

