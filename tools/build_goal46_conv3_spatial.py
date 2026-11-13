"""Prepare and audit the six independent frozen Conv3 spatial shards."""
from argparse import ArgumentParser
import base64
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import disk_usage
from zipfile import ZipFile, ZIP_DEFLATED
import zlib

from tools import goal46_conv3_spatial_worker as worker
from tools import private_artifact_archive as private
from tools import kaggle_parallel_vision as api
from tools.compare_goal38_sensory_reporting import save_new
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
HISTORY = ROOT.parent / "Multichoice_model"
RUN_PREFIX = "goal46-conv3-spatial-"
OUTPUT_DIR = "conv3_spatial"
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435"
DATASET = "yasharrs/eth-animal"
DATA_PIN = dict(owner="yasharrs", version=32, version_id=18624252)
VENDOR_SHA = "9af22cb2b52cceb24630b0659dd868900aa39a17e812913ee289496f15a67bcb"
TASKS = {
    "3class": dict(n=420, name="t11", accounts=(("yasharrs", "yasharrs"), ("yshahir", "yshahir"),
                                                ("aahm18766", "aahm18766")),
                   old="goal42-k3-lower-layer-extract-20261112t061524z",
                   fixture_sha="4fcfaf990b95ad2e097c3ec89fdc24367cfa9bf999f78ab6a408f7f60af97560",
                   source_sha="aac2adb425e05668bc83b5fbc5f905534ecf730f998c3ab8d077ac9266dc1853",
                   weights="ibrainbytes/snn-3c-k8teach-20261031t201300z/1"),
    "4class": dict(n=560, name="W0", accounts=(("yasharrshahir", "personal"), ("ibrainbytes", "ibrainbytes"),
                                               ("barekati77", "barekati77")),
                   old="goal40-k4-lower-layer-extract-20261112t042436z",
                   fixture_sha="4714a6bc56f3b3ace1446633e56af695946c0f89e2578212802c1929584dc557",
                   source_sha="51ed4ca72cb0596f33c0c82cdb1ce2521d4fe61bf6e3fba00f5969baaba0ed80",
                   weights="aahm18766/snn-4c-k8teach-20261031t201300z/1"),
}
PORTABLE_ACCOUNT = "barekati77"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def pinned(path, digest):
    result = bind(path)
    require(result["sha256"] == digest, "Archived hash differs: " + Path(path).name)
    return result


def task_fixture(task, model):
    spec = TASKS[task]
    folder = ROOT / "dist/kaggle_parallel_vision" / spec["old"]
    fixture_ref = pinned(folder / "fixture.json", spec["fixture_sha"])
    fixture = read(checked(fixture_ref))
    rows = fixture["rows"]
    require(fixture["model"] == model["model"] and len(rows) == spec["n"]
            and len({row["index"] for row in rows}) == spec["n"], "Archived stimulus or frozen vision differs")
    source = pinned(folder / "source.zip", spec["source_sha"])
    vendor = pinned(folder / "vendor.zip", VENDOR_SHA)
    return rows, fixture_ref, source, vendor


def split_sources(rows):
    """Balance by true image class for scheduling only, keeping all masks together."""
    assignments = {}
    for label in sorted({row["label"] for row in rows}):
        sources = sorted({row["source_id"] for row in rows if row["label"] == label})
        for i, source in enumerate(sources):
            require(source not in assignments, "A source occurs under different classes")
            assignments[source] = (i + label) % 3
    counts = Counter(row["source_id"] for row in rows)
    require(set(counts.values()) == {5}, "Expected all five masks for every source")
    return [[row for row in rows if assignments[row["source_id"]] == i] for i in range(3)]


def portable_input(work, fixture, model, pixel_reference, account, profile):
    manifest = checked(pixel_reference)
    rows = {row["index"]: row for row in read(manifest)["rows"]}
    folder = work / "private_inputs"
    folder.mkdir()
    payload = folder / "frozen_spatial_input.zip"
    with ZipFile(payload, "x", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        archive.write(checked(model["checkpoint"]), "best.net")
        archive.write(checked(model["metadata"]), "best.json")
        for row in fixture["rows"]:
            pixel = rows[row["index"]]
            path = (manifest.parent / pixel["path"]).resolve(strict=True)
            require(path.is_relative_to(manifest.parent.resolve()) and pixel["sha256"] == row["jpeg_sha256"],
                    "Portable JPEG identity differs")
            pinned(path, row["jpeg_sha256"])
            archive.write(path, f"images/{row['index']}.jpg")
    digest = bind(payload)["sha256"]
    plan = folder / "plan.json"
    dataset = f"{account}/conv3-spatial-input-{digest[:12]}"
    private.plan(plan, files=[payload], allowed_roots=[folder], account=account, profile=profile, dataset=dataset)
    fixture["portable_sha256"] = digest
    return dict(plan=bind(plan), ref=dataset, owner=account, version=1, sha256=digest)


def prepare_job(dist, work, run_id, task, shard, rows, model, source, vendor, worker_text, pixels):
    spec = TASKS[task]
    account, profile = spec["accounts"][shard]
    name = f"vision-g46-{task[0]}c-s{shard + 1}"
    slug = account + "/" + name + "-" + run_id.removeprefix(RUN_PREFIX)
    folder = dist / name
    folder.mkdir()
    fixture = dict(task=task, shard=shard + 1, model=model["model"], rows=rows)
    portable = None
    if account == PORTABLE_ACCOUNT:
        portable = portable_input(work, fixture, model, pixels, account, profile)
    fixture_digest = sha256(canonical(fixture)).hexdigest()
    local_fixture = save_new(folder / "fixture.json", fixture)
    inputs = ({portable["ref"].split("/")[1]: dict(owner=account, version=1)}
              if portable else {"eth-animal": DATA_PIN})
    runtime = dict(ref=slug, fixture_sha256=fixture_digest, source_sha256=source["sha256"],
                   vendor_sha256=vendor["sha256"])
    encoded = [base64.b64encode(blob).decode() for blob in (
        zlib.compress(canonical(fixture), level=9), checked(source).read_bytes(), checked(vendor).read_bytes())]
    code = worker_text + (
        "\n\nif __name__ == '__main__':\n"
        "    import base64, zlib\n"
        f"    fixture = json.loads(zlib.decompress(base64.b64decode({encoded[0]!r}, validate=True)))\n"
        f"    execute(fixture, {runtime!r}, base64.b64decode({encoded[1]!r}, validate=True),\n"
        f"            base64.b64decode({encoded[2]!r}, validate=True), Path('/kaggle/working/{OUTPUT_DIR}'))\n")
    compile(code, name, "exec")
    notebook = save_new(folder / "extract.ipynb", dict(cells=[
        dict(cell_type="markdown", id="scope", metadata={}, source=f"# Frozen Conv3 {task}, shard {shard + 1}"),
        dict(cell_type="code", id="extract", metadata={}, execution_count=None, outputs=[], source=code)],
        metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")),
        nbformat=4, nbformat_minor=5))
    metadata = dict(id=slug, title=slug.split("/")[1], code_file="extract.ipynb", language="python",
                    kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False,
                    enable_internet=False, machine_shape="NvidiaTeslaT4", docker_image=DOCKER,
                    docker_image_pinning_type="original", competition_sources=[],
                    dataset_sources=[f"{pin['owner']}/{key}" for key, pin in inputs.items()],
                    kernel_sources=[] if portable else [spec["weights"]])
    save_new(folder / "kernel-metadata.json", metadata)
    job = dict(job=name, account=account, profile=profile, tasks=[task], profiles=["gray_background"],
               directory=str(folder.resolve()), kernel_slug=slug, stage="research_goal46_conv3_spatial",
               family="Frozen Conv3 two spatial scales", run_id=run_id, round_id=run_id, operation="extract",
               expected_input_versions=inputs, expected_version_number=1,
               expected_checkpoint_sha256={task: model["model"]["checkpoint_sha256"]},
               notebook_sha256=notebook["sha256"], gpu_required=True, requested_machine_shape="NvidiaTeslaT4",
               registered_fixture=local_fixture, fixture_sha256=fixture_digest, portable_input=portable,
               source_sha256=source["sha256"], vendor_sha256=vendor["sha256"], images=len(rows),
               snn_training=False, human_data_uploaded=False)
    actual, _, fingerprint = api.prepare_job(job)
    require(actual == metadata and Path(notebook["path"]).stat().st_size < 950_000,
            "Notebook metadata or size is incompatible with the verified launcher")
    job["planned_source_fingerprint"] = fingerprint
    save_new(folder / "job-spec.json", job)
    return job


def build(run_id, registration_path):
    require(re.fullmatch(RUN_PREFIX + r"\d{8}t\d{6}z", run_id) is not None, "Expected a fresh timestamped run ID")
    work, dist = (root / "kaggle_parallel_vision" / run_id for root in (WORK, ROOT / "dist"))
    require(not work.exists() and not dist.exists(), "Prior bundle exists, preserve it")
    registration = bind(registration_path)
    plan = read(checked(registration))
    require(plan["schema"] == "goal46_early_spatial_registration_v1" and plan["run_id"] == run_id,
            "Use the locked experiment registration")
    worker_path = checked(plan["sources"]["worker"])
    worker_text = worker_path.read_text(encoding="utf-8")
    models = read(checked(plan["vision_identity"]))["models"]
    pixels = read(checked(plan["original_JPEGs"]))["tasks"]
    predicted_bytes = sum(row["n"] for row in TASKS.values()) * 5 * 400 * 25
    require(disk_usage(WORK).free > predicted_bytes + 256 * 2**20, "Insufficient storage to preserve this wave")
    work.mkdir()
    dist.mkdir(parents=True)
    jobs, task_proofs = [], {}
    for task in TASKS:
        rows, old, source, vendor = task_fixture(task, models[task])
        task_proofs[task] = dict(original_fixture=old, archived_source=source, vendor=vendor)
        for i, shard in enumerate(split_sources(rows)):
            jobs.append(prepare_job(dist, work, run_id, task, i, shard, models[task], source, vendor,
                                    worker_text, pixels[task]["pixels"]))
    manifest = save_new(dist / "jobs_manifest.json", dict(schema="parallel_vision_jobs_v1", run_id=run_id,
        round_id=run_id, stage="research_goal46_conv3_spatial", jobs=jobs, registration=registration,
        raw_human_upload=False))
    deployment = save_new(work / "deployment.json", dict(schema="parallel_vision_deployment_v1",
        run_id=run_id, jobs_manifest=manifest["path"], jobs={job["job"]: dict(
            job=job["job"], ref=job["kernel_slug"], account=job["account"], profile=job["profile"],
            status="PREPARED_NOT_SUBMITTED") for job in jobs}, updated_at=api.now()))
    mirror = HISTORY / "dist/kaggle_parallel_vision" / run_id / "jobs_manifest.json"
    mirror.parent.mkdir(parents=True)
    with mirror.open("xb") as stream:
        stream.write(checked(manifest).read_bytes())
    require(bind(mirror)["sha256"] == manifest["sha256"], "Portal manifest copy differs")
    return save_new(work / "cold_preflight.json", dict(schema="goal46_spatial_preflight_v1", status="prepared",
        registration=registration, jobs=manifest, deployment_initial=deployment, portal=bind(mirror),
        source=bind(__file__), tasks=task_proofs, notebook_count=len(jobs), images=sum(j["images"] for j in jobs),
        forecast_raw_fine_bytes=predicted_bytes, raw_human_upload=False, executed=False, recorded_at=api.now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--registration", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.run_id, args.registration))

