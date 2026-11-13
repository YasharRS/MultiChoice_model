"""Prepare the exact private Goal 47 extraction notebooks from pinned archives."""
from argparse import ArgumentParser
import ast
import base64
from collections import Counter
from hashlib import sha256
import re
from pathlib import Path
from shutil import disk_usage
import zlib
from zipfile import ZipFile

from tools import build_goal46_conv3_spatial as spatial
from tools import kaggle_parallel_vision as api
from tools.compare_goal38_sensory_reporting import save_new
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


ROOT, WORK = spatial.ROOT, spatial.WORK
PREFIX = "goal47-regional-s1-"
STAGE = "research_goal47_regional_s1_extraction"
SUPPORT_PREFIX = "goal47-local-support-s1-"
SUPPORT_STAGE = "research_goal47_local_support_s1_extraction"
SUPPORT_SOURCE = ROOT / "vision/local_contrast_support.py"
OUTPUT = spatial.OUTPUT_DIR  # Reuse the exact-version Goal 46 artifact verifier.
PANEL = WORK / "pooled_human_fit_20261113_v47/panel_01.json"
BASE = WORK / "pooled_human_fit_20261113_v46/spatial_registration_01.json"
BASE_SHA = "20ac9a5e24ead2e6e2e29691f188775462f6b91dac524b5552dd239f078db86e"
ENCODER_SHA = "1121616680a4d38642e9e4decd29488cb8b4c2536d49f9162b06972e4be09d73"
PANEL_SHA = "a6828243207d3991c420175e964047a3f38eda06ebd35ba660cca280debb254a"
FEATURE_FIELDS = ("index", "relative_path", "jpeg_sha256", "expected_conv3")
HELPERS = {"check", "digest", "canonical", "save", "unpack", "array_identity", "asset_loader"}


def notebook_sources(base, goal, support=None):
    shared = checked(base["sources"]["worker"])
    encoder = checked(goal["evidence"]["regional_encoder"])
    require(bind(encoder)["sha256"] == ENCODER_SHA, "Regional encoder source changed")
    extension = Path(__file__).with_name("goal47_regional_s1_worker.py")
    source = shared.read_text(encoding="utf-8")
    definitions = ast.parse(source).body
    common = [ast.get_source_segment(source, node) for node in definitions
              if isinstance(node, (ast.Import, ast.ImportFrom))
              or isinstance(node, ast.FunctionDef) and node.name in HELPERS]
    require(len([node for node in definitions if isinstance(node, ast.FunctionDef) and node.name in HELPERS])
            == len(HELPERS), "Pinned notebook helper is missing")
    sources = dict(shared=bind(shared), encoder=bind(encoder), extension=bind(extension))
    implementation = [*common, encoder.read_text(encoding="utf-8"), extension.read_text(encoding="utf-8")]
    if support:
        require(bind(SUPPORT_SOURCE) == support["encoder"], "Registered local support encoder differs")
        implementation.append(SUPPORT_SOURCE.read_text(encoding="utf-8"))
        sources["support_encoder"] = support["encoder"]
    return "\n\n".join(implementation), sources


def shards(task, plan, rows, fold, *, include_confirmation=True):
    count = 30 * int(task[0])
    screen, confirm = (set(plan[name + "_indices"]) for name in ("screen", "confirm"))
    require(len(screen) == len(confirm) == count and not screen & confirm, "Panel source partitions differ")
    by_index = {row["index"]: row for row in rows}
    require((screen | confirm) <= by_index.keys(), "Panel row is outside the pinned original fixture")
    parts = [[], []]
    phases = [("screen", screen)]
    if include_confirmation:
        phases.append(("confirm", confirm))
    for name, ids in phases:
        sources = set(plan[name + "_sources"])
        selected = [by_index[i] for i in sorted(ids)]
        require({row["source_id"] for row in selected} == sources <= set(fold["train_ids"])
                and not sources & set(fold["validation_ids"]), "Panel source is outside original TRAIN")
        require(set(Counter(row["source_id"] for row in selected).values()) == {5},
                "Every selected source must retain all five versions")
        for label in range(int(task[0])):
            group = [row for row in selected if row["label"] == label]
            keys = sorted({row["source_id"] for row in group})
            require(len(keys) == 6 and len(group) == 30, "Unbalanced screen or confirmation panel")
            for j in range(2):
                keep = set(keys[j::2])
                parts[j].extend({field: row[field] for field in FEATURE_FIELDS}
                                for row in group if row["source_id"] in keep)
    return [sorted(part, key=lambda row: row["index"]) for part in parts]


def prepare_job(dist, run_id, task, shard, rows, model, source, vendor, worker, support=None):
    account, profile = spatial.TASKS[task]["accounts"][shard]
    kind = "support" if support else ""
    prefix = SUPPORT_PREFIX if support else PREFIX
    name = f"vision-g47{kind}-{task[0]}c-s{shard + 1}"
    slug = f"{account}/{name}-{run_id.removeprefix(prefix)}"
    folder = dist / name
    folder.mkdir()
    fixture = dict(task=task, shard=shard + 1, model=model, rows=rows)
    local_fixture = save_new(folder / "fixture.json", fixture)
    raw_fixture = spatial.canonical(fixture)
    fixture_sha = sha256(raw_fixture).hexdigest()
    encoder = support["encoder"]["sha256"] if support else ENCODER_SHA
    runtime = dict(ref=slug, fixture_sha256=fixture_sha, source_sha256=source["sha256"],
                   vendor_sha256=vendor["sha256"], encoder_sha256=encoder)
    bundle = checked(source)
    with ZipFile(bundle) as archive:
        require("vision/regional_latency.py" not in archive.namelist(), "Pinned bundle already contains a timing encoder")
    encoded = [base64.b64encode(blob).decode() for blob in (
        zlib.compress(raw_fixture, level=9), bundle.read_bytes(), checked(vendor).read_bytes())]
    scope = ", SupportFilteredS1" if support else ""
    family = "Fixed local contrast support" if support else "Paired reference and regional S1 timing"
    code = worker + (
        "\n\nif __name__ == '__main__':\n"
        "    import base64, zlib\n"
        f"    fixture = json.loads(zlib.decompress(base64.b64decode({encoded[0]!r}, validate=True)))\n"
        f"    execute_regional(fixture, {runtime!r}, base64.b64decode({encoded[1]!r}, validate=True),\n"
        f"                     base64.b64decode({encoded[2]!r}, validate=True), Path('/kaggle/working/{OUTPUT}'){scope})\n")
    compile(code, name, "exec")
    notebook = save_new(folder / "extract.ipynb", dict(cells=[
        dict(cell_type="markdown", id="scope", metadata={},
             source=f"# {family} · {task} · shard {shard + 1}"),
        dict(cell_type="code", id="extract", metadata={}, execution_count=None, outputs=[], source=code)],
        metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")),
        nbformat=4, nbformat_minor=5))
    inputs = {"eth-animal": spatial.DATA_PIN}
    metadata = dict(id=slug, title=slug.split("/")[1], code_file="extract.ipynb", language="python",
                    kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False,
                    enable_internet=False, machine_shape="NvidiaTeslaT4", docker_image=spatial.DOCKER,
                    docker_image_pinning_type="original", competition_sources=[], dataset_sources=[spatial.DATASET],
                    kernel_sources=[spatial.TASKS[task]["weights"]])
    save_new(folder / "kernel-metadata.json", metadata)
    job = dict(job=name, account=account, profile=profile, tasks=[task], profiles=["gray_background"],
               directory=str(folder), kernel_slug=slug, stage=SUPPORT_STAGE if support else STAGE,
               family=family, run_id=run_id, round_id=run_id, operation="extract",
               expected_input_versions=inputs, expected_version_number=1,
               expected_checkpoint_sha256={task: model["checkpoint_sha256"]},
               notebook_sha256=notebook["sha256"], gpu_required=True, requested_machine_shape="NvidiaTeslaT4",
               registered_fixture=local_fixture, fixture_sha256=fixture_sha, portable_input=None,
               source_sha256=source["sha256"], vendor_sha256=vendor["sha256"], encoder_sha256=encoder,
               images=len(rows), snn_training=False, human_data_uploaded=False)
    actual, _, fingerprint = api.prepare_job(job)
    require(actual == metadata and Path(notebook["path"]).stat().st_size < 950_000,
            "Notebook metadata or source size is incompatible with the existing launcher")
    job["planned_source_fingerprint"] = fingerprint
    save_new(folder / "job-spec.json", job)
    return job


def build(run_id, recovery=None, followup=None):
    prefix = SUPPORT_PREFIX if followup else PREFIX
    require(re.fullmatch(prefix + r"\d{8}t\d{6}z", run_id) is not None, "Use a fresh timestamped run ID")
    work, dist = (root / "kaggle_parallel_vision" / run_id for root in (WORK, ROOT / "dist"))
    require(not work.exists() and not dist.exists(), "Preserve the previous preparation")
    panel_ref = spatial.pinned(PANEL, PANEL_SHA)
    panel = read(checked(panel_ref))
    followup_ref = bind(followup) if followup is not None else None
    support = read(checked(followup_ref)) if followup_ref else None
    if support:
        require(recovery is None and support["schema"] == "goal47_local_contrast_support_registration_v1"
                and support["panel"] == panel_ref and support["goal"] == panel["goal"]
                and support["status"] == "locked_before_candidate_features", "Exact failure-directed registration required")
        for reference in (support["execution_snapshot"], support["probe"], support["encoder"],
                          *support["failed_screen_scores"].values()):
            checked(reference)
    recovery_ref = None
    if recovery is not None:
        require(support is None, "A new visual mechanism is a separate registered study")
        recovery_ref = bind(recovery)
        diagnosis = read(checked(recovery_ref))
        require(diagnosis["status"] == "failed_guard_outside_registered_invariants"
                and diagnosis["panel"] == panel_ref and len(diagnosis["attempts"]) == 4
                and not diagnosis["human_outcomes_read"],
                "Repair requires the exact diagnosed failed run and unchanged original TRAIN panel")
        checked(diagnosis["failed_worker"])
        checked(diagnosis["failed_builder"])
    goal = read(checked(panel["goal"]))
    require(panel["schema"] == "goal47_regional_timing_train_panel_v1"
            and panel["status"] == "locked_before_candidate_features" and panel["context"] == "source_0"
            and goal["revision"] == 47 and panel["protocol"] == goal["original_protocol"],
            "Expected the frozen Goal 47 original TRAIN panel")
    protocol = read(checked(panel["protocol"]))
    base = read(checked(spatial.pinned(BASE, BASE_SHA)))
    model_plan = read(checked(base["vision_identity"]))
    require(model_plan["encoder"] == goal["evidence"]["regional_encoder"], "Goal and preflight encoder differ")
    models = model_plan["models"]
    worker, sources = notebook_sources(base, goal, support)
    scopes = {}
    for task in spatial.TASKS:
        rows, fixture, source, vendor = spatial.task_fixture(task, models[task])
        task_panel = panel["tasks"][task]
        fold = protocol["tasks"][task]["folds"]["source"][0]
        require(task_panel["fixture"] == fixture, "Source fixture changed after the panel was locked")
        scopes[task] = (shards(task, task_panel, rows, fold, include_confirmation=not support), fixture, source, vendor)
    pixels = sum(len(rows) for scope in scopes.values() for rows in scope[0])
    forecast = pixels * 30 * 400 * 9 * (2 + 4)  # Remote uint8 pair and merged uint16 pair.
    require(disk_usage(WORK).free > forecast + 512 * 2**20, "Insufficient space to preserve all published outputs")
    work.mkdir()
    dist.mkdir(parents=True)
    jobs, proofs = [], {}
    for task, (parts, fixture, source, vendor) in scopes.items():
        proofs[task] = dict(fixture=fixture, archived_source=source, vendor=vendor)
        for i, rows in enumerate(parts):
            jobs.append(prepare_job(dist, run_id, task, i, rows, models[task]["model"], source, vendor, worker, support))
    manifest = save_new(dist / "jobs_manifest.json", dict(schema="parallel_vision_jobs_v1", run_id=run_id,
        round_id=run_id, stage=SUPPORT_STAGE if support else STAGE, jobs=jobs, registration=panel_ref, raw_human_upload=False))
    deployment = save_new(work / "deployment.json", dict(schema="parallel_vision_deployment_v1",
        run_id=run_id, jobs_manifest=manifest["path"], jobs={job["job"]: dict(
            job=job["job"], ref=job["kernel_slug"], account=job["account"], profile=job["profile"],
            status="PREPARED_NOT_SUBMITTED") for job in jobs}, updated_at=api.now()))
    mirror = spatial.HISTORY / "dist/kaggle_parallel_vision" / run_id / "jobs_manifest.json"
    mirror.parent.mkdir(parents=True)
    with mirror.open("xb") as stream:
        stream.write(checked(manifest).read_bytes())
    require(bind(mirror)["sha256"] == manifest["sha256"], "Portal manifest copy differs")
    schema = "goal47_local_support_s1_preflight_v1" if support else "goal47_regional_s1_preflight_v1"
    return save_new(work / "cold_preflight.json", dict(schema=schema, status="prepared",
        registration=panel_ref, jobs=manifest, deployment_initial=deployment, portal=bind(mirror),
        source=bind(__file__), sources=sources, tasks=proofs, notebook_count=len(jobs), images=pixels,
        recovered_from=recovery_ref, failure_directed_registration=followup_ref,
        forecast_raw_bytes=forecast, raw_human_upload=False, executed=False, recorded_at=api.now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--recovery", type=Path)
    parser.add_argument("--followup", type=Path)
    args = parser.parse_args()
    print(build(args.run_id, args.recovery, args.followup))
