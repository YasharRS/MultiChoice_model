"""Prepare a tiny, private K3 Conv3 prethreshold feasibility probe."""

from argparse import ArgumentParser
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from shutil import disk_usage
import zlib

from tools import build_goal42_k3_lower_layer_extraction as prior
from tools import build_goal43_k4_potential_feasibility as cues
from tools.kaggle_parallel_vision import prepare_job
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


PREFIX = "goal43-k3-potential-canary-"
NAME = "vision-g43-k3-pot-canary"
STAGE = "research_goal43_k3_potential_canary"
SCHEMA = "goal43_K3_t11_CUDA_early_potential_feasibility_v1"
REPORT_ROOT = "goal43_k3_potential_feasibility/"
ACCOUNT = "aahm18766"
ANCHORS, FOCAL = 5, 2
N = ANCHORS + FOCAL
SPREAD_FLOOR = 1e-6
PREVIOUS = prior.WORK / "kaggle_parallel_vision/goal42-k3-lower-layer-extract-20261112t061524z/independent_terminal_review_01.json"
PREVIOUS_SHA = "5cf48fe6ea6ae30e5aa4226de9bc0a3184c88a5cdd05043d333af9aaf5476a98"
SAVE_RESERVE = 512 * 2**20
PACKAGE_FORECAST = 4 * 2**20
PUBLISHED_FORECAST = 8 * 2**20
DESIGN = dict(
    scope="Exact frozen t11 SNN, five prior source_0 ownTRAIN CUDA anchors and two separately marked Cow92 source_0 JPEGs.",
    clock=cues.DESIGN["clock"],
    subthreshold=cues.DESIGN["subthreshold"],
    matched_event=cues.DESIGN["first_event"],
    focal_selection="Select the two smallest lexicographic JPEG SHA256 digests among the original 28 Cow92 ownTRAIN images, "
                    "with canonical index as tie break and no outcomes. They run after five-anchor exact parity.",
    spread="All voltage values finite in [0,1]. Focal feasibility requires at least one of the 400 channel summaries "
           "to differ by more than 1e-6 between the two preselected Cow92 inputs; report channel counts and maxima.",
    gate="Exact archived global/regional first-event hashes for all seven images, exact protected checkpoint and activation, "
         "matching measured software stack and T4 capability. No full extraction, behavior scoring, neural simulation or fitting.",
    inference="A positive spread only shows technical and target-free variation feasibility for this tiny sample. "
              "No estimate of behavioral utility or authorization to promote/expand automatically.",
)


def feature_spread(values, floor, np):
    if (values.shape != (7, 2, 400) or values.dtype != np.float64 or not np.isfinite(values).all()
            or not ((0. <= values) & (values <= 1.)).all()):
        raise ValueError("Invalid seven-row paired summary")
    spans = (np.ptp(values[:5, 0, :], axis=0), np.ptp(values[5:, 0, :], axis=0))
    return dict(anchor_channels_above_floor=int(np.sum(spans[0] > floor)),
                focal_channels_above_floor=int(np.sum(spans[1] > floor)),
                anchor_max_range=float(spans[0].max()), focal_max_range=float(spans[1].max()),
                focal_nonflat=bool(np.any(spans[1] > floor)), range_floor=floor)


def fixture_from_archive():
    parent_job, vendor, raw, vendor_bytes, source = prior.original_source()
    full, references, archive_chunks = prior.make_fixture(parent_job, vendor)
    review = prior.archived.sealed(PREVIOUS, PREVIOUS_SHA)
    previous = read(checked(review))
    cold_ref = previous["provenance"]["cold_build"]
    cold = read(checked(cold_ref))
    old = read(checked(cold["fixture"]))
    parity = read(checked(previous["provenance"]["parity_gate"]))
    anchor_rows = full["rows"][:ANCHORS]
    require(previous["status"] == "verified_exact_cuda_conv2_bank" and previous["version"] == 1
            and previous["exact_conv3_rows"] == prior.IMAGES and previous["canary_rows"] == ANCHORS
            and previous["checkpoint_sha256"] == prior.CHECKPOINT_SHA and not previous["held_outcomes_opened"]
            and cold["fixture_rows"] == prior.IMAGES and full == old
            and parity["status"] == "verified_exact_cuda_canary"
            and parity["indices"] == full["gate_indices"] == [r["index"] for r in anchor_rows]
            and parity["runtime"] == previous["runtime"]
            and all(observed["observed_conv3"] == observed["archived_conv3"] == expected["expected_conv3"]
                    and observed["exact_conv3"] is True
                    for observed, expected in zip(parity["rows"], anchor_rows, strict=True)),
            "The original five verified CUDA anchors must be reproduced exactly")
    eligible = [row for row in full["rows"] if row["label"] == 0 and row["noise_level"] == .92]
    require(len(eligible) == 28 and len({r["source_id"] for r in eligible}) == 28,
            "Require original Cow92 source_0 eligibility")
    focal = sorted(eligible, key=lambda row: (row["jpeg_sha256"], row["index"]))[:FOCAL]
    rows = anchor_rows + focal
    require(len({r["index"] for r in rows}) == N, "Focal check cannot replace an original anchor")
    row_ids = {r["index"] for r in rows}
    bound_chunks = [dict(chunk, selected_indices=sorted(row_ids & set(chunk["selected_indices"])))
                    for chunk in archive_chunks if row_ids & set(chunk["selected_indices"])]
    require({i for chunk in bound_chunks for i in chunk["selected_indices"]} == row_ids,
            "Require exact archived first-event digests for all portable rows")
    runtime = {name: previous["runtime"][name] for name in prior.shared.RUNTIME_FIELDS}
    fixture = dict(full, schema=SCHEMA, rows=rows, runtime_gate=runtime,
                   focal_indices=[r["index"] for r in focal], overlap_ticks=cues.early_overlap().tolist(),
                   feature_axis=["subthreshold_voltage_fraction", "first_event_fraction"],
                   variation_floor=SPREAD_FLOOR)
    return fixture, raw, vendor_bytes, dict(original_source=source, references=references,
                                             archive_chunks=bound_chunks, prior_review=review,
                                             prior_cold=cold_ref, prior_parity=previous["provenance"]["parity_gate"])


def worker_source():
    source = prior.worker_source()
    start = source.index('            cumulative = np.cumsum(pooled2["regional_sum"]')
    end = source.index("            batch_indices.append(index)", start)
    source = source[:start] + "            batch_arrays.append(early_pair)\n" + source[end:]
    changes = (
        ("import zipfile\nimport zlib", "import zipfile\nimport zlib\n\n"+getsource(cues.early_potential_summary)
         +"\n\n"+getsource(feature_spread)),
        (prior.REPORT_ROOT.rstrip("/"), REPORT_ROOT.rstrip("/")),
        ("goal42_k3_source0_frozen_case_source", "goal43_k3_exact_t11_canary_source"),
        ("images_planned=420", "images_planned=7"),
        ("    from vision.layer_audit import summarize_wave\n", ""),
        ("    data, _ = resolve_roots()", '    require(all(runtime[key] == value for key, value in FIXTURE["runtime_gate"].items()),\n'
         '            "Measured CUDA stack differs from exact Goal42 K3 proof")\n'
         '    require(len(FIXTURE["rows"]) == 7 and [x["index"] for x in FIXTURE["rows"][:5]] == FIXTURE["gate_indices"]\n'
         '            and [x["index"] for x in FIXTURE["rows"][5:]] == FIXTURE["focal_indices"], "Unexpected canary scope")\n'
         "    data, _ = resolve_roots()"),
        ("    widths = np.diff(np.rint(np.linspace(50., 1050., 31) / .1))",
         "    ticks = np.rint(np.linspace(500, 10500, 31)).astype(np.int64)\n"
         "    overlap = np.clip(3000 - ticks[:-1], 0, np.diff(ticks))\n"
         '    require(overlap[:8].tolist() == FIXTURE["overlap_ticks"] and not overlap[8:].any(), "Early window changed")\n'
         '    report["window_overlap_ticks"] = overlap[:8].tolist()\n'
         '    report["feature_axis"] = FIXTURE["feature_axis"]'),
        ('            pooled2, stats = summarize_wave(layers[2][1])',
         "            early_pair = early_potential_summary(raw, latch, first, model.conv3_channel_thresholds,\n"
         "                                                 overlap[:8], torch, np)"),
        ("                   conv2_first_crossings=stats, seconds=time.monotonic()-before)",
         "                   seconds=time.monotonic()-before)"),
        ('            row["conv2_epoch_regional"] = array_identity(epochs)',
         '            row["early_cues"] = array_identity(early_pair)\n'
         '            row["nonzero_channels"] = np.count_nonzero(early_pair, axis=1).tolist()\n'
         '            row["max_cues"] = early_pair.max(axis=1).tolist()'),
        ('f"conv2_chunk_{len(report[\'chunks\']):03d}.npz"', '"early_cues.npz"'),
        ("conv2_epoch_regional=np.stack(batch_arrays)", "early_cues=np.stack(batch_arrays)"),
        ('print("VISION_K3_CONV2 gate=5/5 exact", flush=True)', 'print("VISION_K3_POTENTIAL gate=5/5 exact", flush=True)'),
        ('            print(f"VISION_K3_CONV2 done={report[\'forwards_completed\']} total=420", flush=True)',
         '            print("VISION_K3_POTENTIAL finished 7/7 forwards", flush=True)'),
        ('report["forwards_completed"] == 420', 'report["forwards_completed"] == 7'),
        ('"verified_exact_cuda_source0_extraction" if report["all_rows_bit_exact"]',
         '"verified_exact_cuda_early_cue_feasibility" if report["all_rows_bit_exact"]'),
        ('    require(state_sha256(model) == identity["parameter_sha256"]',
         '    with np.load(root / "early_cues.npz", allow_pickle=False) as output:\n'
         '        report["variation"] = feature_spread(output["early_cues"], FIXTURE["variation_floor"], np)\n'
         '    report["focal_indices"] = FIXTURE["focal_indices"]\n'
         '    report["automatic_full_extraction"] = False\n'
         '    require(state_sha256(model) == identity["parameter_sha256"]'),
        ("CUDA Conv3 hashes did not reproduce the complete K3 extraction",
         "CUDA Conv3 hashes did not reproduce the complete K3 feasibility set"),
    )
    for before, after in changes:
        source = cues.exact_replace(source, before, after)
    require(source.count("model.intermediate(spikes)") == 1 and "pooled2" not in source
            and "summarize_wave" not in source and "conv2_epoch_regional" not in source,
            "Expected single frozen forward per image and paired summaries only")
    return source


def build(run_id):
    require(re.fullmatch(PREFIX+r"\d{8}t\d{6}z", run_id), "Use a fresh exact K3 potential feasibility run ID")
    dist = prior.ROOT / "dist/kaggle_parallel_vision" / run_id
    work = prior.WORK / "kaggle_parallel_vision" / run_id
    free = disk_usage(prior.WORK).free
    require(not dist.exists() and not work.exists() and free >= SAVE_RESERVE+PACKAGE_FORECAST+PUBLISHED_FORECAST,
            "Expected fresh paths and room to preserve complete artifacts")
    fixture, raw, vendor, proof = fixture_from_archive()
    fixture_bytes = prior.canonical(fixture)
    digest = sha256(fixture_bytes).hexdigest()
    packed = base64.b64encode(zlib.compress(fixture_bytes, level=9)).decode()
    require(zlib.decompress(base64.b64decode(packed, validate=True)) == fixture_bytes, "Portable fixture changed")
    source = worker_source()
    work.mkdir(parents=True)
    cold = prior.archived.check_source(raw, vendor, work)
    dist.mkdir(parents=True)
    (dist/"source.zip").write_bytes(raw)
    (dist/"vendor.zip").write_bytes(vendor)
    fixture_ref = prior.archived.json_write(dist/"fixture.json", fixture)
    directory = dist/NAME
    directory.mkdir()
    ref = f"{ACCOUNT}/{NAME}-{run_id.removeprefix(PREFIX)}"
    job = dict(job=NAME, account=ACCOUNT, profile=ACCOUNT, tasks=[prior.TASK], profiles=["gray_background"],
               run_id=run_id, round_id=run_id, stage=STAGE, operation="extract", directory=str(directory),
               family="Exact frozen K3 early Conv3 voltage feasibility", kernel_slug=ref, expected_version_number=1,
               expected_input_versions=prior.DATA_PINS, expected_checkpoint_sha256={prior.TASK:prior.CHECKPOINT_SHA},
               exact_trained_kernel_input=prior.TRAINED_KERNEL, fixture_sha256=digest, bundle_sha256=prior.SOURCE_SHA,
               bundle_path=str(dist/"source.zip"), vendor_sha256=prior.VENDOR_SHA, chunk_size=N,
               requested_machine_shape="NvidiaTeslaT4", gpu_required=True, wall_seconds=600, save_reserve_seconds=60,
               snn_training=False, human_data_uploaded=False, human_fit_accepted=False)
    code = ("JOB="+repr(job)+"\nFIXTURE_ZLIB="+repr(packed)+"\nSOURCE="+repr(base64.b64encode(raw).decode())
            +"\nVENDOR="+repr(base64.b64encode(vendor).decode())+"\n"+source)
    compile(code, "<exact-K3-prethreshold-canary>", "exec")
    notebook = directory/"extract.ipynb"
    note = prior.archived.json_write(notebook, dict(cells=[
        dict(cell_type="markdown", id="k3-potential-scope", metadata={}, source=DESIGN["scope"]),
        dict(cell_type="code", id="k3-potential-run", execution_count=None, metadata={}, outputs=[], source=code)],
        metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")),
        nbformat=4, nbformat_minor=5))
    require(notebook.stat().st_size < 950000, "Notebook exceeds previously verified upload bound")
    job["notebook_sha256"] = note["sha256"]
    metadata = dict(id=ref, title=ref.split("/")[1], code_file=notebook.name, language="python", kernel_type="notebook",
                    is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False, machine_shape="NvidiaTeslaT4",
                    docker_image=prior.DOCKER, docker_image_pinning_type="original",
                    dataset_sources=[f"{pin['owner']}/{name}" for name,pin in prior.DATA_PINS.items()],
                    kernel_sources=[prior.TRAINED_KERNEL], competition_sources=[])
    meta = prior.archived.json_write(directory/"kernel-metadata.json", metadata)
    prior.archived.json_write(directory/"job-spec.json", job)
    prepared, _, fingerprint = prepare_job(job)
    require(prepared == metadata, "Offline Kaggle request metadata differs")
    jobs = prior.archived.json_write(dist/"jobs_manifest.json", dict(schema="parallel_vision_jobs_v1", stage=STAGE,
                    run_id=run_id, round_id=run_id, jobs=[job], raw_human_upload=False))
    state = prior.archived.json_write(work/"deployment.json", dict(schema="parallel_vision_deployment_v1", run_id=run_id,
                    jobs_manifest=jobs["path"], jobs={NAME:dict(job=NAME, ref=ref, account=ACCOUNT, profile=ACCOUNT,
                                                               status="PREPARED_NOT_SUBMITTED")}))
    return prior.archived.json_write(work/"cold_source_preflight.json", dict(schema=SCHEMA,
        status="offline_prepared_not_submitted", run_id=run_id, design=DESIGN, builder=bind(__file__), jobs=jobs,
        deployment=state, notebook=note, metadata=meta, source_fingerprint=fingerprint, fixture=fixture_ref,
        canonical_fixture_sha256=digest, original=proof, fixture_rows=N, gate_rows=ANCHORS,
        focal_rows=FOCAL, expected_output_chunks=1, notebook_bytes=notebook.stat().st_size, local_free_bytes=free,
        save_reserve_bytes=SAVE_RESERVE, package_forecast_bytes=PACKAGE_FORECAST,
        published_output_forecast_bytes=PUBLISHED_FORECAST, isolated_imports=cold, code_compiles=True,
        human_outcomes_opened=False, held_outcomes_opened=False, human_data_uploaded=False, full_extraction=False,
        local_forwards=0, neural_decision_runs=0, dataset_or_notebook_uploads=0, gpu_submitted=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    print(json.dumps(build(parser.parse_args().run_id), indent=2))
