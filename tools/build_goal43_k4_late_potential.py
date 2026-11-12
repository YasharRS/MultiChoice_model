"""Prepare one exact W0 two-bin Conv3 voltage extraction, with no network operations."""

import argparse
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from shutil import disk_usage
import zlib

from tools import build_goal43_k4_potential_feasibility as early
from tools.kaggle_parallel_vision import prepare_job
from tools.protected_kinetic_api import bind, read
from tools.review_goal40_k4_lower_layer_cuda_canary import array_identity
from tools.validate_goal38_reporting_folds import checked, require

import numpy as np


BASE, PREVIOUS = early.base, early.previous
EARLY_RUN = "goal43-k4-potential-source0-20261112t072308z"
EARLY_REVIEW = BASE.WORK / "kaggle_parallel_vision" / EARLY_RUN / "independent_terminal_review_01.json"
EARLY_REVIEW_SHA = "4ec7d34c18162b15974d34b4e5b5e5c42cad9fd0ace9bdf20e872dec80caa18b"
EARLY_BANK_SHA = "965889826ed0aac41b7d3b2434481c627bcb0893a8f05a021a80c7ff7b7069f8"
PREFIX = "goal43-k4-late-cue-"
JOB = "vision-g43-k4-late-cue"
STAGE = "research_goal43_k4_late_cue_source0"
SCHEMA = "goal43_K4_W0_CUDA_late_potential_v1"
REMOTE_FOLDER = "goal43_k4_late_potential_source0"
EDGE_TICKS = [3167, 3500, 3833]
RAW_CUE_BYTES = 560 * 2 * 400 * 8
FEATURE_AXIS = ["subthreshold_voltage_fraction", "first_event_fraction"]
DESIGN = {
    "scope": "Exact W0, 560 verified v32 JPEGs from original source_0 ownTRAIN only. Five original exact CUDA "
             "canaries first. The checkpoint, activation, encoder, vendor, actual runtime and image order are pinned.",
    "clock": "The only new features come from one-based ordered bins 9 and 10, modeled [316.7,350.0) ms "
             "and [350.0,383.3) ms. Both have 333 ticks at 0.1 ms. Neither shares the first eight bins. "
             "Use each feature only from its own left edge or a combined summary from 383.3 ms onward.",
    "voltage": "For each registered bin/channel, average positive raw potential divided by the saved physical "
               "channel threshold across all 225 positions. Zero positions already latched, including this bin, "
               "and positions above threshold. Keep the same formula and float64 reduction as the exact early run.",
    "spikes": "The worker hashes matching global first-event counts for the two exact bins. An independent local "
              "collector checks these hashes against the protected archive and divides the counts by 225; "
              "no repeat counts are invented or published by the worker.",
    "stop": "The five and all subsequent rows must replay both global/regional first-spike hashes and the previous "
            "float64 (2,400) early cue byte-for-byte. A failed parity row stops extraction before that row publishes. "
            "Require target-free variation for both late voltage and spike summaries in both .92 focal groups.",
    "limits": "No other new bins, selection, fitting, whole maps, held behavior or raw human data. "
              "The diagnostic output is not a Poisson sensory schedule or a native result.",
}


def late_voltage(raw, latch, thresholds, torch, np):
    """Exact early formula applied only to two disjoint late bins."""
    if raw.shape != (30, 400, 15, 15) or latch.shape != raw.shape or thresholds.shape != (400,):
        raise ValueError("Unexpected protected Conv3 geometry")
    tau = thresholds[None, :, None, None]
    voltage = raw[8:10]
    if not bool(torch.isfinite(voltage).all() and torch.isfinite(tau).all() and (tau > 0.).all()):
        raise ValueError("Invalid late voltage or saved thresholds")
    relative = torch.where((voltage > 0.) & (voltage <= tau) & (latch[8:10] == 0), voltage / tau, 0.)
    features = relative.mean(dim=(-2, -1), dtype=torch.float64).cpu().numpy()
    if features.shape != (2, 400) or not np.isfinite(features).all() or not ((0. <= features) & (features <= 1.)).all():
        raise ValueError("Invalid late subthreshold fractions")
    return features


def previous_bank():
    ref = BASE.sealed(EARLY_REVIEW, EARLY_REVIEW_SHA)
    verified = read(checked(ref))
    require(verified["schema"] == "goal43_K4_W0_early_cue_verified_bank_v1"
            and verified["status"] == "verified_target_free_bank"
            and verified["rows"] == 560 and verified["canaries"] == 5 and verified["version"] == 1
            and verified["qualified_cue_bank"]["sha256"] == EARLY_BANK_SHA and verified["target_free_variation_gate"]
            and not verified["human_outcomes_opened"] and not verified["held_outcomes_opened"]
            and verified["cue_axis"] == FEATURE_AXIS and verified["window_overlap_ticks"] == early.early_overlap().tolist(),
            "Exact protected early-cue reference changed")
    return ref, verified


def fixture_with_early(original, parity, verified):
    fixture, references, archive = early.portable_fixture("source0", original, parity)
    expected_runtime = {field: verified["runtime"][field] for field in PREVIOUS.RUNTIME_FIELDS}
    require(fixture["runtime_gate"] == expected_runtime, "Goal40 and Goal43 runtime proof differ")
    with np.load(checked(verified["qualified_cue_bank"]), allow_pickle=False) as data:
        ids, cues = data["ids"], data["early_cues"]
    require(ids.shape == (560,) and ids.dtype == np.int32 and np.all(np.diff(ids) > 0)
            and cues.shape == (560, 2, 400) and cues.dtype == np.float64 and np.isfinite(cues).all(),
            "Exact early-cue archive geometry changed")
    by_index = {int(i): array_identity(cue) for i, cue in zip(ids, cues, strict=True)}
    require(set(by_index) == {row["index"] for row in fixture["rows"]}, "Early archive image scope changed")
    fixture["rows"] = [dict(row, expected_early_cues=by_index[row["index"]]) for row in fixture["rows"]]
    return dict(fixture, schema=SCHEMA, late_bin_edges_ticks=EDGE_TICKS), references, archive


def late_worker(verified):
    source = early.potential_worker(verified)
    substitutions = (
        ("FIXTURE = json.loads", getsource(late_voltage) + "\n\nFIXTURE = json.loads"),
        ("goal43_k4_potential_feasibility", REMOTE_FOLDER),
        ("goal43_k4_exact_w0_source", "goal43_k4_exact_w0_late_source"),
        ('    report["feature_axis"] = FIXTURE["feature_axis"]',
         '    report["feature_axis"] = FIXTURE["feature_axis"]\n'
         '    require(ticks[8:11].tolist() == FIXTURE["late_bin_edges_ticks"], "Late clock changed")\n'
         '    report["late_bin_edges_ticks"] = ticks[8:11].tolist()'),
        ('        exact = actual == fixture["expected_conv3"]',
         '        early_identity = array_identity(early_pair)\n'
         '        exact_spike = actual == fixture["expected_conv3"]\n'
         '        exact_early = early_identity == fixture["expected_early_cues"]\n'
         '        exact = exact_spike and exact_early'),
        ('archived_conv3=fixture["expected_conv3"], exact_conv3=exact,',
         'archived_conv3=fixture["expected_conv3"], exact_conv3=exact_spike,\n'
         '                   observed_early_cues=early_identity, exact_early_cues=exact_early,'),
        ('            batch_arrays.append(early_pair)', '            with torch.no_grad():\n'
         '                late = late_voltage(raw, latch, model.conv3_channel_thresholds, torch, np)\n'
         '            batch_arrays.append(late)'),
        ('            row["early_cues"] = array_identity(early_pair)\n'
         '            row["nonzero_channels"] = np.count_nonzero(early_pair, axis=1).tolist()\n'
         '            row["max_cues"] = early_pair.max(axis=1).tolist()',
         '            row["late_voltage"] = array_identity(late)\n'
         '            row["late_first_counts"] = array_identity(pooled3["global_sum"][8:10])'),
        ('f"early_cues_{len(report[\'chunks\']):03d}.npz"', 'f"late_voltage_{len(report[\'chunks\']):03d}.npz"'),
        ("early_cues=np.stack(batch_arrays)", "late_voltage=np.stack(batch_arrays)"),
        ('all(item["exact_conv3"] for item in report["rows"])',
         'all(item["exact_conv3"] and item["exact_early_cues"] for item in report["rows"])'),
        ('all(row["exact_conv3"] for row in report["rows"])',
         'all(row["exact_conv3"] and row["exact_early_cues"] for row in report["rows"])'),
        ('"verified_exact_cuda_early_cues" if report["all_rows_bit_exact"]',
         '"verified_exact_cuda_late_cues" if report["all_rows_bit_exact"]'),
        ("VISION_K4_POTENTIAL", "VISION_K4_LATE_POTENTIAL"),
    )
    for before, after in substitutions:
        source = early.exact_replace(source, before, after)
    require("model.intermediate(spikes)" in source and "late_voltage=np.stack(batch_arrays)" in source
            and "early_cues=np.stack" not in source, "Unexpected change to physical forward or export")
    return source


def build(run_id):
    require(re.fullmatch(PREFIX + r"\d{8}t\d{6}z", run_id), "Use one fresh timestamped run identity")
    dist, work = (BASE.ROOT / "dist/kaggle_parallel_vision" / run_id,
                  BASE.WORK / "kaggle_parallel_vision" / run_id)
    free_before = disk_usage(BASE.WORK).free
    require(not dist.exists() and not work.exists()
            and free_before >= early.PACKAGE_FORECAST + early.PUBLISHED_FORECAST + early.HOST_SAVE_RESERVE,
            "Fresh paths and room for the preserved extraction required")
    parity, old, canary_notebook, metadata, original, raw, vendor, worker = PREVIOUS.canary()
    early_ref, verified = previous_bank()
    fixture, references, archive = fixture_with_early(original, old, verified)
    packed = base64.b64encode(zlib.compress(PREVIOUS.canonical(fixture), level=9)).decode()
    require(json.loads(zlib.decompress(base64.b64decode(packed, validate=True))) == fixture,
            "Embedded exact fixture changed")
    fixture_sha = sha256(PREVIOUS.canonical(fixture)).hexdigest()
    work.mkdir(parents=True)
    cold = BASE.check_source(raw, vendor, work)
    dist.mkdir(parents=True)
    (dist / "source.zip").write_bytes(raw)
    (dist / "vendor.zip").write_bytes(vendor)
    fixture_ref = BASE.json_write(dist / "fixture.json", fixture)
    directory = dist / JOB
    directory.mkdir()
    slug = f"yasharrshahir/{JOB}-{run_id.removeprefix(PREFIX)}"
    job = dict(job=JOB, account="yasharrshahir", profile="personal", tasks=["4class"], profiles=["gray_background"],
               run_id=run_id, round_id=run_id, stage=STAGE, operation="extract", family="Exact frozen K4 late Conv3 cue",
               directory=str(directory.resolve()), kernel_slug=slug, expected_version_number=1,
               expected_input_versions=BASE.DATA_PINS, expected_checkpoint_sha256={"4class": fixture["model"]["checkpoint_sha256"]},
               exact_trained_kernel_input=BASE.TRAINED_INPUT, fixture_sha256=fixture_sha, bundle_sha256=BASE.SOURCE_SHA,
               bundle_path=str((dist / "source.zip").resolve()), vendor_sha256=BASE.VENDOR_SHA, chunk_size=20,
               requested_machine_shape="NvidiaTeslaT4", gpu_required=True, wall_seconds=900, save_reserve_seconds=60,
               snn_training=False, human_data_uploaded=False, human_fit_accepted=False)
    code = ("JOB=" + repr(job) + "\nFIXTURE_ZLIB=" + repr(packed) + "\nSOURCE=" + repr(base64.b64encode(raw).decode())
            + "\nVENDOR=" + repr(base64.b64encode(vendor).decode()) + "\n" + late_worker(worker))
    compile(code, "<goal43-k4-late-cue>", "exec")
    notebook = directory / "extract.ipynb"
    notebook_ref = BASE.json_write(notebook, dict(cells=[
        dict(cell_type="markdown", id="k4-late-cue-scope", metadata={}, source=DESIGN["scope"]),
        dict(cell_type="code", id="k4-late-cue-run", metadata={}, execution_count=None, outputs=[], source=code)],
        metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")),
        nbformat=4, nbformat_minor=5))
    require(notebook.stat().st_size < 950000, "Prepared notebook exceeds prior validated size")
    job["notebook_sha256"] = notebook_ref["sha256"]
    metadata.update(id=slug, title=slug.split("/")[1], code_file=notebook.name)
    metadata_ref = BASE.json_write(directory / "kernel-metadata.json", metadata)
    BASE.json_write(directory / "job-spec.json", job)
    request, _, fingerprint = prepare_job(job)
    require(request == metadata and metadata["is_private"] and not metadata["enable_internet"]
            and metadata["docker_image"] == BASE.OLD_DOCKER, "Private pinned notebook request changed")
    jobs = BASE.json_write(dist / "jobs_manifest.json", dict(schema="parallel_vision_jobs_v1", stage=STAGE,
                           run_id=run_id, round_id=run_id, jobs=[job], raw_human_upload=False))
    state = BASE.json_write(work / "deployment.json", dict(schema="parallel_vision_deployment_v1",
                    run_id=run_id, jobs_manifest=jobs["path"], jobs={JOB: dict(job=JOB, ref=slug,
                    account=job["account"], profile=job["profile"], status="PREPARED_NOT_SUBMITTED")}))
    return BASE.json_write(work / "cold_source_preflight.json", dict(
        schema=SCHEMA, status="offline_prepared_not_submitted", run_id=run_id, design=DESIGN,
        builder=bind(__file__), jobs=jobs, deployment=state, notebook=notebook_ref, metadata=metadata_ref,
        source_fingerprint=fingerprint, fixture=fixture_ref, fixture_sha256=fixture_sha,
        approved_Goal40_canary=parity, exact_original_canary_notebook=canary_notebook,
        early_review=early_ref, exact_early_bank=verified["qualified_cue_bank"],
        full_fixture_references=references, full_fixture_archive_chunks=archive,
        original_source_sha256=BASE.SOURCE_SHA, original_vendor_sha256=BASE.VENDOR_SHA,
        rows=560, exact_canaries=5, late_bin_edges_ticks=EDGE_TICKS, uncompressed_worker_voltage_bytes=RAW_CUE_BYTES,
        free_before_bytes=free_before, free_after_bytes=disk_usage(BASE.WORK).free,
        offline_package_forecast_bytes=early.PACKAGE_FORECAST, published_output_forecast_bytes=early.PUBLISHED_FORECAST,
        save_reserve_bytes=early.HOST_SAVE_RESERVE, isolated_imports=cold, code_compiles=True,
        local_forwards=0, neural_decision_runs=0, human_outcomes_opened=False, held_outcomes_opened=False,
        raw_human_uploads=0, dataset_or_notebook_uploads=0, gpu_submitted=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    print(json.dumps(build(parser.parse_args().run_id), indent=2))
