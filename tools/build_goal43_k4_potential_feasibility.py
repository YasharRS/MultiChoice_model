"""Build a private offline package for exact frozen K4 Conv3 early-voltage feasibility."""

from argparse import ArgumentParser
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from shutil import disk_usage
import zlib

import numpy as np

from tools import build_goal40_k4_lower_layer_cuda_canary as base
from tools import build_goal40_k4_lower_layer_extraction as previous
from tools.kaggle_parallel_vision import prepare_job
from tools.protected_kinetic_api import bind
from tools.validate_goal38_reporting_folds import require


SCHEMA = "goal43_K4_W0_CUDA_early_potential_feasibility_v1"
PREFIX = "goal43-k4-potential-"
START_TICK, END_TICK, LAST_EARLY_TICK = 500, 10500, 3000
HOST_SAVE_RESERVE = 512 * 2**20
PUBLISHED_FORECAST = 16 * 2**20
PACKAGE_FORECAST = 4 * 2**20
DESIGN = {
    "purpose": "Test whether exact frozen W0 retains usable early subthreshold variation upstream of spikes.",
    "scope": "Original protocol_01 source_0 ownTRAIN original JPEGs only. No behavioral outcomes, fits, Wang "
             "simulation, learned weights or preprocessing changes.",
    "clock": "First 250 modeled ms from simulation t=50 ms, half-open [50,300) ms, original 30-bin tick "
             "partition and fractional coverage of bin 8. Ordered vision bins are not physical time themselves.",
    "subthreshold": "For each channel and early bin, spatially average max(raw voltage,0)/saved channel threshold "
                    "over all 225 positions, assigning zero to positions that have already fired including this bin. "
                    "Duration-average the result over the fixed early interval, producing one 400-vector.",
    "first_event": "Use the same 225-position spatial denominator and duration weights on latched first-event "
                   "indicators from the very same forward. The two vectors have the same width and clock.",
    "semantics": "Raw is the signed Conv3 convolution before channel threshold and sign. Wave is the binary "
                 "post-threshold state. The latched wave records whether the position has fired by that bin. "
                 "A previously fired position cannot contribute subthreshold voltage again. Both are diagnostics "
                 "and no summary is injected as a Poisson rate.",
    "stops": "Reproduce exact archived global and regional first-spike hashes per image, actual T4/pinned runtime "
             "and no weight/activation changes. The first five canaries precede all other rows. No behavioral "
             "probe unless both .92 Cup and Pear have between-image variation in the frozen early cue.",
    "future_gate": "If the feasibility result permits a separate frozen probe, use exact W0 as protected comparator "
                   "and matched W0 plus early first-event cue. One ridge setting and the three original source "
                   "groups, 499 complete profile permutations, both reciprocal .92 directions, pooled/all-group "
                   "wrong-choice Brier gains, and no worse pooled/easy difficulty vs all controls. No held scoring.",
}


def early_overlap():
    ticks = np.rint(np.linspace(START_TICK, END_TICK, 31)).astype(np.int64)
    widths = np.clip(LAST_EARLY_TICK - ticks[:-1], 0, np.diff(ticks))
    return widths[:8]


def early_potential_summary(raw, latch, first, thresholds, overlap, torch, np):
    """This function is embedded unchanged into the offline notebook worker."""
    if (raw.shape != (30, 400, 15, 15) or latch.shape != raw.shape or first.shape != raw.shape
            or thresholds.shape != (400,) or len(overlap) != 8 or sum(overlap) != 2500):
        raise ValueError("Unexpected frozen Conv3 or early-bin geometry")
    if not bool(torch.isfinite(raw[:8]).all() and torch.isfinite(thresholds).all() and (thresholds > 0).all()):
        raise ValueError("Invalid early voltage or saved physical threshold")
    tau = thresholds[None, :, None, None]
    voltage = raw[:8]
    active = (voltage > 0.) & (voltage <= tau) & (latch[:8] == 0)
    relative = torch.where(active, voltage / tau, 0.)
    voltage_by_bin = relative.mean(dim=(-2, -1), dtype=torch.float64).cpu().numpy()
    event_by_bin = first[:8].to(torch.float64).mean(dim=(-2, -1)).cpu().numpy()
    voltage_summary = np.average(voltage_by_bin, axis=0, weights=overlap)
    event_summary = np.average(event_by_bin, axis=0, weights=overlap)
    pair = np.stack((voltage_summary, event_summary))
    if pair.shape != (2, 400) or not np.isfinite(pair).all() or not ((0. <= pair) & (pair <= 1.)).all():
        raise ValueError("Invalid early feature summaries")
    return pair


def exact_replace(text, before, after):
    require(text.count(before) == 1, "Unexpected immutable Goal40 worker anchor: " + before)
    return text.replace(before, after, 1)


def potential_worker(verified):
    # Preserve the exact prior source imports, actual runtime gates and frozen Conv3 forward.
    source = previous.full_worker(verified)
    start = source.index('            cumulative = np.cumsum(pooled2["regional_sum"]')
    stop = source.index("            batch_arrays.append(epochs)", start)
    source = source[:start] + '            epochs = early_pair\n' + source[stop:]
    substitutions = (
        ("import zipfile\nimport zlib", "import zipfile\nimport zlib\n\n" + getsource(early_potential_summary)),
        ("goal40_k4_lower_layer_extraction", "goal43_k4_potential_feasibility"),
        ("goal40_k4_source0_frozen_case_source", "goal43_k4_exact_w0_source"),
        ('rows=[], chunks=[], images_planned=560, forwards_completed=0,',
         'rows=[], chunks=[], images_planned=len(FIXTURE["rows"]), forwards_completed=0,'),
        ("    from vision.layer_audit import summarize_wave\n", ""),
        ("    widths = np.diff(np.rint(np.linspace(50., 1050., 31) / .1))",
         "    ticks = np.rint(np.linspace(500, 10500, 31)).astype(np.int64)\n"
         "    overlap = np.clip(3000 - ticks[:-1], 0, np.diff(ticks))\n"
         "    require(np.count_nonzero(overlap) == 8 and int(overlap.sum()) == 2500\n"
         '            and overlap[:8].tolist() == FIXTURE["overlap_ticks"], "Early clock changed")\n'
         '    report["window_overlap_ticks"] = overlap[:8].tolist()\n'
         '    report["feature_axis"] = FIXTURE["feature_axis"]'),
        ('            pooled2, stats = summarize_wave(layers[2][1])',
         '            early_pair = early_potential_summary(raw, latch, first, model.conv3_channel_thresholds,\n'
         '                                                 overlap[:8], torch, np)'),
        ("                   conv2_first_crossings=stats, seconds=time.monotonic()-before)",
         "                   seconds=time.monotonic()-before)"),
        ('        if exact:\n            epochs = early_pair\n            batch_arrays.append(epochs)\n'
         '            batch_indices.append(index)\n            row["conv2_epoch_regional"] = array_identity(epochs)',
         '        if exact:\n            batch_arrays.append(early_pair)\n            batch_indices.append(index)\n'
         '            row["early_cues"] = array_identity(early_pair)\n'
         '            row["nonzero_channels"] = np.count_nonzero(early_pair, axis=1).tolist()\n'
         '            row["max_cues"] = early_pair.max(axis=1).tolist()'),
        ('f"conv2_chunk_{len(report[\'chunks\']):03d}.npz"', 'f"early_cues_{len(report[\'chunks\']):03d}.npz"'),
        ("conv2_epoch_regional=np.stack(batch_arrays)", "early_cues=np.stack(batch_arrays)"),
        ('print(f"VISION_K4_CONV2 done={report[\'forwards_completed\']} total=560", flush=True)',
         'print(f"VISION_K4_POTENTIAL done={report[\'forwards_completed\']} total={len(FIXTURE[\'rows\'])}", flush=True)'),
        ('report["forwards_completed"] == 560 and', 'report["forwards_completed"] == len(FIXTURE["rows"]) and'),
        ('"verified_exact_cuda_source0_extraction" if report["all_rows_bit_exact"]',
         '"verified_exact_cuda_early_cues" if report["all_rows_bit_exact"]'),
        ('        report["rows"].append(row)\n        if not exact:',
         '        report["rows"].append(row)\n'
         '        if report["forwards_completed"] == 5:\n'
         '            report["exact_canaries"] = all(item["exact_conv3"] for item in report["rows"])\n'
         '            require(report["exact_canaries"], "Original five exact W0 canaries did not pass")\n'
         '            flush_chunk()\n'
         '            save()\n'
         '        if not exact:'),
    )
    for before, after in substitutions:
        source = exact_replace(source, before, after)
    require("pooled2" not in source and "conv2_epoch_regional" not in source and "model.intermediate(spikes)" in source
            and 'raw, wave, _ = layers[3]' in source
            and '_latched_first_crossings(wave)' in source
            and 'event_summaries(Conv3Activity(raw, latch, first))' in source,
            "Unexpected extraction change or leftover Conv2 payload")
    return source


def portable_fixture(mode, original, receipt):
    if mode == "source0":
        fixture, refs, archive = previous.extraction_fixture(original, receipt)
    else:
        fixture = dict(original, runtime_gate={key: receipt["runtime"][key] for key in previous.RUNTIME_FIELDS})
        refs, archive = {}, []
    require(len(fixture["rows"]) == (560 if mode == "source0" else 5)
            and fixture["rows"][:5] == original["rows"], "Five original spike canaries must run first")
    return dict(fixture, schema=SCHEMA, mode=mode, overlap_ticks=early_overlap().tolist(),
                feature_axis=["subthreshold_voltage_fraction", "first_event_fraction"]), refs, archive


def build(run_id, mode):
    require(re.fullmatch(PREFIX + mode + r"-\d{8}t\d{6}z", run_id) is not None,
            "Use the mode plus a fresh timestamped run ID")
    dist = base.ROOT / "dist/kaggle_parallel_vision" / run_id
    work = base.WORK / "kaggle_parallel_vision" / run_id
    free_before = disk_usage(base.WORK).free
    forecast = PACKAGE_FORECAST + PUBLISHED_FORECAST + HOST_SAVE_RESERVE
    require(not dist.exists() and not work.exists() and free_before >= forecast, "Expected fresh paths and save reserve")
    parity, receipt, canary_notebook, metadata, original, raw, vendor, verified = previous.canary()
    fixture, references, archive = portable_fixture(mode, original, receipt)
    packed = base64.b64encode(zlib.compress(previous.canonical(fixture), level=9)).decode()
    require(json.loads(zlib.decompress(base64.b64decode(packed, validate=True))) == fixture,
            "Portable feature fixture changed")
    fixture_sha = sha256(previous.canonical(fixture)).hexdigest()
    work.mkdir(parents=True)
    cold = base.check_source(raw, vendor, work)
    dist.mkdir(parents=True)
    (dist / "source.zip").write_bytes(raw)
    (dist / "vendor.zip").write_bytes(vendor)
    fixture_ref = base.json_write(dist / "fixture.json", fixture)
    name = f"vision-g43-k4-pot-{mode}"
    stage = f"research_goal43_k4_potential_{mode}"
    directory = dist / name
    directory.mkdir()
    slug = f"yasharrshahir/{name}-{run_id.rsplit('-', 1)[1]}"
    job = dict(job=name, account="yasharrshahir", profile="personal", tasks=["4class"],
               profiles=["gray_background"], run_id=run_id, round_id=run_id, stage=stage, operation="extract",
               family=f"Exact frozen K4 early Conv3 cue {mode}", directory=str(directory.resolve()),
               kernel_slug=slug, expected_version_number=1, expected_input_versions=base.DATA_PINS,
               expected_checkpoint_sha256={"4class": fixture["model"]["checkpoint_sha256"]},
               exact_trained_kernel_input=base.TRAINED_INPUT, fixture_sha256=fixture_sha,
               bundle_sha256=base.SOURCE_SHA, bundle_path=str((dist / "source.zip").resolve()),
               vendor_sha256=base.VENDOR_SHA, chunk_size=20, requested_machine_shape="NvidiaTeslaT4",
               gpu_required=True, wall_seconds=900 if mode == "source0" else 600, save_reserve_seconds=60,
               snn_training=False, human_data_uploaded=False, human_fit_accepted=False)
    code = ("JOB=" + repr(job) + "\nFIXTURE_ZLIB=" + repr(packed) + "\nSOURCE=" + repr(base64.b64encode(raw).decode())
            + "\nVENDOR=" + repr(base64.b64encode(vendor).decode()) + "\n" + potential_worker(verified))
    compile(code, "<goal43-k4-potential-feasibility>", "exec")
    notebook = directory / "extract.ipynb"
    notebook_ref = base.json_write(notebook, dict(cells=[
        dict(cell_type="markdown", id="k4-early-cue-scope", metadata={},
             source="Frozen W0 Conv3 early-potential feasibility. " + DESIGN["scope"]),
        dict(cell_type="code", id="k4-early-cue-run", metadata={}, execution_count=None, outputs=[], source=code)],
        metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")),
        nbformat=4, nbformat_minor=5))
    require(notebook.stat().st_size < 950000, "Prepared notebook exceeds prior validated local cap")
    job["notebook_sha256"] = notebook_ref["sha256"]
    metadata.update(id=slug, title=slug.split("/")[1], code_file=notebook.name)
    metadata_ref = base.json_write(directory / "kernel-metadata.json", metadata)
    base.json_write(directory / "job-spec.json", job)
    prepared, _, fingerprint = prepare_job(job)
    require(prepared == metadata and metadata["is_private"] and not metadata["enable_internet"],
            "Unexpected private request change")
    jobs = base.json_write(dist / "jobs_manifest.json", dict(schema="parallel_vision_jobs_v1", stage=stage,
                            run_id=run_id, round_id=run_id, jobs=[job], raw_human_upload=False))
    state = base.json_write(work / "deployment.json", dict(schema="parallel_vision_deployment_v1",
                    run_id=run_id, jobs_manifest=jobs["path"], jobs={name: dict(job=name, ref=slug,
                    account=job["account"], profile=job["profile"], status="PREPARED_NOT_SUBMITTED")}))
    return base.json_write(work / "cold_source_preflight.json", dict(
        schema=SCHEMA, status="offline_prepared_not_submitted", mode=mode, run_id=run_id,
        design=DESIGN, builder=bind(__file__), jobs=jobs, deployment=state, notebook=notebook_ref,
        metadata=metadata_ref, source_fingerprint=fingerprint, fixture=fixture_ref, fixture_sha256=fixture_sha,
        approved_Goal40_canary=parity, exact_original_canary_notebook=canary_notebook,
        full_fixture_references=references, full_fixture_archive_chunks=archive,
        original_source_sha256=base.SOURCE_SHA, original_vendor_sha256=base.VENDOR_SHA,
        rows=len(fixture["rows"]), exact_canaries=5, uncompressed_cue_bytes=len(fixture["rows"]) * 2 * 400 * 8,
        free_before_bytes=free_before, free_after_bytes=disk_usage(base.WORK).free,
        offline_package_forecast_bytes=PACKAGE_FORECAST, published_output_forecast_bytes=PUBLISHED_FORECAST,
        save_reserve_bytes=HOST_SAVE_RESERVE, isolated_imports=cold, code_compiles=True,
        local_forwards=0, neural_decision_runs=0, human_outcomes_opened=False, held_outcomes_opened=False,
        raw_human_uploads=0, dataset_or_notebook_uploads=0, gpu_submitted=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mode", choices=("canary", "source0"), required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.run_id, args.mode), indent=2))
