"""Reproduce the archived Goal47 worker guard on the original JPEGs."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from zipfile import ZipFile
import sys

from tools import build_goal47_regional_s1 as build
from tools import goal46_conv3_spatial_worker as shared
from tools.compare_goal38_sensory_reporting import save_new
from tools.goal47_regional_s1_worker import measure_conv3_pair
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


def reproduce(run, quick=False, preservation_only=False):
    start, process_start = perf_counter(), process_time()
    cold = read(run / "cold_preflight.json")
    state = read(run / "deployment.json")
    jobs = read(checked(cold["jobs"]))["jobs"]
    base = read(checked(build.spatial.pinned(build.BASE, build.BASE_SHA)))
    sources = read(checked(base["vision_identity"]))
    original = read(checked(base["original_JPEGs"]))["tasks"]
    encoder_path = checked(cold["sources"]["encoder"])
    encoder = {}
    exec(compile(encoder_path.read_bytes(), str(encoder_path), "exec"), encoder)
    archived_worker = build.spatial.pinned(run / "failed_worker_source.py", cold["sources"]["extension"]["sha256"])
    archived_builder = build.spatial.pinned(run / "failed_builder_source.py", cold["source"]["sha256"])
    attempts, diagnoses = [], {}
    for job in jobs:
        status = state["jobs"][job["job"]]
        inventory = run / "artifact_inventory" / (job["job"] + ".json")
        inv = read(inventory)
        require(status["status"] == "ERROR" and status["backup_complete"]
                and status["version_number"] == status["official_submission"]["version"] == inv["version_number"] == 1
                and status["official_submission"]["private"]
                and status["official_submission"]["source_fingerprint"] == job["planned_source_fingerprint"]
                and inv["downloaded_files"] == inv["currently_published_files"]
                and inv["ref"] == job["kernel_slug"] and inv["backup_complete"], "Failed exact-v1 not preserved")
        files = {item["name"]: build.spatial.pinned(item["local_path"], item["sha256"]) for item in inv["files"]}
        logs = {name: build.spatial.pinned(inv[name]["local_path"], inv[name]["sha256"])
                for name in ("log_backup", "live_log_backup") if inv.get(name, {}).get("sha256")}
        report = read(checked(files["conv3_spatial/report.json"]))
        gpu = read(checked(files["conv3_spatial/gpu_latest.json"]))
        require(report["completed"] == 0 and len(report["blank_checks"]) == 2
                and report["error"] == "Final Conv3 state differs for the same S1 support"
                and gpu["version_number"] == 1 and gpu["ref"] == job["kernel_slug"]
                and len(gpu["gpus"]) == 2 and all("T4" in g["name"] for g in gpu["gpus"]),
                "Unexpected original GPU failure")
        attempts.append(dict(ref=job["kernel_slug"], version=1, inventory=bind(inventory), files=files, logs=logs,
            official=status["official_submission"], worker_wall_seconds=report["wall_seconds"],
            gpu_devices=report["gpu_devices"], completed=report["completed"]))
    if preservation_only:
        goal = read(checked(read(checked(cold["registration"]))["goal"]))
        mechanism = read(checked(goal["evidence"]["regional_timing_technical_preflight"]))
        require("Use the registered regional S1 ordering" in goal["first_comparison"]["changed"]
                and all("final_Conv3_bit_exact" in row for task in mechanism["tasks"].values() for row in task["rows"]),
                "Registered input intervention or sampled downstream check changed")
        return save_new(run / "failed_guard_preservation.json", dict(
            schema="goal47_regional_s1_failed_guard_preservation_v1",
            status="failed_guard_outside_registered_invariants", run=bind(run / "deployment.json"),
            panel=cold["registration"], attempts=attempts, failed_worker=archived_worker,
            failed_builder=archived_builder, original_jpegs=base["original_JPEGs"],
            old_cpu_sample=goal["evidence"]["regional_timing_technical_preflight"],
            frozen_gates="Exact S1 support and cumulative bin budget, original GPU reference parity, blank, first crossings, frozen model",
            retry_gate="Reproduce each old failure predicate in the same pinned GPU runtime while logging the raw, threshold and latched differences separately",
            human_outcomes_read=False, recorded_at=now()))
    models = sources["models"]
    for task in (("3class",) if quick else models):
        model_refs = models[task]
        pixel_manifest = checked(original[task]["pixels"])
        pixels = {row["index"]: row for row in read(pixel_manifest)["rows"]}
        task_jobs = [j for j in jobs if j["tasks"] == [task]]
        rows = [row for j in task_jobs for row in read(checked(j["registered_fixture"]))["rows"][:4]]
        if quick:
            rows = rows[:1]
        with TemporaryDirectory(dir=run, prefix="cpu-diagnosis-") as name:
            scratch = Path(name)
            vendor = cold["tasks"][task]["vendor"]
            shared.unpack(checked(vendor).read_bytes(), vendor["sha256"], scratch)
            if str(scratch) not in sys.path:
                sys.path.insert(0, str(scratch))
            from PIL import Image
            import torch
            from vision.checkpoints import state_sha256
            from vision.frozen_cases import SharedFrozenExtractor, restore_learned_case
            from vision.preprocessing import S1Transform

            torch.set_num_threads(1)
            model, identity = restore_learned_case(checked(model_refs["checkpoint"]), checked(model_refs["metadata"]),
                task, "cpu", expected_metadata_sha256=model_refs["metadata"]["sha256"])
            require(identity == model_refs["model"], "Unexpected physical SNN identity")
            activation = SharedFrozenExtractor.activation_signature(model)
            transform = S1Transform("gray_background", timesteps=30)

            def inspect(image):
                ref = transform(image)
                alt = encoder["regional_first_spikes"](ref)
                require(torch.equal(ref[-1], alt[-1])
                        and torch.equal(ref.flatten(1).sum(1), alt.flatten(1).sum(1)), "Registered S1 invariant failed")
                move = int((ref.sum(0) != alt.sum(0)).count_nonzero())
                summaries, changed, changes = measure_conv3_pair(model, ref, alt)
                if not quick:
                    physical = model.extract_conv3(ref).events.sum(dim=(0, 2, 3)).cpu().numpy()
                    require((physical == summaries["global_sum"].sum(axis=0)).all(), "First-event summary differs")
                return summaries, changed, changes, move

            result = []
            with torch.inference_mode():
                a, b, blank, moved = inspect(Image.new("L", (256, 256), 127))
                require(not a["global_sum"].any() and not b["global_sum"].any()
                        and not any(blank.values()) and not moved, "Blank changed")
                for row in rows:
                    record = pixels[row["index"]]
                    path = Path(record["path"]).resolve(strict=True)
                    require(path.is_relative_to(pixel_manifest.parent.resolve()), "Original JPEG escaped its archive")
                    original_jpeg = build.spatial.pinned(path, record["sha256"])
                    payload = checked(original_jpeg).read_bytes()
                    require(sha256(payload).hexdigest() == row["jpeg_sha256"], "Original fixture JPEG differs")
                    with Image.open(BytesIO(payload)) as image:
                        a, _, changes, moved = inspect(image)
                    gpu_reference_equal = all(shared.array_identity(a[k]) == row["expected_conv3"][k]
                                              for k in ("global_sum", "regional_sum"))
                    result.append(dict(index=row["index"], original_jpeg=original_jpeg,
                        old_gpu_reference_equal=gpu_reference_equal, s1_moved_events=moved, downstream=changes))
            require(state_sha256(model) == identity["parameter_sha256"]
                    and SharedFrozenExtractor.activation_signature(model) == activation, "Frozen parameters changed")
            diagnoses[task] = dict(rows=result, blank=blank, verified_frozen_model=identity)
    reproduced = any(any(row["downstream"][key] for key in ("final_raw_changes", "full_first_event_removed",
                     "full_first_event_added")) for task in diagnoses.values() for row in task["rows"])
    output = "guard_diagnosis_early.json" if quick else "guard_diagnosis.json"
    return save_new(run / output, dict(schema="goal47_regional_s1_failed_guard_diagnosis_v1",
        status="local_CPU_sample_checked", original_predicate_reproduced=reproduced, run=bind(run / "deployment.json"),
        panel=cold["registration"], attempts=attempts, failed_worker=archived_worker,
        failed_builder=archived_builder, original_jpegs=base["original_JPEGs"],
        changed_scope="Only S1 timing changes. Downstream final Conv3 and accumulated first-event support can vary.",
        fixed="S1 final support and cumulative/per-bin budget; the frozen SNN, blank and exact GPU reference parity.",
        local_runtime=str(torch.__version__), sample=diagnoses, wall_seconds=perf_counter() - start,
        process_seconds=process_time() - process_start,
        human_outcomes_read=False, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--failed-run", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--preservation-only", action="store_true")
    args = parser.parse_args()
    print(reproduce(args.failed_run.resolve(), args.quick, args.preservation_only))
