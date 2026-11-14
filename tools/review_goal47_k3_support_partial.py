"""Verify the preserved K3 support shard without scoring incomplete coverage."""

from collections import Counter
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools import review_goal47_k3_support_s1 as verifier
from tools.compare_goal38_sensory_reporting import save_new


RUN = verifier.WORK / "kaggle_parallel_vision/goal47-local-support-s1-20261113t121758z"
CONTROLLER = RUN / "k3_shard2_observation_01.json"
REF = "yshahir/vision-g47support-3c-s2-20261113t121758z"


def verify():
    start, wall = process_time(), perf_counter()
    bind, checked, read, require = verifier.bind, verifier.checked, verifier.read, verifier.require
    observer_ref = bind(CONTROLLER)
    observer = read(checked(observer_ref))
    require(observer["stage"] == "terminal_preserved" and observer["exact_status"] == "COMPLETE"
            and observer["identity"]["ref"] == REF and observer["identity"]["version"] == 1,
            "Original exact K3 terminal receipt required")
    state = read(checked(observer["terminal"]))
    manifest = read(checked(observer["identity"]["manifest"]))
    job, = manifest["jobs"]
    files, report, fixture, inventory_ref = verifier.check_published(job, state, RUN)
    require(inventory_ref == observer["inventory"] and len(files) == observer["files"] == 7,
            "Incomplete published single-shard backup")
    inventory = read(checked(inventory_ref))
    weights = inventory["input_weights"]
    require(weights["backup_complete"] and len(weights["files"]) == 1, "Frozen K3 checkpoint backup required")
    frozen, = weights["files"]
    require(frozen["task"] == "3class" and frozen["sha256"] == weights["checkpoint_sha256"]["3class"],
            "Frozen K3 checkpoint hash differs")
    checkpoint = Path(frozen["local_path"]).resolve(strict=True)
    require(checkpoint.is_relative_to((RUN / "input_weights").resolve())
            and checkpoint.stat().st_size == frozen["size_bytes"]
            and bind(checkpoint)["sha256"] == frozen["sha256"], "Saved frozen checkpoint differs")

    cold_ref = bind(RUN / "cold_preflight.json")
    cold = read(checked(cold_ref))
    panel = read(checked(cold["registration"]))
    support = read(checked(cold["failure_directed_registration"]))
    fixed = support["fixed_parameters"]
    pixel_source = read(verifier.OUT / "local_support_pixel_audit_01.json")
    pixels_ref = pixel_source["tasks"]["3class"]["pixels"]
    pixels = {row["index"]: row for row in read(checked(pixels_ref))["rows"]}
    expected = {row["index"]: row for row in fixture["rows"]}
    planned = set(panel["tasks"]["3class"]["screen_indices"])
    require(len(expected) == 45 and len(planned) == 90 and set(expected) <= planned,
            "Original 45/90 scoped images required")
    cold_manifest = read(checked(cold["jobs"]))
    cold_shard, = [old for old in cold_manifest["jobs"] if old["registered_fixture"] == job["registered_fixture"]]
    require(all(cold_shard[key] == job[key] for key in ("source_sha256", "encoder_sha256", "fixture_sha256",
                                                       "expected_checkpoint_sha256", "expected_input_versions"))
            and pixel_source["candidate_registration"] == cold["failure_directed_registration"]
            and report["schema"] == "goal47_local_support_s1_extraction_v1"
            and report["encoder_sha256"] == cold["sources"]["support_encoder"]["sha256"]
            and report["downstream_Conv3_is_measured"] and not report["s1_support_and_bin_budgets_preserved"],
            "Submitted shard or exact support encoder changed")

    zero = verifier.array_identity(verifier.ZERO.astype(np.uint8).reshape(30, 400, 3, 3))
    blanks = report["blank_checks"]
    require(len(blanks) == len(report["gpu_devices"]) > 0
            and sorted(entry["device"] for entry in blanks) == list(range(len(blanks)))
            and all(entry["regional"] == entry["reference"] == zero for entry in blanks),
            "Exact blank zero required on each extracted device")
    measured, chunks = {}, set()
    for chunk in report["published_chunks"]:
        name = "conv3_spatial/" + chunk["file"]
        require(name not in chunks and name in files and bind(files[name])["sha256"] == chunk["sha256"],
                "Published feature chunk identity changed")
        chunks.add(name)
        records = chunk["rows"]
        with np.load(files[name], allow_pickle=False) as payload:
            require(set(payload.files) == {"index", *verifier.ARRAYS}, "Unexpected feature arrays")
            ids = payload["index"]
            np.testing.assert_array_equal(ids, [row["index"] for row in records])
            reference, candidate = (payload[key] for key in verifier.ARRAYS)
        require(ids.dtype == np.int64 and reference.shape == candidate.shape == (len(ids), *verifier.TAIL),
                "Malformed feature chunk")
        for pos, row in enumerate(records):
            index = row["index"]
            original = expected[index]
            require(index not in measured and row["jpeg_sha256"] == original["jpeg_sha256"] == pixels[index]["sha256"]
                    and row["conv3"] == original["expected_conv3"], "Image identity, parity or uniqueness differs")
            verifier.check_pixel_counts(pixels[index], row, fixed)
            old, new = reference[pos], candidate[pos]
            verifier.verify_counts(old, row["conv3"])
            verifier.verify_counts(new, row["regional_conv3"])
            delta = row["downstream"]
            require(int(new.sum()) - int(old.sum()) ==
                    delta["full_first_event_added"] - delta["full_first_event_removed"], "First-event accounting differs")
            measured[index] = bool(np.any(old != new))
    require(set(measured) == set(expected) and chunks == {key for key in files if key.endswith(".npz")},
            "Partial shard does not cover its entire original scope")
    return save_new(RUN / "k3_shard2_preservation_review_01.json", dict(
        status="verified_partial_45_of_90_no_behavioral_score", reviewer=bind(__file__),
        observer=observer_ref, terminal=observer["terminal"], inventory=inventory_ref, cold=cold_ref, pixels=pixels_ref,
        checkpoint=bind(checkpoint), ref=REF, version=1, files=len(files), bytes=observer["bytes"],
        images=len(measured), planned_images=len(planned), changed_Conv3_images=sum(measured.values()),
        verified_indices=sorted(measured), remaining_indices=sorted(planned - set(measured)),
        by_class=dict(Counter(str(pixels[index]["label"]) for index in measured)),
        by_noise=dict(Counter(str(pixels[index]["noise_level"]) for index in measured)),
        runtime_gpu_devices=report["gpu_devices"], worker_wall_seconds=report["wall_seconds"],
        human_outcomes_read=False, new_native_paths=0, fit_accepted=False, recorded_at=verifier.now(),
        process_seconds=process_time()-start, wall_seconds=perf_counter()-wall))


if __name__ == "__main__":
    print(verify())
