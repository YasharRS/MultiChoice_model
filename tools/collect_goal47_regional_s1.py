"""Independently verify and consolidate Goal 47 paired Conv3 extraction shards."""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path

import numpy as np

from tools import build_goal47_regional_s1 as build
from tools.compare_goal38_sensory_reporting import save_new
from tools.goal46_conv3_spatial_worker import array_identity
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.score_goal46_conv3_spatial import check_published, hash_file
from tools.validate_goal38_reporting_folds import checked, require


TAIL = (30, 400, 9)
ZERO = np.zeros(TAIL, dtype=np.uint16)
ARRAYS = ("reference_coarse", "regional_coarse")
CHANGES = ("final_raw_changes", "final_threshold_changes", "full_first_event_removed", "full_first_event_added")


def verify_counts(counts, receipt):
    require(counts.shape == TAIL and counts.dtype == np.uint8 and counts.sum(axis=0).max() <= 25,
            "Expected nonrepeated Conv3 counts for 3x3 tiles of 25 neurons")
    actual = dict(regional_sum=array_identity(counts.reshape(30, 400, 3, 3)),
                  global_sum=array_identity(counts.sum(axis=-1, dtype=np.uint16)))
    require(receipt == actual, "Published counts differ from physical per-image hash")


def collect(task, manifest, state, root, panel, cold):
    jobs = [job for job in manifest["jobs"] if job["tasks"] == [task]]
    require(len(jobs) == 2 and len({job["account"] for job in jobs}) == 2, "Unexpected two-shard scope")
    selected = panel["tasks"][task]
    expected = sorted(set(selected["screen_indices"]) | set(selected["confirm_indices"]))
    lookup = {index: pos for pos, index in enumerate(expected)}
    arrays = {name: np.empty((len(expected), *TAIL), dtype=np.uint16) for name in ARRAYS}
    found, receipts, changed, movements, diagnostics = set(), [], 0, [], []
    for job in jobs:
        paths, report, fixture, inventory = check_published(job, state, root)
        blank_receipts = report["blank_checks"]
        zero_identity = array_identity(ZERO.astype(np.uint8).reshape(30, 400, 3, 3))
        require(report["schema"] == "goal47_regional_s1_extraction_v1"
                and report["encoder_sha256"] == cold["sources"]["encoder"]["sha256"] == build.ENCODER_SHA
                and report["s1_support_and_bin_budgets_preserved"] and report["downstream_Conv3_is_measured"]
                and len(blank_receipts) == len(report["gpu_devices"])
                and sorted(row["device"] for row in blank_receipts) == list(range(len(report["gpu_devices"])))
                and all(row["reference"] == row["regional"] == zero_identity for row in blank_receipts),
                "Incomplete regional extraction, final support, or blank proof")
        rows_by_index = {row["index"]: row for row in fixture["rows"]}
        seen, chunks = set(), set()
        for chunk in report["published_chunks"]:
            name = build.OUTPUT + "/" + chunk["file"]
            path = paths[name]
            require(name not in chunks and hash_file(path) == chunk["sha256"], "Output chunk hash differs")
            chunks.add(name)
            with np.load(path, allow_pickle=False) as bank:
                require(set(bank.files) == {"index", *ARRAYS}, "Unexpected chunk arrays")
                ids = bank["index"]
                require(ids.dtype == np.int64 and ids.ndim == 1 and len(ids) == len(chunk["rows"])
                        and len(np.unique(ids)) == len(ids), "Chunk identity array differs")
                np.testing.assert_array_equal(ids, [r["index"] for r in chunk["rows"]])
                values = {key: bank[key] for key in ARRAYS}
            require(all(value.shape == (len(ids), *TAIL) for value in values.values())
                    and set(ids) <= rows_by_index.keys() and set(ids) <= lookup.keys()
                    and not found.intersection(ids), "Missing, duplicate, or out-of-scope chunk rows")
            for pos, row in enumerate(chunk["rows"]):
                index = row["index"]
                old = rows_by_index[index]
                require(row["jpeg_sha256"] == old["jpeg_sha256"] and row["conv3"] == old["expected_conv3"]
                        and type(row["moved_s1_events"]) is int and row["moved_s1_events"] >= 0,
                        "Pinned original JPEG or original Conv3 proof differs")
                ref, alt = (values[key][pos] for key in ARRAYS)
                verify_counts(ref, old["expected_conv3"])
                verify_counts(alt, row["regional_conv3"])
                delta = row["downstream"]
                require(set(delta) == {*CHANGES, "final_raw_max_abs"}
                        and all(type(delta[key]) is int and 0 <= delta[key] <= 90000 for key in CHANGES)
                        and isfinite(delta["final_raw_max_abs"]) and delta["final_raw_max_abs"] >= 0
                        and bool(delta["final_raw_changes"]) == bool(delta["final_raw_max_abs"])
                        and delta["final_threshold_changes"] <= delta["final_raw_changes"]
                        and int(alt.sum()) - int(ref.sum()) == delta["full_first_event_added"] - delta["full_first_event_removed"],
                        "Downstream event-support diagnostic is inconsistent with paired counts")
                diagnostics.append(delta)
                for key in ARRAYS:
                    arrays[key][lookup[index]] = values[key][pos]
                changed += int(not np.array_equal(ref, alt))
                movements.append(row["moved_s1_events"])
            seen.update(int(i) for i in ids)
            found.update(seen)
        require(seen == set(rows_by_index)
                and chunks == {name for name in paths if name.startswith(build.OUTPUT + "/") and name.endswith(".npz")},
                "Shard rows or backed-up array inventory are incomplete")
        inv = read(checked(inventory))
        receipts.append(dict(inventory=inventory, ref=job["kernel_slug"], version=1, images=len(seen),
                             gpu_devices=report["gpu_devices"], worker_wall_seconds=report["wall_seconds"],
                             reported_files=len(paths), blank_checks=len(blank_receipts),
                             logs={key: inv.get(key) for key in ("log_backup", "live_log_backup")}))
    require(found == set(expected) and len(movements) == len(expected), "Panel coverage is incomplete")
    output = Path(cold["registration"]["path"]).parent
    features = output / f"features_{task}.npz"
    with features.open("xb") as stream:
        np.savez_compressed(stream, index=np.array(expected, dtype=np.int64), **arrays,
                            blank_reference_coarse=ZERO, blank_regional_coarse=ZERO)
    return save_new(output / f"features_{task}.json", dict(schema="goal47_verified_regional_s1_features_v1",
        status="verified", task=task, panel=cold["registration"], features=bind(features), jobs=cold["jobs"],
        encoder=cold["sources"]["encoder"], images=len(expected), screen_images=len(selected["screen_indices"]),
        confirm_images=len(selected["confirm_indices"]), changed_conv3_images=changed,
        s1_moved_event_count=dict(total=sum(movements), minimum=min(movements), maximum=max(movements)),
        exact_original_jpeg_and_regional_counts=True, s1_support_and_bin_budgets_preserved=True,
        weights_unchanged=True, downstream_Conv3={key: dict(
            changed_images=sum(bool(d[key]) for d in diagnostics), maximum=max(d[key] for d in diagnostics),
            total=sum(d[key] for d in diagnostics)) for key in (*CHANGES, "final_raw_max_abs")},
        first_events_only=True, verified_blank_zero=True, bin_count=30, geometry=[400, 3, 3],
        device_shards=receipts, human_data_uploaded=False, held_outcomes_read=False, recorded_at=now()))


def run(state_path, task):
    root = state_path.parent
    cold = read(root / "cold_preflight.json")
    panel = read(checked(cold["registration"]))
    manifest = read(checked(cold["jobs"]))
    state = read(state_path)
    require(cold["schema"] == "goal47_regional_s1_preflight_v1"
            and manifest["stage"] == build.STAGE and state["run_id"] == manifest["run_id"] == root.name
            and manifest["registration"] == cold["registration"] and not manifest["raw_human_upload"],
            "Require exact submitted Goal 47 extraction")
    return collect(task, manifest, state, root, panel, cold)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--task", required=True, choices=("3class", "4class"))
    args = parser.parse_args()
    print(run(args.state.resolve(), args.task))
