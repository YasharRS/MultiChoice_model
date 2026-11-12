"""Compare the locked synthetic weak pair with the exact W0 sensory inputs."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from bridge import frozen_case_capsule
from decision import inputs
from tools import goal39_k4_archive
from tools.goal39_k4_archive import (
    CHECKPOINT_SHA256, CLASSES, GAIN, LEVELS, MAPPING_SHA256, PROTOCOL_SHA256,
    SCALE95, SEED, TASK, TRAIN_SIGNATURE, WORK, bound, digest, read, reference, require,
)


SCHEMA = "goal40_K4_reservoir_W0_input_applicability_v1"
OUT = WORK / "pooled_human_fit_20261112_v40"
PAST = WORK / "kaggle_parallel_vision/goal40-k4-reciprocal-nmda-20261112t024136z"
FILES = {
    "preparation": (PAST / "preparation.json", "3d6684a0a374179f86d560a15d89f4d88f08f697c7bb60ac5ae703f32c502ca8"),
    "cold_preflight": (PAST / "cold_source_preflight.json", "37c74ae50e307a55dd6af29c7fb6757fd5d8c10743910e58973dcdcd7474fc23"),
    "paired_manifest": (PAST / "paired_inputs/manifest.json", "dff332844aefdbe7ee41bcde9630146c21b04d21477f94e225b57de85b3f2e1e"),
    "visual_inspection": (WORK / "pooled_human_fit_20261111_v37/K4_dual_input_inspection_01.json",
                          "2190149ca805dbb2958f77b649f0c3c1b355093f41405498aead7a19695e00f8"),
    "operating_registration": (OUT / "k4_nmda_reservoir_operating_registration_01.json",
                               "78fd1f630c5232f13577dc6bfdaab9231389d4fa3604d8bc353961cd2d0a3072"),
}
SOURCE_SHA256 = "15a2458410b5a73892a7db13346ee4684b72977a12c2d0bc9f2105d4a4a6fcd1"
PAIR_TABLE_SHA256 = "2ca5c550ee1bcb8700bede5d3ab9b38f91dc03645bdb2d0a01d0fd2b6ad0ab9a"
PAIR = (2, 3)
WINDOW_TICKS = (500, 10500)
DT_MS = .1
STRONGER_HZ = 44.
COMPANION_HZ = 40.
DISTRACTOR_HZ = 38.
GAP_HZ = STRONGER_HZ - COMPANION_HZ
QUANTILES = (0., .1, .5, .9, 1.)


def write_new(path, value):
    path = Path(path).resolve()
    require(path.parent == OUT.resolve(), "Use a new file in the Goal40 work directory")
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return reference(path)


def source_refs():
    return [reference(Path(path)) for path in (__file__, frozen_case_capsule.__file__, inputs.__file__,
                                          goal39_k4_archive.__file__)]


def register(path):
    archive = {key: reference(location) for key, (location, _) in FILES.items()}
    require(all(archive[key]["sha256"] == sha for key, (_, sha) in FILES.items()),
            "An exact protected input registration changed")
    return write_new(path, dict(
        schema=SCHEMA, status="locked_before_preserved_summary", sources=source_refs(), input_refs=archive,
        scope="Original source_0 ownTRAIN stimulus metadata and W0 sensory inputs only.",
        prior_look="A read-only exploratory console check established the possible range mismatch before this preserved analysis.",
        target_cells="All five noises for cup and pear, with car and cow as visual comparators.",
        physical_comparison="Use exact tick widths on 50–1050 ms, mean physical Hz per image, "
                            "time-weighted rank and overlap of the cup/pear input rates, and the locked synthetic weak schedule.",
        pair_gap_hz=GAP_HZ, weak_rate_range_hz=[DISTRACTOR_HZ, STRONGER_HZ], quantiles=list(QUANTILES),
        human_outcomes_opened=False, native_outcomes_opened=False, native_output_files_opened=False,
        new_simulations=0, new_human_fits=0, no_model_selection=True,
        recorded_at=datetime.now(timezone.utc).isoformat(),
    ))


def verify_weak_schedule(record):
    config = record["config"]
    labels = record["preferred_slots"]["weak_pair"]
    require((config["n_choices"], config["batch_size"], config["seed"], config["dt_ms"]) == (4, 20, SEED, DT_MS)
            and (config["duration_ms"], config["stim_on_ms"], config["stim_off_ms"]) == (3000., 50., 1050.)
            and record["pair"] == list(PAIR) and labels == [-1, 2, 3, 2, 3] * 4,
            "The registered weak-pair schedule changed")
    levels = np.tile([DISTRACTOR_HZ, DISTRACTOR_HZ, 42., 42.], (20, 1))
    for slot, label in enumerate(labels):
        if label >= 0:
            levels[slot, label], levels[slot, 5 - label] = STRONGER_HZ, COMPANION_HZ
    schedule = np.zeros((30000, 20, 4), dtype=np.float64)
    schedule[slice(*WINDOW_TICKS)] = levels
    rate_schedule = inputs.RateSchedule(schedule, DT_MS)
    require(np.all(levels.sum(1) == 160.) and rate_schedule.sha256 == record["schedule_sha256"]["weak_pair"],
            "The registered weak-pair rates did not reproduce exactly")
    return dict(schedule_sha256=rate_schedule.sha256, nominal_total_hz=160., absolute_pair_gap_hz=GAP_HZ,
                pair_fraction_of_total=84. / 160., preferred_rates_hz=levels[1].tolist(),
                equal_pair_rates_hz=levels[0].tolist(), sensory_window_ms=[50., 1050.])


def frozen_inputs(inspection, protocol):
    features = inspection["features"]
    fold = protocol["tasks"][TASK]["folds"]["source"][0]
    samples = features["samples"]
    train_sources = set(fold["train_ids"])
    indices = sorted(i for i, row in enumerate(samples) if row["source_id"] in train_sources)
    require(inspection["status"] == "verified_inputs_no_fit" and inspection["task"] == TASK
            and fold["train_signature"] == TRAIN_SIGNATURE and len(train_sources) == 112 and len(indices) == 560
            and len(samples) == 720 and not train_sources & set(fold["validation_ids"])
            and tuple(features["classes"]) == CLASSES and features["native_gain"] == GAIN
            and features["baseline_scale95"] == SCALE95 and features["original_visual_evidence_reproduced"] is True
            and features["original_clean_scale_reproduced"] is True,
            "Original W0 visual provenance or source_0 partition changed")
    manifest_ref = features["fixed_basis_manifest"]
    path = bound(manifest_ref, "8886b21926b73ea1868c22f4dfdcc9501a3025f82f243f1f204bd6f26e2705e6")
    capsule = frozen_case_capsule.FrozenCaseEvidenceCapsule(path.parent, manifest_ref["sha256"], TASK, CHECKPOINT_SHA256)
    case = capsule.cases["causal-kernel"]
    fields = ("source_id", "label", "noise_level")
    require(capsule.manifest["identity"] == features["case_identity"]
            and case["mapping_sha256"] == MAPPING_SHA256 and case["positive_scale95"] == SCALE95
            and capsule.bound(case["mapping_relative_path"], MAPPING_SHA256)
            == bound(features["fixed_visual_mapping"], MAPPING_SHA256)
            and [{key: row[key] for key in fields} for row in capsule.samples["test_noisy"]] == samples,
            "The exact W0 frozen capsule, original mapping or stimulus order changed")
    ticks = np.rint(np.linspace(*WINDOW_TICKS, 31)).astype(int)
    np.testing.assert_array_equal(features["lengths_s"], np.diff(ticks * DT_MS) / 1000.)
    return capsule.arrays["causal-kernel"]["test_noisy"], capsule.gain_hz("causal-kernel", GAIN), samples, indices, ticks


def verified_pairs(preparation, cold, manifest, frozen, gain, samples, indices):
    require(cold["status"] == "verified_offline_before_submission" and cold["exact_original_schedules"] is True
            and cold["source_target_rows_included"] is False and cold["paired_ownTRAIN_paths"] == 1680
            and cold["source"] == preparation["source"] and cold["jobs_manifest"] == preparation["jobs_manifest"]
            and manifest["task"] == TASK and manifest["checkpoint_sha256"] == CHECKPOINT_SHA256
            and manifest["mapping_sha256"] == MAPPING_SHA256 and manifest["gain_hz"] == gain == 283.06957658674565,
            "Exact archived W0 schedule or physical gain required")
    table = read(bound(preparation["local_pair_map"], PAIR_TABLE_SHA256))
    jobs = read(bound(preparation["jobs_manifest"]))["jobs"]
    require(table["task"] == TASK and table["context"] == "source_0"
            and len(table["pairs"]) == 1680 and len(jobs) == 3
            and set(manifest["shards"]) == {"0", "1", "2"}, "Invalid source_0 path map")
    references = []
    used_slots = {i: set() for i in indices}
    first = None
    with ZipFile(bound(preparation["source"], SOURCE_SHA256)) as archive:
        packed = json.loads(archive.read("source_manifest.json"))
        require(set(archive.namelist()) == set(packed["files"]) | {"source_manifest.json"}
                and len(archive.namelist()) == len(packed["files"]) + 1
                and packed["contains_human_data"] is False and packed["human_outcomes_included"] is False
                and packed["human_response_targets_included"] is False
                and archive.read("paired_inputs/manifest.json") == FILES["paired_manifest"][0].read_bytes(),
                "The original portable capsule or data scope changed")
        for job in sorted(jobs, key=lambda row: row["native_plan"]["repeat"]):
            plan = job["native_plan"]
            repeat = plan["repeat"]
            shard = manifest["shards"][str(repeat)]
            rows = sorted((row for row in table["pairs"] if row["repeat"] == repeat), key=lambda row: row["index"])
            require([row["index"] for row in rows] == indices and plan["neural_seed"] == SEED
                    and plan["plan_sha256"] == shard["plan_sha256"]
                    and len(plan["batches"]) >= 28 and shard["file"] == f"repeat_{repeat}.npz",
                    "Expected each original ownTRAIN image once in each archived physical repeat")
            path = PAST / "paired_inputs" / shard["file"]
            member = "paired_inputs/" + shard["file"]
            raw = archive.read(member)
            require(sha256(raw).hexdigest() == packed["files"][member] == shard["sha256"] == digest(path),
                    "Archived paired inputs or their local mirror changed")
            with np.load(BytesIO(raw), allow_pickle=False) as saved:
                require(saved.files == ["input_evidence"], "Outcomes cannot enter this sensory-only audit")
                tensor = saved["input_evidence"]
            require(tensor.shape == (len(plan["batches"]), 20, 30, 4) and tensor.dtype == np.float64
                    and np.isfinite(tensor).all() and np.all(tensor >= 0.), "Invalid archived sensory tensor")
            by_image = []
            for row in rows:
                i = row["index"]
                physical, baseline = row["candidate"], row["baseline"]
                batch, slot = physical["batch"], physical["slot"]
                item = plan["batches"][batch]["items"][slot]
                require(0 < batch < len(plan["batches"]) and 0 <= slot < 20 and slot not in used_slots[i]
                        and row["repeat"] == item["repeat"] == repeat and i == item["index"]
                        and item["expected_slot"] == baseline["slot"] == slot and physical["seed"] == baseline["seed"] == SEED
                        and baseline["version"] == 1
                        and all(row[key] == samples[i][key] for key in ("source_id", "label", "noise_level")),
                        "Archived stimulus or original stream does not match its exact slot")
                used_slots[i].add(slot)
                by_image.append(tensor[batch, slot])
            by_image = np.stack(by_image)
            np.testing.assert_array_equal(by_image, frozen[indices])
            if first is None:
                first = by_image
            references.append(dict(repeat=repeat, source_member=member, mirror=reference(path), images=len(rows),
                                   exact_match_to_frozen_visual_capsule=True))
    require(len(references) == 3 and {len(value) for value in used_slots.values()} == {3},
            "Three archived slot placements per original image are required")
    return first * gain, references


def cell_summary(hz, label, weights):
    means = np.einsum("nbk,b->nk", hz, weights)
    totals = hz.sum(2)
    pair_min = hz[:, :, 2:].min(2)
    pair_max = hz[:, :, 2:].max(2)
    other_max = hz[:, :, :2].max(2)
    active = totals > 0.
    both_ahead = pair_min > other_max
    close = np.abs(hz[:, :, 2] - hz[:, :, 3]) <= GAP_HZ
    weak_rates = (hz.min(2) >= DISTRACTOR_HZ) & (hz.max(2) <= STRONGER_HZ)

    def time_fraction(mask):
        return float(weights @ mask.mean(0))

    def quantiles(values):
        return np.quantile(values, QUANTILES, axis=0).tolist()

    mean_totals = means.sum(1)
    require(np.all(mean_totals > 0.), "W0 images with zero total input need separate accounting")
    result = dict(
        images=len(hz), image_mean_hz_by_class_quantiles=quantiles(means),
        image_mean_total_hz_quantiles=quantiles(mean_totals),
        image_mean_cup_minus_pear_hz_quantiles=quantiles(means[:, 2] - means[:, 3]),
        image_mean_pair_fraction_quantiles=quantiles(means[:, 2:].sum(1) / mean_totals),
        image_mean_both_pair_pools_ahead_of_distractors_fraction=float(
            (means[:, 2:].min(1) > means[:, :2].max(1)).mean()),
        temporal_active_fraction=time_fraction(active),
        temporal_either_pair_pool_above_distractors_fraction=time_fraction(pair_max > other_max),
        temporal_both_pair_pools_ahead_of_distractors_fraction=time_fraction(both_ahead),
        temporal_pair_gap_within_weak_hz_fraction_given_active=time_fraction(close & active) / time_fraction(active),
        temporal_both_pair_pools_ahead_and_gap_within_weak_hz_fraction=time_fraction(both_ahead & close),
        temporal_all_pools_in_synthetic_weak_hz_range_fraction=time_fraction(weak_rates),
    )
    if label in PAIR:
        rival = 5 - label
        result.update(correct_pool=CLASSES[label], focal_rival_pool=CLASSES[rival],
                      image_mean_correct_minus_rival_hz_quantiles=quantiles(means[:, label] - means[:, rival]))
    return result


def run(registration, expected, output):
    lock_ref = reference(registration)
    lock = read(bound(lock_ref, expected))
    require(lock["schema"] == SCHEMA and lock["status"] == "locked_before_preserved_summary"
            and lock["sources"] == source_refs() and lock["pair_gap_hz"] == GAP_HZ
            and lock["quantiles"] == list(QUANTILES), "Exact saved analysis registration and code required")
    artifacts = {key: read(bound(lock["input_refs"][key], sha)) for key, (_, sha) in FILES.items()}
    prep, cold = artifacts["preparation"], artifacts["cold_preflight"]
    inspection = artifacts["visual_inspection"]
    require(inspection["protocol"] == prep["original_protocol"], "Two archives use different fold protocols")
    protocol = read(bound(prep["original_protocol"], PROTOCOL_SHA256))
    synthetic = verify_weak_schedule(artifacts["operating_registration"])
    frozen, gain, samples, indices, ticks = frozen_inputs(inspection, protocol)
    rates, mirrors = verified_pairs(prep, cold, artifacts["paired_manifest"], frozen, gain, samples, indices)
    identity = [(samples[i]["label"], samples[i]["noise_level"]) for i in indices]
    require(Counter(identity) == {(i, noise): 28 for i in range(4) for noise in LEVELS},
            "The original ownTRAIN class/noise cells changed")
    width = np.diff(ticks)
    weights = width / width.sum()
    cells = []
    for label, name in enumerate(CLASSES):
        for noise in LEVELS:
            take = [cell == (label, noise) for cell in identity]
            cells.append(dict(stimulus_class=name, gray_pixel_noise=noise,
                              **cell_summary(rates[take], label, weights)))
    return write_new(output, dict(
        schema=SCHEMA, status="verified_W0_sensory_input_applicability_only", registration=lock_ref,
        exact_original_source_0=dict(train_signature=TRAIN_SIGNATURE, sources=112, images=len(indices),
                                     verified_transport_slots=1680, unique_input_schedules_counted=len(indices)),
        class_order=list(CLASSES), quantiles=list(QUANTILES), rate_units="Hz per sensory source cell",
        native_gain=GAIN, training_scale95=SCALE95, effective_gain_hz=gain, dt_ms=DT_MS,
        sensory_bin_boundaries_ticks=ticks.tolist(), original_frozen_visual_capsule=inspection["features"]["fixed_basis_manifest"],
        original_checkpoint_sha256=CHECKPOINT_SHA256, original_mapping_sha256=MAPPING_SHA256,
        original_pair_table=prep["local_pair_map"], original_source_archive=prep["source"],
        original_paired_shards=mirrors, synthetic_weak_pair=synthetic, cells=cells,
        human_outcomes_opened=False, native_outcomes_opened=False, native_output_files_opened=False,
        new_simulations=0, new_human_fits=0, no_physical_response_claimed=True, model_promoted=False,
        recorded_at=datetime.now(timezone.utc).isoformat(),
    ))


def main():
    parser = ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    registration = subcommands.add_parser("register")
    registration.add_argument("--output", type=Path, required=True)
    replay = subcommands.add_parser("run")
    replay.add_argument("--registration", type=Path, required=True)
    replay.add_argument("--sha256", required=True)
    replay.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = register(args.output) if args.action == "register" else run(args.registration, args.sha256, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

