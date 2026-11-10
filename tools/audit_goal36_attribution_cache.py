"""Reproduce the Goal36 comparator cache audit without fitting or simulations."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path.cwd().resolve()))

from behavioral.research.column_joint import DATA_PHASE, EvidenceCapsule
from tools.vision_artifacts import _io_path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def bind(path):
    path = Path(path)
    with path.open("rb") as stream:
        return {"path": str(path.resolve()), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(spec):
    require(bind(spec["path"]) == spec, "Archive binding differs")
    return read(spec["path"])


def plan_items(job):
    candidates = {item["id"]: {} for item in job["native_plan"]["candidates"]}
    for batch in job["native_plan"]["batches"]:
        if batch["phase"] != DATA_PHASE:
            continue
        paths = candidates[batch["setting"]["id"]]
        for slot, item in enumerate(batch["items"]):
            if item is not None:
                index = item["index"]
                require(item["repeat"] == 0 and index not in paths, "Expected unique planned R0")
                paths[index] = (item, slot)
    first, *others = candidates.values()
    require(all(items == first for items in others), "Unpaired candidate plans")
    return first


def audit(repo):
    work = repo.parent / "work"
    base = work / "pooled_human_fit_20261103_v29"
    manifest = repo / "dist/kaggle_parallel_vision/column-joint-matched-20261110t123410z/jobs_manifest.json"
    jobs = {job["tasks"][0]: job for job in read(manifest)["jobs"]}
    items = {task: plan_items(job) for task, job in jobs.items()}
    k4 = jobs["4class"]
    spec = k4["evidence_capsule"]
    cap = EvidenceCapsule(Path(k4["bundle_path"]).with_suffix("") / spec["relative_directory"],
                          spec["manifest_sha256"], "4class", k4["expected_checkpoint_sha256"]["4class"])
    reference = k4["native_plan"]["reference_candidate"]
    case = reference["evidence_case"]

    old_run = work / "kaggle_parallel_vision/goal30-native-images-20261104t111745z"
    off_bank = old_run / "verified_recurrence_01/comparison.json"
    off = {row["task"]: row for row in read(off_bank)["candidates"]}
    require(all(row["readout_eligible"] is False for row in off.values()), "Expected sealed OFF35 failures")
    require(off["4class"]["candidate"]["mapping_sha256"] == reference["mapping_sha256"],
            "K4 protected mapping differs")
    require(off["4class"]["candidate"]["gain"] == reference["gain"] == 8
            and off["4class"]["candidate"]["contrast"] == reference["contrast"] == 1,
            "K4 physical reference input settings differ")
    endpoints = Path(off["4class"]["endpoint_path"])
    require(bind(endpoints)["sha256"] == off["4class"]["endpoint_sha256"], "K4 OFF endpoints changed")
    inventory_path = old_run / "artifact_inventory/wang-off-4c.json"
    inv = read(inventory_path)
    root = Path(inv["local_directory"]).resolve()
    files = {row["name"]: row for row in inv["files"]}
    paired = {}
    archives = {}
    for line in endpoints.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        index = row["index"]
        if row["repeat"] != 0 or index not in items["4class"]:
            continue
        item, slot = items["4class"][index]
        require(index not in paired and row["slot"] == slot and row["native_seed"] == k4["native_seed"]
                and all(row[key] == item[key] for key in ("source_id", "label", "noise_level", "repeat")),
                "Archived K4 native stream differs")
        name = f"human_outputs/batches/batch_{row['batch']:04d}/activity.npz"
        file = files[name]
        local = Path(file["local_path"]).resolve()
        require(local.is_relative_to(root), "Archive path escaped inventory")
        if name not in archives:
            archives[name] = bind(_io_path(local))
            require(archives[name]["sha256"] == file["sha256"], "K4 activity bytes differ")
        with np.load(_io_path(local), allow_pickle=False) as raw:
            require(float(raw["gain_hz"]) == cap.gain_hz(case, reference["gain"])
                    and np.array_equal(raw["input_evidence"][slot], cap.evidence(case, item)),
                    "K4 reference sensory evidence or gain differs")
        paired[index] = {"index": index, "slot": slot, "seed": row["native_seed"], "batch": row["batch"]}

    bounded_bank = base / "bounded_coupling_counter_01/manifest.json"
    bounded = read(bounded_bank)
    bounded_registration = load(bounded["registration"])
    k3_parent_path = Path(jobs["3class"]["bundle_path"]).with_suffix("") / "human_evidence/manifest.json"
    k3_parent = read(k3_parent_path)
    require(bind(k3_parent_path)["sha256"] == bounded_registration["capsule"]["sha256"],
            "K3 neutral frozen evidence capsule differs")
    k3_fixed = [
        row for row in bounded["entries"] if row["evidence_case"] == "source_0"
        and row["point"]["point_type"] == "exact_native_input"
    ]
    require(len(k3_fixed) == 4 and all(
        row["mapping_sha256"] == k3_parent["contexts"]["source_0"]["mapping_sha256"]
        and row["point"]["setting"]["gain"] == 16 and row["point"]["setting"]["contrast"] == .25
        and bind(row["endpoint"]["path"]) == row["endpoint"] for row in k3_fixed
    ), "Expected four archived exact K3 neutral settings")
    require(bounded["positive_scale95"] == k3_parent["contexts"]["source_0"]["positive_scale95"],
            "K3 fixed visual-TRAIN scale differs")
    require(bind(bounded["stream_template"]["path"]) == bounded["stream_template"],
            "Archived K3 CPU uniform template changed")
    paired_k3_counter = sorted(index for index, slots in zip(bounded["image_indices"], bounded["slots"])
                               if index in items["3class"] and items["3class"][index][1] == slots[0])
    old_k4_counter = base / "simple_temporal_race_initial_01/4class/manifest.json"
    counter = read(old_k4_counter)
    require(counter["mapping_sha256"] == reference["mapping_sha256"], "K4 visual counter head changed")
    k4_counter_overlap = sorted(set(counter["image_indices"]) & items["4class"].keys())
    require(all(row["setting"]["gain"] != 8 or row["setting"]["contrast"] != 1
                for row in counter["candidates"]), "K4 exact counter reference exists")
    require((len(paired), len(paired_k3_counter), len(k4_counter_overlap)) == (75, 60, 80),
            "Unexpected Goal36 cache overlap")
    return {
        "schema": "goal36_attribution_cache_overlap_v1",
        "goal36_manifest": bind(manifest),
        "old_off_bank": bind(off_bank),
        "old_off_review": bind(repo / "research/NATIVE_IMAGE_RESULT_REVIEW_20261104_v30.json"),
        "k4_reference_off": {"inventory": bind(inventory_path), "endpoints": bind(endpoints),
                             "matched_gain": 8, "matched_contrast": 1, "matched_r0_paths": list(paired.values()),
                             "hashed_activity_archives": archives, "missing_pilot_paths": 125,
                             "changed_input_candidate_paths_reusable": 0, "old_OFF35_eligible": False},
        "k3_off": {"old_head": off["3class"]["candidate"]["mapping_sha256"],
                   "current_t11_head": k3_fixed[0]["mapping_sha256"],
                   "overlapping_stimuli": len(set(off["3class"]["image_indices"]) & items["3class"].keys()),
                   "reusable_exact_paths": 0},
        "k3_neutral_counter": {"archive": bind(bounded_bank), "settings": k3_fixed,
                               "paired_r0_indices": paired_k3_counter, "missing_pilot_paths": 90,
                               "uniform_template": bounded["stream_template"]},
        "k4_counter": {"archive": bind(old_k4_counter), "overlapping_stimuli": len(k4_counter_overlap),
                       "exact_reference_settings": 0},
        "scope": "R0 source_0 TRAIN pilot overlap only. Old OFF35 failed nominal weak-drive controls. "
                 "Partial physical reuse establishes no behavioral advantage or recurrence necessity.",
        "next": "Qualify a prospectively specified label-free operating point on nominal controls. "
                "K3 OFF requires exact synaptic-precision circuit, binary E/I deletion and ON replay. "
                "Bind same transformed evidence, gain, support and matched observer freedom for all comparators.",
        "human_outcome_files_read": False,
        "new_fits": 0,
        "new_native_paths": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    proof = audit(Path.cwd().resolve())
    proof["reproducer"] = bind(__file__)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(proof, stream, indent=2)
        stream.write("\n")
    print(json.dumps(bind(args.output)))
