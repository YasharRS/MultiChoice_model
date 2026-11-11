"""Decode the frozen K3 t11 source_0 held archive after its TRAIN release."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import time

import numpy as np

from tools import audit_goal37_k3_competition_history as rule
from tools import audit_goal37_k3_readout_bounds as archive
from tools import extract_goal37_k3_competition_endpoints as endpoints


LOCK_SCHEMA = "goal37_k3_competition_history_held_lock_v1"
DATA_PHASE = "six_intrinsic_full_noisy_native_objective_R1"


def load_release(path, digest):
    binding = archive.bind(path)
    archive.need(Path(binding["path"]).is_relative_to(archive.WORK.resolve()) and binding["sha256"] == digest,
                 "Use the prospective held lock with its exact SHA256")
    lock = archive.read(path)
    archive.need(lock["schema"] == LOCK_SCHEMA and lock["status"] == "locked_before_held"
                 and lock["passed"] is True and lock["held_human_outcomes_read"] is False
                 and lock["held_extractor_source"] == archive.bind(__file__)
                 and lock["rule_source"] == archive.bind(rule.__file__), "Frozen held release or source changed")
    seal_path = archive.checked(lock["seal"])
    archive.need(seal_path == endpoints.SEAL.resolve(), "Use the verified K3 review seal")
    seal = archive.read(seal_path)
    archive.need(seal["source"] == lock["rule_source"] and seal["exact_full_R0_availability"] == lock["availability"]
                 and seal["verified_ownTRAIN_paths"] == 420 and seal["held_human_outcomes_read"] is False
                 and seal["nominal_controls_eligible"] is True and all(seal["choice_guards"].values()),
                 "The independently qualified K3 TRAIN rule is required")
    trained = archive.read(archive.checked(lock["ownTRAIN_result"]))
    archive.need(trained["status"] == "verified_ownTRAIN_matched_observer"
                 and trained["eligible_for_conditional_held_lock"] is True
                 and trained["held_human_outcomes_read"] is False and trained["native_paths_per_arm"] == 420
                 and trained["ownTRAIN_observations"] == 8400 and trained["native_controls_eligible"] is True
                 and math.isfinite(trained["candidate_objective"]) and math.isfinite(trained["reference_objective"])
                 and trained["candidate_objective"] < trained["reference_objective"], "TRAIN transfer gate did not pass")
    fitted_plan = archive.read(archive.checked(trained["registration"]))
    extracted = archive.read(archive.checked(fitted_plan["endpoints_extraction"]))
    archive.need(fitted_plan["candidate_readout"] == extracted["seal"] == lock["seal"]
                 and extracted["source"] == archive.bind(endpoints.__file__)
                 and extracted["status"] == "verified_ownTRAIN_endpoints" and extracted["native_paths"] == 420
                 and extracted["availability"] == lock["availability"]
                 and extracted["original_full_endpoints"] == lock["original_full_endpoints"],
                 "TRAIN result is bound to a different readout or original archive")
    availability = archive.read(archive.checked(lock["availability"]))
    archive.need(availability["status"] == "verified_full_noisy_R0_including_source_0_held"
                 and availability["held_human_outcomes_accessed"] is False
                 and availability["held_behavioral_scoring_performed"] is False
                 and availability["endpoint"] == lock["original_full_endpoints"]
                 and availability["ownTRAIN_signature"] == trained["original_train_signature"]
                 and availability["task"] == "3class" and availability["context"] == "source_0"
                 and availability["exact_version"] == 1 and availability["exact_seed"] == 2026110201
                 and availability["native_repeats_per_image"] == 1 and availability["full_noisy_images"] == 540
                 and availability["held_images"] == 120 and availability["held_sources"] == 24,
                 "The exact 120-path native availability proof is required")
    return binding, lock, availability


def planned_paths(availability):
    protocol = archive.read(archive.checked(availability["protocol"]))["tasks"]["3class"]
    fold = protocol["folds"]["source"][0]
    held = set(fold["validation_ids"])
    archive.need(tuple(protocol["classes"]) == archive.CLASSES and fold["fold"] == 0
                 and fold["train_signature"] == availability["ownTRAIN_signature"]
                 and len(held) == 24 and held.isdisjoint(fold["train_ids"]), "Original source_0 held split changed")
    manifest = archive.read(archive.checked(availability["jobs_manifest"]))
    job, = (j for j in manifest["jobs"] if j["kernel_slug"] == availability["exact_ref"])
    archive.need(job["expected_version_number"] == availability["exact_version"] and job["native_seed"] == availability["exact_seed"]
                 and job["decision_readout"] == archive.POLICY
                 and job["native_plan"]["candidates"] == [availability["exact_setting"]], "Archived exact t11 manifest changed")
    paths = {}
    for batch in job["native_plan"]["batches"]:
        if batch["phase"] != DATA_PHASE:
            continue
        archive.need(batch["setting"] == availability["exact_setting"] and len(batch["items"]) == 20,
                     "Archived image batch differs")
        for slot, item in enumerate(batch["items"]):
            if item is None or item["source_id"] not in held:
                continue
            index = item["index"]
            archive.need(index not in paths and item["split"] == "test_noisy" and item["expected_slot"] == slot
                         and item["repeat"] == 0, "A held native identity was duplicated or moved")
            paths[index] = (batch["index"], slot, item)
    items = [item for _, _, item in paths.values()]
    source_noise = {(item["source_id"], item["noise_level"]) for item in items}
    groups = Counter((item["noise_level"], item["label"]) for item in items)
    archive.need(len(items) == 120 and source_noise == {(source, noise) for source in held for noise in archive.NOISES}
                 and groups == dict.fromkeys(archive.GROUPS, 8), "Expected eight held images in each of the original 15 cells")
    return paths


def raw_files(availability):
    inventory = archive.read(archive.checked(availability["inventory"]))
    archive.need(inventory["ref"] == availability["exact_ref"] and inventory["backup_complete"]
                 and inventory["version_number"] == availability["exact_version"], "Archived output inventory changed")
    folder = Path(inventory["local_directory"]).resolve(strict=True)
    rows = {r["name"]: r for r in inventory["files"] if r["backup_status"] == "verified"}
    proofs = {r["batch"]: r for r in availability["raw_activity_batches"]}

    def get(batch, count):
        proof = proofs[batch]
        archive.need(proof["held_paths"] == count, "Exact raw held path count per batch changed")
        files = {}
        for name in ("batch.json", "activity.npz", "selected_readout.npz"):
            published = f"human_outputs/batches/batch_{batch:04d}/{name}"
            item = rows[published]
            binding = archive.bind(item["local_path"])
            path = Path(binding["path"])
            archive.need(path.is_relative_to(folder) and path.stat().st_size == item["size_bytes"]
                         and binding["sha256"] == item["sha256"], "Exact held archive file differs: " + published)
            if name == "activity.npz":
                archive.need(proof["published_name"] == published and proof["path"] == binding["path"]
                             and proof["sha256"] == binding["sha256"] and proof["bytes"] == item["size_bytes"],
                             "Held availability and inventory disagree")
            files[name] = binding
        return files

    return get


def run(lock_path, digest, output):
    start = time.process_time()
    output = Path(output).resolve()
    archive.need(output.is_relative_to(archive.WORK.resolve()) and output.parent.is_dir() and not output.exists(),
                 "Use a fresh held-native output directory under Goal37 work")
    lock_binding, lock, availability = load_release(lock_path, digest)
    planned = planned_paths(availability)
    original = endpoints.original_subset(archive.checked(lock["original_full_endpoints"]), set(planned))
    by_batch = defaultdict(list)
    for index, (batch, _, _) in planned.items():
        by_batch[batch].append(index)
    archive.need(len(by_batch) == availability["held_bearing_raw_batches"], "Archived held batch coverage changed")
    artifact = raw_files(availability)
    candidate, used = {}, {}
    for batch, indices in sorted(by_batch.items()):
        files = artifact(batch, len(indices))
        metadata = archive.read(Path(files["batch.json"]["path"]))
        archive.need(metadata["index"] == batch and metadata["phase"] == DATA_PHASE
                     and metadata["model_sha256"] == availability["exact_setting"]["mapping_sha256"]
                     and metadata["setting"] == availability["exact_setting"] and metadata["native_seed"] == availability["exact_seed"]
                     and metadata["decision_readout_policy"] == archive.POLICY, "Archived held physical metadata changed")
        slots = [planned[index][1] for index in indices]
        with np.load(files["activity.npz"]["path"], allow_pickle=False) as z:
            spike_counts, clock = z["pool_counts"][slots], z["time_ms"]
        with np.load(files["selected_readout.npz"]["path"], allow_pickle=False) as z:
            saved = {name: z[name][slots] for name in endpoints.SAVED_FIELDS}
        ticks = rule.RULE["stop_exclusive_tick"]
        archive.need(spike_counts.shape == (len(slots), 3, ticks) and spike_counts.dtype.kind in "iu"
                     and spike_counts.min() >= 0 and spike_counts.max() <= 240 and clock.shape == (ticks,)
                     and np.allclose(clock, np.arange(ticks) * .1, rtol=0., atol=1e-8), "Archived held geometry or clock changed")
        for position, (index, rolling) in enumerate(zip(indices, rule.rolling_spikes(spike_counts), strict=True)):
            _, slot, item = planned[index]
            row = original[index][1]
            physical = dict(ref=availability["exact_ref"], version=1, batch=batch, slot=slot, seed=availability["exact_seed"])
            archive.need(metadata["items"][slot] == item and row["physical_native_path"] == physical
                         and row["setting"] == availability["exact_setting"] and row["native_seed"] == physical["seed"]
                         and row["slot"] == slot and row["task"] == "3class" and row["readout_rule"] == archive.POLICY["rule"]
                         and all(row[key] == item[key] for key in ("index", "source_id", "label", "noise_level", "repeat", "expected_slot")),
                         "Archived held image, slot, seed or model identity changed")
            old_tick, old_choice = rule.original_readout(rolling)
            state = endpoints.endpoint(rolling, clock, old_tick, old_choice)
            endpoints.check_original(row, {k: saved[k][position] for k in endpoints.SAVED_FIELDS}, clock, old_tick, old_choice, state)
            tick, choice, _ = rule.readout(rolling)
            archive.need(tick < 0 or old_tick >= 0 and tick >= old_tick, "Added causal gate advanced or invented a decision")
            state = endpoints.endpoint(rolling, clock, tick, choice)
            candidate[index] = dict(row, choice=choice, tie=False, timeout=choice < 0, L_s=state["L_s"], gap_hz=state["gap_hz"],
                                    readout_rule=endpoints.CANDIDATE_RULE, base_readout_rule=row["readout_rule"],
                                    readout_variant=endpoints.READOUT_VARIANT)
        used.update({f"batch_{batch:04d}/{name}": value for name, value in files.items()})
    archive.need(set(candidate) == set(original) and len(used) == 3 * len(by_batch), "Incomplete held output bank")

    output.mkdir()
    original_path, candidate_path = output / "reference_endpoints.jsonl", output / "candidate_endpoints.jsonl"
    with original_path.open("xb") as stream:
        for line, _ in original.values():
            stream.write(line)
    with candidate_path.open("x", encoding="utf-8", newline="\n") as stream:
        for index in original:
            stream.write(json.dumps(candidate[index], allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n")
    counts = {name: dict(Counter(row["choice"] for row in rows)) for name, rows in (
        ("reference", (row for _, row in original.values())), ("candidate", candidate.values()))}
    return archive.write_new(output / "extraction.json", dict(schema="goal37_k3_competition_history_held_native_endpoints_v1",
        status="verified_held_native_endpoints", recorded_at=archive.utc_now(), lock=lock_binding, source=archive.bind(__file__),
        seal=lock["seal"], availability=lock["availability"], protocol=availability["protocol"],
        original_full_endpoints=lock["original_full_endpoints"], original_binary64_reference_verified=True,
        reference_endpoints=archive.bind(original_path), candidate_endpoints=archive.bind(candidate_path), native_paths=120,
        sources=24, noise_levels=list(archive.NOISES), native_repeats_per_image=1, choice_counts=counts, exact_input_files=used,
        candidate_readout_rule=endpoints.CANDIDATE_RULE, native_reference_and_candidate_share_trajectory=True,
        reference_byte_exact_subset=True, held_human_outcomes_read=False, raw_human_outcomes_read=False,
        new_native_paths=0, new_fits=0, actual_process_seconds=time.process_time()-start))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.lock, args.lock_sha256, args.output)))


if __name__ == "__main__":
    main()
