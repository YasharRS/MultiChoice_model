"""Extract matched neural endpoints for the sealed K3 source_0 TRAIN readout."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import time

import numpy as np

from tools import audit_goal37_k3_competition_history as rule
from tools import audit_goal37_k3_readout_bounds as archive


SEAL = archive.ROOT / "research" / "GOAL37_K3_COMPETITION_HISTORY_REVIEW_20261111.json"
CANDIDATE_RULE = "gated_sustained_same_winner_with_causal_leader_history"
READOUT_VARIANT = "fixed_competition_history_150ms_2of3_v1"
INDEX = re.compile(rb'"index"\s*:\s*(\d+)')
REPEAT = re.compile(rb'"repeat"\s*:\s*(\d+)')
SAVED_FIELDS = ("choice", "tie", "timeout", "crossing_time_ms", "neural_latency_ms",
                "winner_rate_hz", "runner_up_rate_hz", "confidence_rate_gap_hz")


def exact_float(a, b):
    return float(a).hex() == float(b).hex()


def original_subset(path, owntrain):
    """Keep original row bytes and decode only matching R0 TRAIN rows."""
    selected = {}
    with path.open("rb") as stream:
        for line in stream:
            indices, repeats = INDEX.findall(line), REPEAT.findall(line)
            archive.need(len(indices) == len(repeats) == 1, "Original endpoint key syntax differs")
            index, repeat = int(indices[0]), int(repeats[0])
            if index in owntrain and repeat == 0:
                row = json.loads(line)
                archive.need(index not in selected and row["index"] == index and row["repeat"] == repeat,
                             "Duplicate or inconsistent original TRAIN endpoint")
                selected[index] = (line, row)
    archive.need(set(selected) == owntrain, "The complete original ownTRAIN reference is required")
    return selected


def endpoint(counts, clock, tick, choice):
    if tick < 0:
        archive.need(choice == -1, "A non-decision cannot have a response class")
        return dict(L_s=None, gap_hz=None, winner_hz=None, runner_hz=None, latency_ms=None)
    ranked = np.sort(counts[:, tick])
    archive.need(counts[choice, tick] == ranked[-1] > max(ranked[-2], 240), "Decision is not a strict eligible leader")
    # Match the archived float64 readout, which converts rates separately before subtracting.
    runner_hz, winner_hz = ranked[-2:].astype(np.float64) / 12.
    latency_ms = clock[tick] - 50.
    return dict(L_s=float(latency_ms / 1000.), gap_hz=float(winner_hz - runner_hz),
                winner_hz=float(winner_hz), runner_hz=float(runner_hz), latency_ms=float(latency_ms))


def check_original(row, saved, clock, tick, choice, state):
    archive.need(row["choice"] == int(saved["choice"]) == choice and row["tie"] is False and not saved["tie"]
                 and row["timeout"] is (choice < 0) and bool(saved["timeout"]) is (choice < 0),
                 "Original choice, tie or timeout state differs")
    if choice < 0:
        archive.need(row["L_s"] is None and row["gap_hz"] is None and all(math.isnan(saved[key]) for key in SAVED_FIELDS[3:]),
                     "Archived timeout has a numerical outcome")
        return
    archive.need(exact_float(row["L_s"], state["L_s"]) and exact_float(row["gap_hz"], state["gap_hz"])
                 and exact_float(saved["crossing_time_ms"], clock[tick])
                 and exact_float(saved["neural_latency_ms"], state["latency_ms"])
                 and exact_float(saved["winner_rate_hz"], state["winner_hz"])
                 and exact_float(saved["runner_up_rate_hz"], state["runner_hz"])
                 and exact_float(saved["confidence_rate_gap_hz"], state["gap_hz"]),
                 "Original endpoint or saved raw rates differ at binary64 precision")


def run(seal_path, seal_sha256, output):
    started = time.process_time()
    seal_binding = archive.bind(seal_path)
    archive.need(seal_binding == dict(path=str(SEAL.resolve()), sha256=seal_sha256), "Use the exact current K3 review seal")
    output = Path(output).resolve()
    archive.need(output.is_relative_to(archive.WORK.resolve()) and output.parent.is_dir() and not output.exists(),
                 "Use a fresh endpoint directory under Goal37 work")
    seal = archive.read(seal_path)
    availability = archive.read(archive.checked(seal["exact_full_R0_availability"]))
    verified = archive.read(archive.checked(seal["independent_review"]))
    producer = archive.read(archive.checked(seal["producer"]))
    registered = archive.read(archive.checked(seal["registration"]))
    reachability = archive.read(archive.checked(registered["archived_oracle"]))
    original_plan = archive.read(archive.checked(registered["exact_ownTRAIN_registration"]))
    archive.need(seal["source"] == registered["source"] == producer["source"] == archive.bind(rule.__file__)
                 and producer["registration"] == verified["registration"] == seal["registration"]
                 and verified["producer_result"] == seal["producer"] and registered["diagnostic_rule"] == rule.RULE
                 and seal["verified_ownTRAIN_paths"] == verified["exact_archived_ownTRAIN_paths"] == producer["scored_images"] == 420
                 and not any(item["held_human_outcomes_read"] for item in (seal, verified, producer)), "Verified K3 scope changed")
    archive.need(availability["status"] == "verified_full_noisy_R0_including_source_0_held"
                 and availability["task"] == "3class" and availability["context"] == "source_0"
                 and availability["ownTRAIN_signature"] == original_plan["ownTRAIN_signature"]
                 and availability["ownTRAIN_images"] == 420 and availability["ownTRAIN_sources"] == 84
                 and availability["exact_version"] == 1 and availability["native_repeats_per_image"] == 1
                 and availability["endpoint"] == original_plan["native_endpoints"] == registered["native_endpoint_reference"]
                 and availability["inventory"] == original_plan["exact_job_inventory"]
                 and availability["jobs_manifest"] == registered["native_manifest"]
                 and availability["protocol"] == original_plan["protocol"]
                 and availability["held_human_outcomes_accessed"] is False, "Exact R0 availability proof changed")
    protocol = archive.read(archive.checked(availability["protocol"]))["tasks"]["3class"]["folds"]["source"][0]
    archive.need(protocol["train_signature"] == availability["ownTRAIN_signature"], "Original TRAIN split changed")
    results = {row["index"]: row for row in producer["paired_readouts"]}
    archive.need(len(results) == len(producer["paired_readouts"]) == 420, "Missing or duplicate sealed readout path")
    original = original_subset(archive.checked(availability["endpoint"]), set(results))
    archive.need({row["source_id"] for _, row in original.values()} == set(protocol["train_ids"]), "OwnTRAIN IDs differ")
    batches = defaultdict(list)
    for index, (_, row) in original.items():
        batches[row["batch"]].append(index)
    activity = {row["batch"]: row for row in availability["raw_activity_batches"]}
    archive.need(set(batches) == set(activity), "Missing exact raw archive batch")
    paths, input_files = {}, {}
    original_timeout = candidate_timeout = 0
    for batch, indices in sorted(batches.items()):
        files = {name: reachability["exact_input_artifacts"][f"human_outputs/batches/batch_{batch:04d}/{name}"]
                 for name in ("batch.json", "activity.npz", "selected_readout.npz")}
        receipt = activity[batch]
        archive.need(files["activity.npz"] == {key: receipt[key] for key in ("path", "sha256")}
                     and len(indices) == receipt["ownTRAIN_paths"], "Exact activity file or slot coverage differs")
        raw = archive.checked(files["activity.npz"])
        archive.need(raw.stat().st_size == receipt["bytes"], "Exact activity size differs")
        metadata = archive.read(archive.checked(files["batch.json"]))
        archive.need(metadata["index"] == batch and metadata["setting"] == availability["exact_setting"]
                     and metadata["model_sha256"] == original_plan["frozen_head_sha256"]
                     and metadata["decision_readout_policy"] == archive.POLICY and metadata["native_seed"] == availability["exact_seed"],
                     "Physical reference or archived readout differs")
        slots = [original[index][1]["slot"] for index in indices]
        with np.load(raw, allow_pickle=False) as z:
            counts, clock = z["pool_counts"][slots], z["time_ms"]
        with np.load(archive.checked(files["selected_readout.npz"]), allow_pickle=False) as z:
            saved = {name: z[name][slots] for name in SAVED_FIELDS}
        archive.need(counts.shape == (len(indices), 3, rule.RULE["stop_exclusive_tick"]) and counts.dtype.kind in "iu"
                     and counts.min() >= 0 and counts.max() <= 240
                     and np.allclose(clock, np.arange(len(clock)) * .1, rtol=0., atol=1e-8), "Native geometry differs")
        for position, (index, rolling) in enumerate(zip(indices, rule.rolling_spikes(counts), strict=True)):
            _, row = original[index]
            result = results[index]
            slot = slots[position]
            item = metadata["items"][slot]
            physical = dict(ref=availability["exact_ref"], version=1, batch=batch, slot=slot, seed=availability["exact_seed"])
            archive.need(row["physical_native_path"] == result["physical_path"] == physical
                         and row["setting"] == metadata["setting"] and row["native_seed"] == physical["seed"]
                         and row["expected_slot"] == slot and all(row[key] == item[key] for key in ("index", "source_id", "label", "noise_level", "repeat")),
                         "Physical stimulus or repeat identity changed")
            old_tick, old_choice = rule.original_readout(rolling)
            new_tick, new_choice, history = rule.readout(rolling)
            archive.need((old_tick, old_choice, new_tick, new_choice, history) == (
                result["original_decision_tick"], result["original_choice"], result["candidate_decision_tick"],
                result["candidate_choice"], result["leader_history_ticks"]), "Cached rule decision differs from the sealed diagnostic")
            previous = endpoint(rolling, clock, old_tick, old_choice)
            check_original(row, {name: saved[name][position] for name in SAVED_FIELDS}, clock, old_tick, old_choice, previous)
            current = endpoint(rolling, clock, new_tick, new_choice)
            archive.need(previous["latency_ms"] == result["original_neural_latency_ms"]
                         and current["latency_ms"] == result["candidate_neural_latency_ms"], "Sealed timing differs")
            original_timeout += old_choice < 0
            candidate_timeout += new_choice < 0
            paths[index] = dict(row, choice=new_choice, tie=False, timeout=new_choice < 0,
                                L_s=current["L_s"], gap_hz=current["gap_hz"], readout_rule=CANDIDATE_RULE,
                                base_readout_rule=row["readout_rule"], readout_variant=READOUT_VARIANT)
        input_files.update({f"batch_{batch:04d}/{name}": binding for name, binding in files.items()})
    archive.need(len(paths) == 420 and original_timeout == candidate_timeout == 2, "Final TRAIN coverage or timeout differs")

    output.mkdir()
    original_path, candidate_path = output / "reference_endpoints.jsonl", output / "candidate_endpoints.jsonl"
    with original_path.open("xb") as stream:
        for line, _ in original.values():
            stream.write(line)
    with candidate_path.open("x", encoding="utf-8", newline="\n") as stream:
        for index in original:
            stream.write(json.dumps(paths[index], allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n")
    counts = {name: dict(Counter(rows)) for name, rows in (
        ("reference", (row["choice"] for _, row in original.values())), ("candidate", (row["choice"] for row in paths.values())))}
    return archive.write_new(output / "extraction.json", dict(schema="goal37_k3_competition_history_ownTRAIN_endpoints_v1",
        status="verified_ownTRAIN_endpoints", recorded_at=archive.utc_now(), source=archive.bind(__file__), seal=seal_binding,
        availability=seal["exact_full_R0_availability"], producer=seal["producer"], independent_review=seal["independent_review"],
        protocol=availability["protocol"], ownTRAIN_signature=availability["ownTRAIN_signature"],
        reference_endpoints=archive.bind(original_path), candidate_endpoints=archive.bind(candidate_path),
        original_full_endpoints=availability["endpoint"], native_paths=420, ownTRAIN_sources=84, native_repeats_per_image=1,
        choice_counts=counts, exact_input_files=input_files, exact_original_numeric_pairs=418, exact_original_missing_pairs=2,
        reference_byte_exact_subset=True, candidate_readout_rule=CANDIDATE_RULE, readout_variant=READOUT_VARIANT,
        native_reference_and_candidate_share_trajectory=True,
        neural_endpoint_semantics="L_s is (original physical clock in ms minus 50 ms) / 1000. Gap is winner count / 12 "
                                  "minus runner-up count / 12, after separate float64 conversion, in Hz. Both null on timeout.",
        raw_human_outcomes_read=False, held_human_outcomes_read=False, held_native_paths_decoded=0,
        new_native_paths=0, new_fits=0, actual_process_seconds=time.process_time()-started))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seal", type=Path, default=SEAL)
    parser.add_argument("--seal-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.seal, args.seal_sha256, args.output)))


if __name__ == "__main__":
    main()
