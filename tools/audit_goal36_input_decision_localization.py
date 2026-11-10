"""Join exact Goal36 archived R0 input ranks and choices to sealed TRAIN aggregates."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path.cwd().resolve()
sys.path.insert(0, str(ROOT))
from tools.vision_artifacts import _io_path

WORK = ROOT.parent / "work/coupled_column_wang_20261106"
FOCUS = {
    "3class": ("K3 neutral center", "cow", "horse"),
    "4class": ("K4 unchanged visual reference", "cup", "cup"),
}
FIXED_S = (0.3, 0.5, 1.0)
NOISE = (0.86, 0.92)
KEYS = ("index", "source_id", "label", "noise_level")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bind(path):
    path = Path(path).resolve()
    with open(_io_path(path), "rb") as stream:
        return {"path": str(path), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def checked(binding):
    path = Path(binding["path"])
    require(bind(path) == binding, f"Input changed: {path}")
    return path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def jobs(spec):
    return {job["tasks"][0]: job for job in read(checked(spec))["jobs"]}


def support(job):
    result = {}
    for batch in job["native_plan"]["batches"]:
        if batch["phase"] != "column_joint_actual_image_R1":
            continue
        for slot, item in enumerate(batch["items"]):
            if item is None:
                continue
            key = item["index"]
            require(item["repeat"] == 0 and item["expected_slot"] == slot,
                    "Unpaired native repeat/slot")
            value = tuple(item[name] for name in KEYS) + (slot, job["native_seed"])
            require(result.setdefault(key, value) == value, "Candidates have unequal image support")
    return result


def evidence_winner(values):
    largest = values.max()
    winners = np.flatnonzero(values == largest)
    return int(winners[0]) if largest > 0 and len(winners) == 1 else -1


def audit_task(task, job, original, sealed, spec):
    selected = job["column_joint_spec"]["pilot_selection"]
    streams = support(job)
    require(selected == original["column_joint_spec"]["pilot_selection"] and streams == support(original),
            "The rebuilt Goal36 pilot differs from its archived parity proof")
    sample = {row["index"]: row for row in selected["rows"]}
    k = int(task[0])
    require(len(sample) == 50 * k and set(sample) == set(streams)
            and all(stream[-1] == spec["native_seed"] == 2026110201 for stream in streams.values()),
            "Original pilot support, repeat or physical seed differs")

    report = read(checked(sealed["report"]))
    human = {row["index"]: row for row in report["per_image"]}
    require(selected["TRAIN_signature"] == report["ownTRAIN_signature"]
            and report["mapping_sha256"] == spec["parent_mapping_sha256"]
            and report["gain_multiplier"] == spec["gain_multiplier"]
            and report["contrast"] == spec["effective_contrast"]
            and report["static_clean_visual_TRAIN_q95"] == spec["gain_multiplier"] * 40 / spec["gain_hz"]
            and report["held_outcomes_used"] is False, "Frozen input or ownTRAIN identity changed")
    _, source_name, dest_name = FOCUS[task]
    names = report["classes"]
    source, dest = names.index(source_name), names.index(dest_name)
    with np.load(checked(report["arrays"]), allow_pickle=False) as saved:
        position = {int(index): i for i, index in enumerate(saved["index"])}
        array_sources = saved["source_ids"]
        labels = saved["labels"]
        noise = saved["noise"]
        rates = saved["physical_additional_rates_Hz"]
        lengths = saved["bin_lengths_seconds"]
    require(rates.dtype == np.float64 and rates.shape == (len(position), 30, k)
            and np.isfinite(rates).all() and (rates >= 0).all()
            and len(lengths) == 30 and np.isclose(lengths.sum(), 1, rtol=0, atol=1e-12)
            and set(sample) <= set(human) == set(position), "TRAIN input arrays differ")
    start = np.r_[0.0, lengths.cumsum()[:-1]]

    endpoint = {}
    with checked(spec["archived_endpoint"]).open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            index = row["index"]
            if row["repeat"] == 0 and index in sample:
                require(index not in endpoint, "Duplicated R0 endpoint")
                endpoint[index] = row
    require(set(sample) == set(endpoint), "Incomplete verified R0 reference")
    bank_path = checked(spec["archived_bank"])
    bank = read(bank_path)
    archive_jobs = read(checked(spec["archived_job_manifest"]))["jobs"]
    ref_jobs = {j["kernel_slug"]: j["job"] for j in archive_jobs}
    inventory_proofs = {row["job"]: row["inventory"] for row in bank["jobs"] if "inventory" in row}
    verified_shards = {row["ref"] for row in bank.get("shards", []) if row["status"] == "verified"}
    require(bank["status"] == "verified", "Archived bank is not verified")

    inventories = {}
    files = {}
    focus_rows = {n: [] for n in NOISE}
    max_abs_delta = 0.
    for i, item in sample.items():
        aggregate, native = human[i], endpoint[i]
        physical = native["physical_native_path"]
        at = position[i]
        require(all(item[key] == aggregate[key] == native[key] for key in KEYS)
                and (array_sources[at], int(labels[at]), float(noise[at]))
                == (item["source_id"], item["label"], item["noise_level"])
                and streams[i] == tuple(item[name] for name in KEYS) + (native["slot"], native["native_seed"])
                and native["slot"] == native["expected_slot"] == physical["slot"]
                and native["batch"] == physical["batch"] and native["native_seed"] == physical["seed"]
                and physical["version"] == 1 and native["task"] == task
                and aggregate["human_rows"] == aggregate["human_valid_choice_count"] == 20,
                "Original TRAIN image, human count or R0 identity changed")
        hz = rates[at]
        total = lengths @ hz
        np.testing.assert_allclose(total, native["input_mean_hz"], rtol=1e-11, atol=1e-9)
        max_abs_delta = max(max_abs_delta, float(np.max(np.abs(total - native["input_mean_hz"]))))
        n = item["noise_level"]
        if item["label"] != source or n not in focus_rows:
            continue

        ref = physical["ref"]
        if ref not in inventories:
            job_name = ref_jobs[ref]
            inventory = bind(bank_path.parent.parent / "artifact_inventory" / f"{job_name}.json")
            require(inventory_proofs.get(job_name) == inventory or ref in verified_shards,
                    "Activity inventory does not belong to a verified original shard")
            value = read(checked(inventory))
            require(value["backup_complete"] and value["ref"] == ref and value["version_number"] == 1,
                    "Archived artifact preservation is incomplete")
            inventories[ref] = inventory, value
        inventory, value = inventories[ref]
        suffix = f"/batches/batch_{native['batch']:04d}/activity.npz"
        found = [f for f in value["files"] if f["name"].endswith(suffix)]
        require(len(found) == 1, "Missing or duplicate activity archive")
        file = found[0]
        local = Path(file["local_path"]).resolve()
        require(local.is_relative_to(Path(value["local_directory"]).resolve()),
                "Activity archive escaped its inventory")
        if local not in files:
            archive = bind(local)
            require(archive["sha256"] == file["sha256"], "Activity archive hash changed")
            files[local] = archive
        with np.load(_io_path(local), allow_pickle=False) as saved:
            archived_hz = saved["input_evidence"][native["slot"]] * float(saved["gain_hz"])
        require(np.array_equal(archived_hz, hz), "Postcontrast sensory arrays differ")

        def through(seconds):
            return evidence_winner(np.clip(seconds - start, 0., lengths) @ hz)

        latency = native["L_s"]
        focus_rows[n].append({
            "native": native["choice"],
            "unique": native["choice"] >= 0,
            "floor": latency is not None and np.isclose(latency, 0.3, rtol=0, atol=1e-12),
            "decided_rank": None if latency is None else through(latency),
            "full_rank": evidence_winner(total),
            "fixed_rank": [through(s) for s in FIXED_S],
            "human_fraction": aggregate["human_choice_fraction"][dest],
            "full_margin": float(total[dest] - np.max(np.delete(total, dest))),
        })

    cells = []
    for n, rows in focus_rows.items():
        require(len(rows) == 10, "Expected ten original sources per focus cell")
        destination = [row for row in rows if row["native"] == dest]
        joint = Counter(f"{names[row['full_rank']]} -> {names[row['decided_rank']]}"
                        for row in destination if row["full_rank"] >= 0 and row["decided_rank"] is not None
                        and row["decided_rank"] >= 0)
        cells.append({
            "noise": n, "true_class": source_name, "destination_choice": dest_name,
            "images": len(rows), "valid_human_choices": 20 * len(rows),
            "human_destination_choice_fraction": float(np.mean([row["human_fraction"] for row in rows])),
            "native_unique_choices": sum(row["unique"] for row in rows),
            "native_destination_choices": len(destination),
            "full_input_destination_leads": sum(row["full_rank"] == dest for row in rows),
            "native_time_input_destination_leads": sum(row["decided_rank"] == dest for row in rows),
            "fixed_prefix_destination_leads": {str(s): sum(row["fixed_rank"][j] == dest for row in rows)
                                               for j, s in enumerate(FIXED_S)},
            "among_native_destination_choices": {
                "full_input_destination_leads": sum(row["full_rank"] == dest for row in destination),
                "native_time_input_destination_leads": sum(row["decided_rank"] == dest for row in destination),
                "fixed_prefix_destination_leads": {str(s): sum(row["fixed_rank"][j] == dest for row in destination)
                                                   for j, s in enumerate(FIXED_S)},
                "decisions_at_0p3_seconds": sum(bool(row["floor"]) for row in destination),
                "full_to_native_time_input_winner_counts": dict(joint),
            },
            "full_window_destination_minus_best_other_mean_Hz_range":
                [min(row["full_margin"] for row in rows), max(row["full_margin"] for row in rows)],
        })
    return {
        "role": spec["role"], "verified_R0_paths": len(endpoint), "maximum_input_mean_delta_Hz": max_abs_delta,
        "bit_exact_focus_rate_programs": sum(len(rows) for rows in focus_rows.values()),
        "frozen_mapping_sha256": report["mapping_sha256"],
        "archived_endpoint": spec["archived_endpoint"], "archived_bank": spec["archived_bank"],
        "goal32_TRAIN_aggregate_report": sealed["report"], "goal32_TRAIN_inputs": report["arrays"],
        "activity_inventories": [p[0] for p in inventories.values()], "activity_archives": list(files.values()),
        "focus_cells": cells,
    }


def audit():
    execution_path = ROOT / "research/GOAL36_EXECUTION_20261110_02.json"
    execution = read(execution_path)
    parity_spec = execution["cached_choice_screen"]["outcome_free_parity"]
    parity = read(checked(parity_spec))
    old_input_path = ROOT / "research/GOAL32_FROZEN_INPUT_AUDIT_RESULT_20261105.json"
    old_input = read(old_input_path)
    prior_path = ROOT / "research/PROTECTED_TEMPORAL_READOUT_RESULT_20261104_v30.json"
    prior = read(prior_path)
    prior_t11_path = ROOT / "research/GOAL34_K3_NEXT_REPAIR_AUDIT_20261105.json"
    prior_t11 = read(prior_t11_path)["independently_recounted_current_TRAIN"]
    failed = [name for name, item in prior["readout_views"].items()
              if not item["choice_guards"]["eligible_for_matched_observers"]]
    require(failed == ["later_gate", "longer_dwell", "positive_margin", "higher_threshold"]
            and prior["held_outcomes_read"] is False, "The prior readout disposition differs")

    current = jobs(execution["matched"]["manifest"])
    original = jobs(parity["joint_jobs_manifest"])
    roles = {item["role"]: item for item in parity["controls"]}
    return {
        "schema": "goal36_exact_TRAIN_R0_input_decision_localization_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Aggregate-only descriptive source_0 ownTRAIN diagnosis on cached protected references.",
        "source": bind(__file__), "goal36_execution": bind(execution_path),
        "current_matched_jobs": execution["matched"]["manifest"], "archived_control_parity": parity_spec,
        "goal32_input_audit": bind(old_input_path),
        "method": ("Use exact saved postcontrast sensory Hz and physical bin lengths. A prefix ranks integrated "
                   "additional input from onset to the fixed elapsed time or actual unique native latency, "
                   "clamped to the sensory window. Zero and tied input maxima have no unique leader. "
                   "These are rates per selective neuron and an analytic rank, not electric current or choice probability."),
        "tasks": {task: audit_task(task, current[task], original[task], old_input["tasks"][task], roles[focus[0]])
                  for task, focus in FOCUS.items()},
        "prior_temporal_negative": {
            "review": bind(prior_path), "t11_followup": bind(prior_t11_path),
            "earlier_reference_at_floor": [prior["reference_floor_paths"], prior["total_reference_paths"]],
            "earlier_input_winner_changes": prior["input_winner_changes"],
            "t11_unique_at_floor": [prior_t11["decisions_at_floor"], prior_t11["unique_decisions"]],
            "failed_original_choice_guards": failed,
            "interpretation": "Earlier same-head temporal probes used a different circuit/sample. Their negative result and the t11 floor recount support retaining the locked readout pending the matched input intervention, with no delay-only retry.",
        },
        "limitations": ("Ten sources per cell and one actual native repeat per image. Native-time evidence is conditioned "
                        "on Wang's observed stopping time. Fixed elapsed prefixes provide a separate descriptive check. "
                        "No inference about causal recurrence, SNN capacity, behavioral-fit acceptance or independent generalization."),
        "raw_human_rows_read": False, "held_outcomes_read": False, "individual_or_imagewise_human_fractions_exported": False,
        "model_parameters_or_criteria_changed": False, "new_fits": 0, "new_native_paths": 0,
        "new_remote_submissions": 0, "human_fit_accepted": False, "goal_complete": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit()
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps(bind(args.output)))
