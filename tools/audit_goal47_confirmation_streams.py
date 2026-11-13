"""Verify cached reference streams for the unopened Goal47 confirmation panel."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from behavioral.research.case_locked_readout import apply_policy, require_row_policy
from behavioral.research.goal32_native_objective import POLICIES
from decision.readout import causal_rates
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.prepare_goal47_regional_rates import OUT, WORK, bind, checked, fixed, read, require


K3_REVIEW = WORK / "pooled_human_fit_20261111_v38/K3_t11_archived_repeat_disagreement_01.json"
K3_SHA = "c21288a1a98a77a5bd04d38a1d1fb0cf30ac940b3615cdc28aabe95344a5f1ff"
K4_REVIEW = WORK / "kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/verified_01/comparison.json"
K4_SHA = "e08f53671b6da50d35f3cd13a8c4c7414d39027f2892463b06214bfc8999e8fe"
SEED = 2026110201
REPEATS = (0, 1, 2)


def rows_for(ref, indices, repeats):
    rows = {}
    with checked(ref).open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["index"], row["repeat"]
            if key[0] in indices and key[1] in repeats:
                require(key not in rows, "Duplicate archived path for stimulus/repeat")
                rows[key] = row
    return rows


def reviewed_archives(task, receipt, indices):
    archived = receipt["original_native"]
    reference = rows_for(archived["endpoints"], indices, (0,))
    inventory_refs = archived["inventories"].copy()
    if task == "3class":
        review = fixed(K3_REVIEW, K3_SHA)
        require(review["status"] == "verified_archived_R3_diagnostic" and review["exact_same_physical_identity"] is True
                and review["held_outcomes_read"] is False
                and review["physical_equivalence"]["exact_all_repeat_input_program_matches"] == 450,
                "t11 equivalent repeat archive not established")
        sources = read(checked(review["registration"]))["input_proofs"]
        extra = sources["neutral_endpoints"]
        inventory_refs.extend(sources[f"neutral_inventory_{i}"] for i in (1, 2))
        review_ref = bind(K3_REVIEW)
    else:
        review = fixed(K4_REVIEW, K4_SHA)
        job, = (row for row in review["jobs"] if row["task"] == task)
        require(review["status"] == job["status"] == "verified"
                and review["all_background_and_preferred_controls_pass"] is True
                and job["endpoint_sha256"] == archived["endpoints"]["sha256"]
                and job["locked_candidate"]["id"] == "case-baseline", "Exact W0 R10 archive differs")
        extra = archived["endpoints"]
        review_ref = bind(K4_REVIEW)
    reference.update(rows_for(extra, indices, (1, 2)))
    return reference, inventory_refs, dict(review=review_ref, reference=archived["endpoints"], extra=extra)


def verify_artifacts(task, rate_by_index, archived, inventory_refs):
    inventories = {}
    for ref in inventory_refs:
        doc = read(checked(ref))
        require(doc["version_number"] == 1 and doc["session_status"] == "COMPLETE"
                and doc["backup_complete"] is True and doc["ref"] not in inventories,
                "Exact terminal frozen-reference inventory required")
        inventories[doc["ref"]] = Path(doc["local_directory"]).resolve(), doc["files"]

    groups = defaultdict(list)
    for row in archived.values():
        path = row["physical_native_path"]
        groups[path["ref"], path["batch"]].append(row)
    artifacts = []
    for (ref, batch), members in sorted(groups.items()):
        folder, files = inventories[ref]
        suffix = f"/batches/batch_{batch:04d}/activity.npz"
        entry, = (file for file in files if file["name"].endswith(suffix))
        payload = dict(path=entry["local_path"], sha256=entry["sha256"])
        path = checked(payload)
        require(Path(entry["local_path"]).resolve().is_relative_to(folder) and entry["currently_published"]
                and entry["backup_status"] in ("verified", "downloaded") and path.stat().st_size == entry["downloaded_bytes"],
                "Missing hashed original activity")
        slots = [row["slot"] for row in members]
        with np.load(path, allow_pickle=False) as raw:
            evidence = raw["input_evidence"][slots] * float(raw["gain_hz"])
            np.testing.assert_array_equal(evidence, np.stack([rate_by_index[row["index"]] for row in members]))
            clock, counts = raw["time_ms"], raw["pool_counts"][slots]
        k = int(task[0])
        require(counts.shape == (len(members), k, 30000) and counts.dtype.kind in "iu"
                and counts.min() >= 0 and counts.max() <= 240, "Original circuit count geometry differs")
        np.testing.assert_allclose(clock, np.arange(30000) * .1, atol=1e-8, rtol=0.)
        rates = causal_rates(counts, dt_ms=.1, pool_size=240, window_ms=50.)
        decoded = apply_policy(rates, clock, POLICIES[task], window_ms=1000.)
        for key in ("choice", "tie", "timeout"):
            np.testing.assert_array_equal(decoded[key], [row[key] for row in members])
        np.testing.assert_allclose(decoded["neural_latency_ms"] / 1000.,
                                   [row["L_s"] if row["L_s"] is not None else np.nan for row in members],
                                   atol=1e-12, rtol=0., equal_nan=True)
        artifacts.append(dict(ref=ref, batch=batch, activity=bind(entry["local_path"]), paths=len(members)))
    return artifacts


def review_task(task, panel, panel_ref, receipt_ref):
    receipt = read(checked(receipt_ref))
    part = panel["tasks"][task]
    indices = set(part["confirm_indices"])
    require(receipt["status"] == "rate_package_verified" and receipt["panel"] == panel_ref
            and receipt["task"] == task and set(receipt["confirm_indices"]) == indices
            and not indices & set(part["screen_indices"]), "Original disjoint confirmation scope required")
    fixture = {row["index"]: row for row in read(checked(part["fixture"]))["rows"] if row["index"] in indices}
    with np.load(checked(receipt["rates"]), allow_pickle=False) as raw:
        rate_by_index = dict(zip(raw["index"].tolist(), raw["reference_hz"], strict=True))
    archived, inventories, provenance = reviewed_archives(task, receipt, indices)
    require({i for i, r in archived if r == 0} == indices, "Every image needs exact repeat zero")
    physical = set()
    streams = []
    for index in sorted(indices):
        origin = archived[index, 0]["slot"]
        for repeat in REPEATS:
            slot = (origin + repeat) % 20
            row = archived.get((index, repeat))
            if row is not None:
                require_row_policy(row, POLICIES[task])
                p = row["physical_native_path"]
                token = p["ref"], p["version"], p["batch"], p["slot"], p["seed"]
                require(row["task"] == task and row["split"] == "test_noisy" and token not in physical
                        and p["version"] == 1 and p["seed"] == row["native_seed"] == SEED
                        and p["slot"] == row["slot"] == row["expected_slot"] == slot and p["batch"] == row["batch"]
                        and all(row[key] == fixture[index][key] for key in ("source_id", "label", "noise_level")),
                        "Foreign or reused confirmation stream")
                physical.add(token)
            streams.append(dict(index=index, repeat=repeat, slot=slot, seed=SEED,
                                cached_reference=None if row is None else row["physical_native_path"]))
    artifacts = verify_artifacts(task, rate_by_index, archived, inventories)
    planned = Counter((row["repeat"], row["cached_reference"] is None) for row in streams)
    require(sum(planned.values()) == 3 * len(indices), "Incomplete physical stream plan")
    return dict(images=len(indices), required_repeats=3, rate_package=receipt_ref, original_archives=provenance,
                exact_inventories=inventories, archived_activity=artifacts,
                archive_paths_verified=len(archived), missing_reference_paths=len(streams) - len(archived),
                per_repeat=[dict(repeat=i, cached=planned[i, False], missing=planned[i, True]) for i in REPEATS],
                matched_streams=streams)


def run(execution_path, output):
    started, cpu = perf_counter(), process_time()
    execution_ref = bind(execution_path)
    execution = read(checked(execution_ref))
    require(execution["schema"] == "goal47_direct_choice_execution_v1" and execution["revision"] == 47,
            "Goal47 execution registration required")
    panel_ref = execution["panel"]
    panel = read(checked(panel_ref))
    require(panel["human_outcomes_opened"] is False and panel["goal"] == execution["goal"], "Changed pilot panel")
    output = output.resolve()
    require(output.parent == OUT.resolve() and not output.exists(), "Use a fresh Goal47 confirmation audit")
    results = {task: review_task(task, panel, panel_ref, row["rates"])
               for task, row in execution["regional_extraction_corrected"]["verified"].items()}
    return save_new(output, dict(schema="goal47_confirmation_reference_streams_v1", status="verified_archive_coverage",
        source=bind(__file__), execution=execution_ref, panel=panel_ref, tasks=results,
        behavioral_rows_read=False, pilot_qualification_required=True, new_native_paths=0,
        wall_seconds=perf_counter()-started, process_seconds=process_time()-cpu, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--execution", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.execution, args.output))
