"""Prepare an exact-slot, protected-R0 paired K4 connector pilot offline."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from behavioral.pilot.common import fingerprint
from bridge.constrained_brier_capsule import (
    CASE, CONTEXT, GAIN, REFERENCE_CASE, SCHEMA, TASK, VISUAL_Q95, WINDOW_MS,
    ConstrainedBrierEvidence,
)
from bridge.schedule import construct_schedule
from tools.build_goal37_recurrence_jobs import parent_job
from tools.build_goal37_sensory_composition_jobs import PROTOCOL, checked_binding, require, source_shards
from tools.build_shared_variability_jobs import REFERENCE, checked_reference
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
R10_MANIFEST = ROOT / "dist/kaggle_parallel_vision" / REFERENCE / "jobs_manifest.json"
R10_WORK = WORK / "kaggle_parallel_vision" / REFERENCE
ENDPOINTS = R10_WORK / "verified_01/4class_endpoints.jsonl"
ENDPOINTS_SHA = "43478151524cdf44b4913fec496b5bb1a8878fed657c1f96920b8a168e522a7c"
SELECTION_SHA = "bab10930e27b8cc6c0c5e43b6c2c644b874080efdd8250eea28041e63e91978c"
SEED = 2026110201
DATA = "goal37_constrained_connector_ownTRAIN_K4_R0"
ANCHOR = "protected_exact_anchor"
MASKED = "protected_masked_anchor"
TECHNICAL = 4


def file_records(job):
    inventory = R10_WORK / "artifact_inventory" / (job["job"] + ".json")
    inv = read(inventory)
    require(inv["ref"] == job["kernel_slug"] and inv["session_status"] == "COMPLETE"
            and inv["version_number"] == 1 and inv["backup_complete"] is True,
            "Original exact protected R0 artifacts must be preserved")
    return {item["name"]: item for item in inv["files"]}


def batch_artifact(inventory, batch, basename):
    record = inventory[f"human_outputs/batches/batch_{batch:04d}/{basename}"]
    path = Path(record["local_path"]).resolve(strict=True)
    require(path.is_relative_to(R10_WORK.resolve()) and sha(path) == record["sha256"],
            "Original protected batch payload changed")
    return bind(path)


def protected_support():
    import json

    pinned, pinned_proof = parent_job(TASK)
    shards, selection = source_shards(pinned)
    require(selection["table_sha256"] == SELECTION_SHA and sha(ENDPOINTS) == ENDPOINTS_SHA,
            "Exact registered prior pilot support and protected native paths required")
    job, capsule, setting, readout, anchor, _, lock = checked_reference(TASK)
    require(setting["evidence_case"] == REFERENCE_CASE and setting["gain"] == GAIN
            and setting["contrast"] == 1. and setting["window_ms"] == 1000.
            and capsule.cases[REFERENCE_CASE]["positive_scale95"] == VISUAL_Q95
            and job["native_plan"]["neural_seed"] == SEED,
            "Exact original protected K4 reference and clock required")

    selected = {item["index"]: item for item in selection["rows"]}
    matched = {}
    with ENDPOINTS.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            i = row["index"]
            if i not in selected or row["repeat"] != 0:
                continue
            p = row["physical_native_path"]
            s = selected[i]
            require(i not in matched and all(row[k] == s[k] for k in ("split", "source_id", "label", "noise_level"))
                    and row["native_seed"] == p["seed"] == SEED and p["version"] == 1
                    and row["expected_slot"] == row["slot"] == p["slot"] and row["batch"] == p["batch"]
                    and row["setting"] == setting
                    and all(row[field] == readout[key] for field, key in (
                        ("threshold_hz", "threshold_hz"), ("readout_rule", "rule"), ("readout_dwell_ms", "dwell_ms"),
                        ("readout_margin_hz", "margin_hz"), ("readout_gate_fraction", "gate_fraction"))),
                    "Protected comparator image, readout, repeat, or physical path changed")
            matched[i] = p
    require(set(matched) == set(selected), "Expected all 200 actual protected R0 paths")
    jobs = {j["kernel_slug"]: j for j in read(R10_MANIFEST)["jobs"] if j["tasks"] == [TASK]}
    groups = defaultdict(list)
    for i, p in matched.items():
        groups[p["ref"], p["batch"]].append(i)
    inventories = {r: file_records(jobs[r]) for r in {r for r, _ in groups} | {job["kernel_slug"]}}
    gain = capsule.gain_hz(REFERENCE_CASE, GAIN)
    verified_batches = []
    for (ref, batch), image_indices in sorted(groups.items()):
        old = jobs[ref]["native_plan"]["batches"][batch]
        raw = batch_artifact(inventories[ref], batch, "activity.npz")
        with np.load(raw["path"], allow_pickle=False) as archive:
            evidence = archive["input_evidence"]
            require(float(archive["gain_hz"]) == gain and evidence.shape == (20, 30, 4),
                    "Protected raw physical gain or evidence geometry differs")
        for i in image_indices:
            p = matched[i]
            item = old["items"][p["slot"]]
            require(item["repeat"] == 0 and item["index"] == i and item["expected_slot"] == p["slot"]
                    and np.array_equal(evidence[p["slot"]], capsule.evidence(REFERENCE_CASE, item)),
                    "Protected native raw rates do not match the exact cached evidence and slot")
        verified_batches.append(dict(ref=ref, batch=batch, images=sorted(image_indices), raw=raw))

    original = job["native_plan"]["batches"]
    exact = dict(original[2], phase=ANCHOR)
    retained_slots = [slot for slot, item in enumerate(exact["items"]) if item is not None and slot % 2 == 0]
    masked = dict(exact, index=3, phase=MASKED, items=[
        item if slot in retained_slots else None for slot, item in enumerate(exact["items"])])
    fixture = dict(raw=anchor, readout=batch_artifact(inventories[anchor["ref"]], 2, "selected_readout.npz"),
                   retained_slots=retained_slots)
    return dict(shards=shards, selection=selection, protected_setting=setting, readout=readout,
                protected_lock=bind(lock), protected_jobs=bind(R10_MANIFEST),
                protected_endpoints=bind(ENDPOINTS), verified_batches=verified_batches,
                fixture=fixture, technical=[*original[:2], exact, masked], pinned_proof=bind(pinned_proof),
                selected=selected, matched=matched, capsule=capsule)


def make_shards(support, mapping_sha):
    parent = support["protected_setting"]
    setting = dict(parent, id="k4-constrained-" + mapping_sha[:12], mapping_sha256=mapping_sha, evidence_case=CASE)
    plans = []
    for number, sources in enumerate(support["shards"]):
        groups = defaultdict(lambda: [None] * 20)
        image_indices = []
        for i, row in sorted(support["selected"].items()):
            if row["source_id"] not in sources:
                continue
            path = support["matched"][i]
            batch = groups[path["ref"], path["batch"]]
            slot = path["slot"]
            require(batch[slot] is None, "Original physical slot appears twice")
            item = {key: row[key] for key in ("index", "split", "source_id", "label", "noise_level")}
            batch[slot] = dict(item, expected_slot=slot, repeat=0, role=DATA)
            image_indices.append(i)
        require(len(image_indices) == 100, "Both shards must contain 100 previously selected images")
        batches = [*support["technical"]]
        for (ref, batch), items in sorted(groups.items()):
            batches.append(dict(index=len(batches), phase=DATA, setting=setting, items=items,
                                protected_ref=ref, protected_version=1, protected_batch=batch))
        plan = dict(schema="human_pilot_native_plan_v1", task=TASK, stage=DATA, seed=1729, neural_seed=SEED,
                    native_execution="two_gpu_goal37_k4_constrained_connector_v1",
                    batch_size=20, human_outcomes_included=False, candidates=[setting], batches=batches,
                    coverage=dict(shard_index=number, image_indices=image_indices, native_data_paths=100,
                                  native_repeats_per_image=1, final_R10_confirmation=False))
        plan["plan_sha256"] = fingerprint(plan)
        plans.append(plan)
    covered = [i for p in plans for i in p["coverage"]["image_indices"]]
    require(len(covered) == len(set(covered)) == 200 and set(covered) == set(support["selected"]),
            "Disjoint shards must cover the exact 200 prior pilot images")
    return plans


def prepare(refit_path, review_path, output):
    refit, review = read(refit_path), read(review_path)
    require(refit["status"] == "all_five_ownTRAIN_heads_saved" and refit["fixed_step"] == .5
            and review["status"] == "verified" and review["producer"] == bind(refit_path)
            and review["held_human_outcomes_read"] is False
            and review["verified_context_names"] == [f"source_{i}" for i in range(5)],
            "Independent fixed-half-step ownTRAIN verification is required")
    support = protected_support()
    capsule = support.pop("capsule")
    selected, matched = support.pop("selected"), support.pop("matched")
    chosen = next(row for row in refit["contexts"] if row["context"] == CONTEXT)
    require(chosen["status"] == "accepted_fixed_ownTRAIN_refit"
            and chosen["train_signature"] == support["selection"]["TRAIN_signature"]
            and refit["fixed_case_identity"] == capsule.manifest["identity"]
            and refit["frozen_q95"] == VISUAL_Q95 and refit["frozen_gain"] == GAIN,
            "Use only the eligible original source_0 head in this pilot")
    model = checked_binding(chosen["model"])
    phi = np.load(checked_binding(refit["frozen_features"]), mmap_mode="r", allow_pickle=False)
    with np.load(model, allow_pickle=False) as archive:
        weights = archive["weights"]
    require(weights.dtype == phi.dtype == np.float64 and weights.shape == (256, 4)
            and phi.shape == (720, 30, 256) and np.isfinite(weights).all(), "Frozen feature/head geometry differs")
    indices = np.array(sorted(selected), dtype=np.int64)
    evidence = np.maximum(phi[indices] @ weights, 0.)
    empty = np.all(phi[indices] == 0., axis=-1)
    require(not np.any(evidence[empty]) and np.isfinite(evidence).all(), "Zero features or finite evidence guard failed")
    plans = make_shards(dict(support, selected=selected, matched=matched), chosen["model"]["sha256"])

    output = output.resolve()
    require(output.is_relative_to(WORK.resolve()) and not output.exists(), "New scoped work output required")
    with state_lock(output.with_suffix(".lock")):
        require(not output.exists(), "Do not overwrite a prepared pilot")
        payload = output / "constrained_evidence"
        payload.mkdir(parents=True)
        values = payload / "evidence.npz"
        np.savez_compressed(values, indices=indices, evidence=evidence)
        manifest = payload / "manifest.json"
        write_json(manifest, dict(schema=SCHEMA, task=TASK, context=CONTEXT, identity=refit["fixed_case_identity"],
            classes=refit["classes"], image_indices=indices.tolist(), frozen_visual_q95=VISUAL_Q95,
            gain_multiplier=GAIN, input_window_ms=list(WINDOW_MS), reference_mapping_sha256=support["protected_setting"]["mapping_sha256"],
            mapping_sha256=chosen["model"]["sha256"], evidence_sha256=sha(values), human_supervision_used=True,
            raw_human_rows_included=False, human_response_targets_included=False, held_outcomes_used=False,
            normalized_probabilities_are_sensory_input=False))
        overlay = ConstrainedBrierEvidence(capsule, payload, sha(manifest))
        peak = 0.
        for plan in plans:
            for batch in plan["batches"][TECHNICAL:]:
                e = np.array([np.zeros((30, 4)) if item is None else overlay.evidence(CASE, item)
                              for item in batch["items"]])
                schedule = construct_schedule(e, overlay.gain_hz(CASE, GAIN), offset_ms=WINDOW_MS[1])
                require(not np.any(schedule[:500]) and not np.any(schedule[10500:]), "Physical sensory envelope changed")
                peak = max(peak, float(schedule.max()))
        records = []
        for i, plan in enumerate(plans):
            path = output / f"shard_{i}.json"
            write_json(path, plan)
            records.append(bind(path))
        record = output / "preparation.json"
        write_json(record, dict(schema="goal37_k4_constrained_pilot_offline_v1", status="input_prepared_not_submitted",
            recorded_at=datetime.now(timezone.utc).isoformat(), source=bind(Path(__file__)), refit=bind(refit_path),
            independent_refit_review=bind(review_path), protocol=bind(PROTOCOL), prior_costs=[bind(review_path)],
            capsule=bind(manifest), evidence=bind(values), plans=records, maximum_hz=peak, **support,
            new_native_paths=0, human_fit_accepted=False, held_human_outcomes_read=False, goal_complete=False))
    return bind(record)


def main():
    import json

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--refit", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.refit, args.review, args.output)))


if __name__ == "__main__":
    main()

