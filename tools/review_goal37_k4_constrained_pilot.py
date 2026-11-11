"""Independently verify and compact the offline K4 connector pilot."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from behavioral.pilot.common import fingerprint
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha


DATA = "goal37_constrained_connector_ownTRAIN_K4_R0"
NOISES = {.68, .74, .8, .86, .92}
SEED = 2026110201


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(ref):
    path = Path(ref["path"]).resolve(strict=True)
    require(bind(path) == ref, f"Bound input changed: {path.name}")
    return path


def compact(plans):
    """Union disjoint selected slots of each original physical group."""
    require(len(plans) == 2, "Expected the two offline source partitions")
    groups = {}
    indices = set()
    first = plans[0]
    for plan in plans:
        require(plan["plan_sha256"] == fingerprint({k: v for k, v in plan.items() if k != "plan_sha256"})
                and plan["batch_size"] == 20 and plan["neural_seed"] == SEED
                and plan["candidates"] == first["candidates"]
                and plan["batches"][:4] == first["batches"][:4], "Prepared plans changed")
        for batch in plan["batches"][4:]:
            key = batch["protected_ref"], batch["protected_batch"]
            require(batch["phase"] == DATA and batch["setting"] == first["candidates"][0]
                    and batch["protected_version"] == 1 and len(batch["items"]) == 20, "Unexpected data group")
            if key not in groups:
                groups[key] = dict(batch, items=[None] * 20)
            for slot, item in enumerate(batch["items"]):
                if item is None:
                    continue
                require(item["index"] not in indices and groups[key]["items"][slot] is None
                        and item["expected_slot"] == slot and item["repeat"] == 0,
                        "Duplicated image or wrong original physical slot")
                groups[key]["items"][slot] = item
                indices.add(item["index"])
    require(len(indices) == 200 and len(groups) == 36, "Expected 200 exact pairs in 36 original groups")
    batches = list(first["batches"][:4])
    batches.extend(dict(batch, index=i) for i, (_, batch) in enumerate(sorted(groups.items()), 4))
    plan = {k: v for k, v in first.items() if k not in {"batches", "coverage", "plan_sha256"}}
    plan.update(batches=batches, coverage=dict(shard_index=0, shard_count=1, image_indices=sorted(indices),
                native_data_paths=200, native_repeats_per_image=1, final_R10_confirmation=False))
    plan["plan_sha256"] = fingerprint(plan)
    return plan


def review(preparation, digest, output):
    start = time.process_time()
    require(sha(preparation) == digest, "Prepared input receipt changed")
    prep = read(preparation)
    require(prep["schema"] == "goal37_k4_constrained_pilot_offline_v1"
            and prep["status"] == "input_prepared_not_submitted" and prep["held_human_outcomes_read"] is False,
            "Invalid input scope")
    refit = read(checked(prep["refit"]))
    refit_review = read(checked(prep["independent_refit_review"]))
    require(refit_review["producer"] == prep["refit"] and refit_review["verified_refits"] == 5,
            "Missing independent complete refit proof")
    fold = read(checked(prep["protocol"]))["tasks"]["4class"]["folds"]["source"][0]
    context = refit["contexts"][0]
    manifest = read(checked(prep["capsule"]))
    require(context["context"] == manifest["context"] == "source_0"
            and context["train_signature"] == fold["train_signature"]
            and context["model"]["sha256"] == manifest["mapping_sha256"]
            and manifest["human_supervision_used"] is True
            and all(manifest[key] is False for key in ("raw_human_rows_included", "human_response_targets_included",
                    "held_outcomes_used", "normalized_probabilities_are_sensory_input")),
            "Wrong ownTRAIN scope or private payload")
    source_rows = prep["selection"]["rows"]
    require(fingerprint(source_rows) == prep["selection"]["table_sha256"]
            and prep["selection"]["human_outcomes_used"] is False, "Prospective support altered")
    rows = {r["index"]: r for r in source_rows}
    expected = {}
    with checked(prep["protected_endpoints"]).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["repeat"] == 0 and row["index"] in rows:
                require(row["index"] not in expected, "Ambiguous protected repeat zero")
                expected[row["index"]] = row
    plan = compact([read(checked(ref)) for ref in prep["plans"]])
    protected_raw = {(b["ref"], b["batch"]): checked(b["raw"]) for b in prep["verified_batches"]}
    with np.load(checked(context["model"]), allow_pickle=False) as model:
        weights = model["weights"]
    features = np.load(checked(refit["frozen_features"]), mmap_mode="r", allow_pickle=False)
    with np.load(checked(prep["evidence"]), allow_pickle=False) as stored:
        require(set(stored.files) == {"evidence", "indices"} and manifest["evidence_sha256"] == prep["evidence"]["sha256"],
                "Unexpected portable data fields")
        indices = stored["indices"]
        require(indices.tolist() == manifest["image_indices"] == plan["coverage"]["image_indices"],
                "Prepared row order differs")
        values = dict(zip(indices.tolist(), stored["evidence"], strict=True))

    gain = 320. / manifest["frozen_visual_q95"]
    worst, max_hz = 0., 0.
    empty = 0
    by_source = {}
    for batch in plan["batches"][4:]:
        ref, old = batch["protected_ref"], batch["protected_batch"]
        with np.load(protected_raw[ref, old], allow_pickle=False) as archive:
            raw, old_gain = archive["input_evidence"], float(archive["gain_hz"])
        require(old_gain == gain, "Protected gain differs")
        for slot, item in enumerate(batch["items"]):
            if item is None:
                continue
            i = item["index"]
            r = expected[i]
            p = dict(ref=ref, batch=old, slot=slot, version=1, seed=SEED)
            require(p == r["physical_native_path"] and r["setting"] == prep["protected_setting"]
                    and all(item[k] == rows[i][k] == r[k] for k in ("source_id", "label", "noise_level", "split"))
                    and item["source_id"] in fold["train_ids"],
                    "Actual protected path or original ownTRAIN scope differs")
            reconstructed = np.maximum(np.einsum("tb,bk->tk", features[i], weights, optimize=False), 0.)
            actual = values[i]
            require(actual.dtype == np.float64 and actual.shape == (30, 4)
                    and np.isfinite(actual).all() and np.all(actual >= 0.)
                    and np.allclose(reconstructed, actual, rtol=1e-13, atol=1e-13),
                    "Independent raw evidence reconstruction failed")
            no_features = np.all(features[i] == 0., axis=1)
            require(not np.any(actual[no_features])
                    and (np.any(actual > 0.) or not np.any(raw[slot] > 0.)), "New all-zero stimulus or invalid zero bin")
            empty += int(np.count_nonzero(no_features))
            worst = max(worst, float(np.max(np.abs(reconstructed - actual))))
            max_hz = max(max_hz, float(actual.max() * gain))
            source = by_source.setdefault(item["source_id"], (item["label"], set()))
            require(source[0] == item["label"], "Source has inconsistent class")
            source[1].add(item["noise_level"])
    require(all(levels == NOISES for _, levels in by_source.values())
            and Counter(label for label, _ in by_source.values()) == dict.fromkeys(range(4), 10)
            and max_hz == prep["maximum_hz"] and max_hz * .0001 <= 1, "Wrong support or invalid Poisson domain")
    require(output.resolve().is_relative_to(Path(preparation).resolve().parents[1]) and not output.exists(),
            "Use a fresh output next to this pilot preparation")
    with state_lock(output.with_suffix(".lock")):
        output.mkdir()
        plan_path = output / "native_plan.json"
        write_json(plan_path, plan)
        report = output / "input_review.json"
        write_json(report, dict(schema="goal37_k4_constrained_pilot_input_review_v1", status="verified",
            preparation=bind(preparation), source=bind(Path(__file__)), native_plan=bind(plan_path),
            capsule=prep["capsule"], evidence=prep["evidence"], original_TRAIN_signature=fold["train_signature"],
            qualified_context="source_0", actual_protected_pairs=200, native_data_batches=36, technical_batches=4,
            source_count=40, images_per_class_noise_cell=10, stored_evidence_rebuilt=True,
            maximum_evidence_delta=worst, zero_feature_bins=empty, maximum_rate_hz=max_hz,
            maximum_spike_probability=max_hz*.0001, actual_process_seconds=time.process_time()-start,
            prior_costs=[prep["independent_refit_review"]], held_human_outcomes_read=False,
            raw_human_rows_opened=False, new_native_paths=0, goal_complete=False))
    return bind(report)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--preparation", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(review(args.preparation, args.sha256, args.output)))


if __name__ == "__main__":
    main()

