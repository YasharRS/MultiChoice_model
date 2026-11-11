"""Extend the fixed visual-constrained K4 connector screen to source folds 1–4."""

from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import time

from tools import fit_goal37_k4_constrained_brier as constrained
from tools import fit_goal37_k4_physical_brier as base

import numpy as np
from threadpoolctl import threadpool_limits

from behavioral.research import human_spike_bridge as bridge
from behavioral.research.dual_supervision_bridge import visual_counts
from tools.cpu_fit_slots import reserve
from tools.fit_dual_supervision_bridge import binding, checked, inspect_manifest, read
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.vision_artifacts import RESERVE_BYTES


TASK = "4class"
CONTEXTS = [f"source_{fold}" for fold in range(1, 5)]
SCHEMA = "goal37_k4_constrained_physical_brier_source_extension_plan_v1"
SOURCE0 = base.WORK / "K4_physical_brier_constrained_01" / "comparison.json"
SOURCE0_SHA256 = "a9677ddb06c979aaae518b7afb7a04582e5117708fc022c9d5258c9ade6505bc"
REVIEW_SHA256 = "bafca71c07d39a24b552cf04696e8a2b891ff56dd710cc489381c64f0536194e"
REVIEW_SCHEMA = "goal37_K4_physical_brier_constrained_independent_v1"
FORECAST_BYTES = 2**21


def sources():
    return [binding(Path(__file__)), *constrained.sources()]


def verified_source0(review_path, review_digest):
    review_ref = binding(review_path)
    base.require(review_ref["sha256"] == review_digest == REVIEW_SHA256, "Source_0 review SHA256 differs")
    review = read(review_path)
    producer_ref = binding(SOURCE0)
    base.require(review.get("schema") == REVIEW_SCHEMA and review.get("status") == "verified"
                 and review.get("producer") == producer_ref
                 and producer_ref["sha256"] == SOURCE0_SHA256
                 and review.get("physical_validation_summary", {}).get("screen_passed") is True
                 and review.get("held_human_outcomes_read") is False
                 and review.get("raw_human_rows_opened") is False
                 and review.get("new_fits") == review.get("new_native_paths") == 0
                 and review.get("native_qualified") is False,
                 "Require the independent source_0 positive result with no held outcomes or native qualification")
    result = read(checked(producer_ref))
    original_plan = read(checked(result["registration"]))
    base.require(review["registration"] == result["registration"]
                 and result["status"] == "complete" and result["task"] == TASK and result["context"] == "source_0"
                 and result["summary"]["screen_passed"] is True and len(result["attempts"]) == 3
                 and result["source_bindings"] == constrained.sources()
                 and original_plan["schema"] == constrained.SCHEMA
                 and original_plan["sources"] == constrained.sources()
                 and original_plan["alpha"] == base.ALPHA and original_plan["backtracking"] == list(base.STEPS)
                 and original_plan["watchdog_wall_seconds"] == constrained.WATCHDOG,
                 "Exact verified source_0 design or outcome differs")
    for row in result["attempts"]:
        base.require(row["status"] == "accepted_one_step", "Source_0 did not complete all steps")
        checked(row["record"])
        checked(row["weights"])
    return review_ref, producer_ref, result, original_plan


def original_inputs(plan):
    original = read(checked(plan["inspection"]))
    chosen = inspect_manifest(checked(original["prepared_manifest"]), checked(original["feature_TRAIN_review"]),
                              TASK, CONTEXTS)
    base.require([ctx["name"] for ctx in chosen["contexts"]] == CONTEXTS
                 and chosen["features"] == original["features"]
                 and chosen["protocol"] == original["protocol"] == plan["protocol"]
                 and chosen["clean_visual_samples"] == original["clean_visual_samples"]
                 and chosen["clean_visual_labels_sha256"] == original["clean_visual_labels_sha256"]
                 and chosen["clean_visual_images"] == original["clean_visual_images"] == 1496,
                 "New contexts must use the identical frozen visual basis, supervision and outer protocol")
    return chosen


def register(path, output, review_path, review_digest):
    started = time.process_time()
    path, output = base.artifact(path), base.artifact(output)
    receipt, reused, _, old_plan = verified_source0(review_path, review_digest)
    selected = original_inputs(old_plan)
    partitions = verified_partitions(selected)
    base.require(shutil.disk_usage(base.WORK).free >= RESERVE_BYTES + FORECAST_BYTES, "Insufficient save reserve")
    record = dict(
        schema=SCHEMA, status="registered_before_source_extension", recorded_at=base.utc(),
        sources=sources(), source0_result=reused, source0_review=receipt, prior_costs=receipt,
        original_inspection=old_plan["inspection"], protocol=selected["protocol"], task=TASK,
        selected_contexts=selected["contexts"], worker_plan=selected["worker_plan"], grouped_partition_support=partitions,
        clean_visual_samples=selected["clean_visual_samples"], clean_visual_labels_sha256=selected["clean_visual_labels_sha256"],
        features={key: selected["features"][key] for key in ("phi", "clean_phi", "prior", "fixed_visual_mapping")},
        output=str(output), attempts=12, source0_new_attempts=0, alpha=base.ALPHA,
        backtracking=list(base.STEPS), dual=old_plan["dual"], watchdog_wall_seconds=constrained.WATCHDOG,
        frozen_q95=old_plan["frozen_q95"], frozen_gain=old_plan["frozen_gain"],
        source_threshold=3, required_original_sources=5,
        qualification="Reuse independent source_0, require original 3/5 source contexts with the same positive "
                      "physical inner diagnostic guards. Complete all twelve new attempts; any operationally "
                      "invalid attempt is a blocker. Threshold only merits review for possible next work.",
        step_acceptance=old_plan["acceptance"], validation=old_plan["validation"],
        forecast_output_bytes=FORECAST_BYTES, save_reserve_bytes=RESERVE_BYTES,
        raw_human_rows_opened=False, held_human_outcomes_read=False, new_native_paths=0, final_refits=0,
        registration_process_seconds=time.process_time()-started,
    )
    with state_lock(path):
        base.require(not path.exists(), "Preserve first prospective registration")
        write_json(path, record)
    return binding(path)


def load_grouped_targets(context, protocol, samples, expected_parent):
    """Validate the original grouped masks using visual metadata and TRAIN targets only."""
    target = checked(context["targets"])
    base.require(target.parent.resolve() == expected_parent and target.name == f"{context['name']}_TRAIN.npz",
                 "No held target path is allowed")
    fold = context["fold"]
    base.require(context["grouping"] == "source" and context["name"] == f"source_{fold}"
                 and protocol["fold"] == fold and context["train_signature"] == protocol["train_signature"]
                 and context["train_rows"] == protocol["train_rows"]
                 and len(context["inner_partitions"]) == 3, "Original source context or signature differs")
    train_ids = set(protocol["train_ids"])
    held_ids = set(protocol["validation_ids"])
    sources_ids = np.asarray([sample["source_id"] for sample in samples])
    base.require(not train_ids & held_ids and set(sources_ids) == train_ids | held_ids,
                 "Original source partition is incomplete or overlapping")
    own = np.isin(sources_ids, list(train_ids))
    own_samples = [sample for sample, active in zip(samples, own) if active]
    rows = [{"source_id": row["source_id"], "true_label_vision": row["label"]} for row in own_samples]
    assignment = bridge.inner_assignment(rows, "source", 4)
    base.require(int(own.sum()) == 5*len(train_ids) and context["train_rows"] == 20*int(own.sum())
                 and all(np.count_nonzero(sources_ids == source) == 5 for source in train_ids),
                 "Original ownTRAIN sources or five-noise coverage differs")
    with np.load(target, allow_pickle=False) as archive:
        base.require(set(archive.files) == {"full", "inner_train", "inner_valid"},
                     "Only registered TRAIN arrays are allowed")
        full, train, valid = (archive[name] for name in ("full", "inner_train", "inner_valid"))
    base.require(full.shape == (720, 4) and train.shape == valid.shape == (3, 720, 4)
                 and all(x.dtype == np.float64 and np.isfinite(x).all() and np.all(x >= 0.)
                         and np.allclose(x.sum(axis=(-2, -1)), 1., rtol=0., atol=1e-12)
                         for x in (full, train, valid)) and np.array_equal(full.sum(1) > 0., own),
                 "Exact TRAIN target geometry, weight or support differs")
    masks = []
    for number, record in enumerate(context["inner_partitions"]):
        vi = np.asarray([assignment.get(source) == number for source in sources_ids])
        ti = own & ~vi
        base.require(record["fold"] == number and record["train_rows"] == 20*int(ti.sum())
                     and record["validation_rows"] == 20*int(vi.sum())
                     and np.array_equal(train[number].sum(1) > 0., ti)
                     and np.array_equal(valid[number].sum(1) > 0., vi),
                     "Original inner grouped partition does not match TRAIN target support")
        masks.append((ti[own], vi[own]))
    return own, train[:, own], valid[:, own], masks


def verified_partitions(selected):
    protocol = read(checked(selected["protocol"]))["tasks"][TASK]["folds"]["source"]
    target_parent = checked(selected["worker_plan"]).resolve().parent
    features = selected["features"]
    evidence = {}
    for context in selected["contexts"]:
        own, _, _, masks = load_grouped_targets(context, protocol[context["fold"]], features["samples"], target_parent)
        evidence[context["name"]] = dict(ownTRAIN_images=int(own.sum()),
            inner_train_images=[int(ti.sum()) for ti, _ in masks],
            inner_validation_images=[int(vi.sum()) for _, vi in masks])
    return evidence


def one_context(folder, context, protocol, features, cache, register_ref):
    started, wall = time.process_time(), time.monotonic()
    deadline = wall + constrained.WATCHDOG
    phi, clean, prior, visual_targets, visual_normal, expected_parent = cache
    samples = features["samples"]
    own, train, valid, masks = load_grouped_targets(context, protocol, samples, expected_parent)
    noisy = phi[own]
    labels, noises = (np.asarray([sample[key] for sample in samples])[own] for key in ("label", "noise_level"))
    lengths = np.asarray(features["lengths_s"])
    scale, gain = features["baseline_scale95"], features["native_gain"]
    base.require(np.isfinite(noisy).all(), "OwnTRAIN features contain non-finite values")
    folder.mkdir()
    rows = []
    for fold, (ti, vi) in enumerate(masks):
        cpu = time.process_time()
        prefix = folder / f"fold{fold}"
        write_json(prefix.with_suffix(".intent.json"), dict(registration=register_ref, context=context["name"],
                                                              fold=fold, recorded_at=base.utc()))
        row = dict(fold=fold)
        try:
            if time.monotonic() >= deadline:
                raise TimeoutError("Constrained context watchdog expired")
            x, vx = noisy[ti], noisy[vi]
            targets = base.balanced_targets(train[fold, ti])
            scoring = (vx, labels[vi], noises[vi], lengths, valid[fold, vi], scale, gain)
            row["validation_W0"] = base.validation(prior, *scoring)
            human = base.normal_equations(x, prior, lengths, targets)
            result, weights, delta = constrained.attempt(human, visual_normal, prior, x, clean, targets,
                                                          visual_targets, lengths, scale, gain, deadline)
            model = prefix.with_suffix(".npz")
            np.savez_compressed(model, direction=delta, **({"weights": weights} if weights is not None else {}))
            row.update(result, weights=binding(model))
            if weights is not None:
                row["validation"] = base.validation(weights, *scoring)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError, TimeoutError) as error:
            row.update(status="invalid_preserved", error_type=type(error).__name__, error=str(error))
        row["attempt_process_seconds"] = time.process_time()-cpu
        record = prefix.with_suffix(".json")
        write_json(record, row)
        rows.append(dict(row, record=binding(record)))
        print(json.dumps(dict(context=context["name"], fold=fold, status=row["status"], step=row.get("step"))),
              flush=True)
    complete = all(row["status"] != "invalid_preserved" for row in rows)
    summary = constrained.summarize(rows, scale) if all("validation_W0" in row for row in rows) else None
    record = dict(
        context=context["name"], grouping=context["grouping"], original_partition=context,
        registration=register_ref, attempts=rows, ownTRAIN_images=int(own.sum()),
        ownTRAIN_observations=context["train_rows"], status="complete" if complete else "incomplete_or_invalid",
        summary=summary, qualified=complete and summary is not None and summary["screen_passed"],
        held_human_outcomes_read=False, new_native_paths=0, final_refits=0,
        actual_process_seconds=time.process_time()-started, actual_wall_seconds=time.monotonic()-wall,
    )
    path = folder / "context.json"
    write_json(path, record)
    return dict(record, record=binding(path))


def run(path, digest):
    started, wall = time.process_time(), time.monotonic()
    register_ref = binding(path)
    base.require(register_ref["sha256"] == digest, "Prospective registration hash differs")
    plan = read(path)
    receipt, producer, original, old_plan = verified_source0(checked(plan["source0_review"]), plan["source0_review"]["sha256"])
    chosen = original_inputs(old_plan)
    feature = chosen["features"]
    base.require(plan["schema"] == SCHEMA and plan["status"] == "registered_before_source_extension"
                 and plan["sources"] == sources() and plan["source0_result"] == producer
                 and plan["source0_review"] == receipt and plan["selected_contexts"] == chosen["contexts"]
                 and plan["features"] == {key: feature[key] for key in plan["features"]}
                 and plan["worker_plan"] == chosen["worker_plan"] and plan["protocol"] == chosen["protocol"]
                 and plan["original_inspection"] == old_plan["inspection"]
                 and plan["clean_visual_samples"] == chosen["clean_visual_samples"]
                 and plan["clean_visual_labels_sha256"] == chosen["clean_visual_labels_sha256"]
                 and plan["alpha"] == base.ALPHA and plan["backtracking"] == list(base.STEPS)
                 and plan["dual"] == old_plan["dual"] and plan["watchdog_wall_seconds"] == constrained.WATCHDOG
                 and plan["frozen_q95"] == feature["baseline_scale95"] and plan["frozen_gain"] == feature["native_gain"]
                 and plan["grouped_partition_support"] == verified_partitions(chosen)
                 and plan["attempts"] == 12 and plan["source0_new_attempts"] == 0
                 and plan["source_threshold"] == 3 and plan["required_original_sources"] == 5,
                 "Registered source extension inputs or fixed solver differ")
    output = base.artifact(plan["output"])
    protocol = read(checked(chosen["protocol"]))["tasks"][TASK]["folds"]["source"]
    target_parent = checked(chosen["worker_plan"]).resolve().parent
    phi = np.load(checked(feature["phi"]), mmap_mode="r", allow_pickle=False)
    clean = np.load(checked(feature["clean_phi"]), mmap_mode="r", allow_pickle=False)
    prior = np.load(checked(feature["prior"]), allow_pickle=False)
    with np.load(checked(feature["fixed_visual_mapping"]), allow_pickle=False) as visual_model:
        base.require(np.array_equal(prior, visual_model["weights"]), "Exact visual head differs")
    visual_rows = read(checked(chosen["clean_visual_samples"]))
    visual_targets = base.balanced_targets(
        visual_counts(np.array([row["label"] for row in visual_rows if row["noise_level"] == 0.]), 4))
    base.require(phi.shape == (720, 30, 256) and clean.shape == (1496, 30, 256) and prior.shape == (256, 4)
                 and all(x.dtype == np.float64 for x in (phi, clean, prior)) and np.isfinite(prior).all()
                 and np.isfinite(clean).all(), "Exact frozen head or feature geometry differs")
    with state_lock(output.with_suffix(".lock")), reserve(base.ROOT.parent / "work" / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        base.require(shutil.disk_usage(base.WORK).free >= RESERVE_BYTES + FORECAST_BYTES, "Insufficient save reserve")
        output.mkdir()
        visual_normal = base.normal_equations(clean, prior, np.asarray(feature["lengths_s"]), visual_targets)
        cache = phi, clean, prior, visual_targets, visual_normal, target_parent
        rows = [dict(context="source_0", status="reused_independently_verified", qualified=True, result=producer,
                     independent_review=receipt, summary=original["summary"], new_attempts=0)]
        for ctx in chosen["contexts"]:
            row = one_context(output / ctx["name"], ctx, protocol[ctx["fold"]], feature, cache, register_ref)
            rows.append(row)
        complete = all(row["status"] == "complete" for row in rows[1:])
        qualified = [row["context"] for row in rows if row["qualified"]]
        document = dict(
            schema="goal37_k4_constrained_physical_brier_source_extension_result_v1",
            status="complete" if complete else "incomplete_or_invalid", recorded_at=base.utc(),
            registration=register_ref, source_bindings=sources(), prior_costs=plan["prior_costs"],
            source_contexts=rows, qualified_contexts=qualified, qualified_source_count=len(qualified),
            producer_source_threshold_passed=complete and len(qualified) >= 3, required_source_count=3,
            new_attempts=sum(len(row["attempts"]) for row in rows[1:]), source0_new_attempts=0,
            task=TASK, raw_human_rows_opened=False, held_human_outcomes_read=False,
            native_qualified=False, new_native_paths=0, final_refits=0, human_fit_accepted=False, goal_complete=False,
            actual_process_seconds=time.process_time()-started, actual_wall_seconds=time.monotonic()-wall,
        )
        path = output / "comparison.json"
        write_json(path, document)
        return binding(path)


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    registration = sub.add_parser("register")
    registration.add_argument("--registration", type=Path, required=True)
    registration.add_argument("--output", type=Path, required=True)
    registration.add_argument("--source0-review", type=Path, required=True)
    registration.add_argument("--source0-review-sha256", required=True)
    execution = sub.add_parser("run")
    execution.add_argument("--registration", type=Path, required=True)
    execution.add_argument("--registration-sha256", required=True)
    args = parser.parse_args()
    result = (register(args.registration, args.output, args.source0_review, args.source0_review_sha256)
              if args.action == "register" else run(args.registration, args.registration_sha256))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
