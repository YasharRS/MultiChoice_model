"""Relearn report weights within the original folds on the visual-only Wang reference."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import time

# This module also fixes the numerical library thread limits before NumPy loads.
from tools.fit_goal38_full_corpus_choice_reporting import ARMS, CONFIG, design, fit_report
import numpy as np

from behavioral.pilot.observation import make_native
from behavioral.research.pooled_observation import make_target
from behavioral.research.pooled_protocol import read_rows, training_signature
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.protected_kinetic_api import bind, read, sha
from tools.replay_goal38_fixed_reporting_repeats import Archive, extract, rows, score_views
from tools.review_goal38_full_corpus_choice_reporting import NORM, predict_report_probabilities
from tools.score_goal38_descriptive_native import GOAL_WORK, ROOT, WORK, checked, choice_only, new_path, no_image, require


SCHEMA = "goal38_original_folds_reporting_validation_v1"
TASKS = {"3class": 540, "4class": 720}
REFERENCE_BANK_SHA = "e08f53671b6da50d35f3cd13a8c4c7414d39027f2892463b06214bfc8999e8fe"
REFERENCE_REVIEW_SHA = "5bbb29c1c1d7c21583c481b2ffb52de41c9781121de7c7f13dc57a29da8f351b"
CONTEXTS = {(group, fold) for group in ("source", "subject") for fold in range(5)}


def register(output):
    output = new_path(output)
    goal = read(ROOT / "research/HUMAN_FIT_GOAL_20261111_v38.json")
    protocol = read(checked(goal["original_protocol"]))
    repeat = read(GOAL_WORK / "frozen_reporting_archived_repeats_registration_01.json")
    bank_ref = repeat["k4"]["audit"]
    bank = read(checked(bank_ref))
    jobs_ref = repeat["k4"]["repeat_jobs"]
    jobs = read(checked(jobs_ref))["jobs"]
    require(bank_ref["sha256"] == REFERENCE_BANK_SHA and bank["status"] == "verified"
            and jobs_ref["sha256"] == bank["jobs_manifest_sha256"], "Exact visual-only R10 bank required")
    reference_path = WORK / "pooled_human_fit_20261101/current_reference_R10_comparison_01/comparison.json"
    reference = read(reference_path)
    b = reference["binding"]
    ledger = read(checked(dict(path=b["ledger_path"], sha256=b["ledger_sha256"])))
    plan = read(checked(dict(path=b["plan_path"], sha256=b["plan_sha256"])))
    require(sha(reference_path) == REFERENCE_REVIEW_SHA and plan["bank_sha256"] == bank_ref["sha256"]
            and plan["protocol_sha256"] == goal["original_protocol"]["sha256"]
            and ledger["plan_sha256"] == b["plan_sha256"], "Original ownTRAIN observation review is from another bank")
    tasks = {}
    for task, n in TASKS.items():
        k = int(task[0])
        entry, = [b for b in bank["jobs"] if b["task"] == task]
        old, = [a for a in ledger["attempts"] if a["task"] == task]
        chosen = [j for j in jobs if j["n_choices"] == k]
        refs = {j["kernel_slug"] for j in chosen}
        require(refs == set(entry["shard_refs"]) and entry["full_repeated_coverage"]["native_data_paths"] == 10 * n
                and all(j["expected_version_number"] == 1 and not j["human_data_uploaded"] for j in chosen)
                and entry["locked_candidate"]["evidence_case"] == "causal-kernel"
                and protocol["tasks"][task]["human_rows"] == 20 * n and old["status"] == "complete",
                "R10 visual reference or original task coverage differs")
        inv = Path(bank_ref["path"]).parent.parent / "artifact_inventory"
        tasks[task] = dict(images=n, refs=sorted(refs), endpoints=dict(path=entry["endpoint_path"], sha256=entry["endpoint_sha256"]),
                           inventories=[bind(inv / (j["job"] + ".json")) for j in chosen],
                           observer=dict(path=old["result_path"], sha256=old["result_sha256"]))
    with state_lock(output):
        require(not output.exists(), "Registration already exists")
        write_json(output, dict(schema=SCHEMA, status="locked_original_folds", source=bind(__file__), recorded_at=now(),
            trials=repeat["trials"], protocol=goal["original_protocol"], native_bank=bank_ref, jobs=jobs_ref,
            original_observer_review=bind(reference_path), tasks=tasks, fit_config=CONFIG,
            choice_training_native_repeats=[0], choice_evaluation_native_repeats=list(range(10)),
            method="Zero-start identical shared report models for both tasks. OwnTRAIN stimulus fractions, feature scaling and "
                   "original per-fold limits. Preserve the original visual-only SNN/connector, native decision ticks and omissions.",
            controls="Native winner, matched winner/noise reporting, and fixed no-image predictor fitted within the same context. "
                     "All neural arms share the original ownTRAIN parametric time/confidence observer.",
            interpretation="Same-cohort adaptive internal validation. Unseen source and unseen person splits are separate. "
                           "Full-corpus descriptive weights never enter these fits. No recurrence or final model acceptance claim."))
    return bind(output)


def load_registration(path, digest):
    d = read(path)
    require(sha(path) == digest and d["schema"] == SCHEMA and d["status"] == "locked_original_folds"
            and d["source"] == bind(__file__) and d["fit_config"] == CONFIG, "Exact original-fold registration required")
    return d


def inputs(plan, task):
    protocol = read(checked(plan["protocol"]))["tasks"][task]
    human = [r for r in read_rows(checked(plan["trials"])) if r["task"] == task]
    native = sorted(rows(plan["tasks"][task]["endpoints"]), key=lambda r: (r["repeat"], r["index"]))
    n = plan["tasks"][task]["images"]
    require(len(human) == protocol["human_rows"] == 20 * n and len(native) == 10 * n
            and all(r["repeat"] == i // n and r["index"] == i % n for i, r in enumerate(native)),
            "Incomplete or duplicated human/native task coverage")
    base = native[:n]
    require(all(all(row[key] == base[row["index"]][key] for key in ("task", "source_id", "label", "noise_level", "setting"))
                for row in native)
            and all(len({(native[r*n+i]["native_seed"], native[r*n+i]["slot"]) for r in range(10)}) == 10 for i in range(n)),
            "Mismatched native image, identity or repeated physical stream")
    return protocol, human, native


def partition(protocol, human, native, grouping, fold):
    spec = protocol["folds"][grouping][fold]
    key = grouping + "_id"
    train_ids, held_ids = set(spec["train_ids"]), set(spec["validation_ids"])
    train = [r for r in human if r[key] in train_ids]
    require(not train_ids & held_ids and len(train) == spec["train_rows"]
            and len(human) - len(train) == spec["validation_rows"]
            and training_signature(train) == spec["train_signature"], "Original ownTRAIN membership or outcomes changed")
    masks = tuple(np.array([r["source_id"] in ids for r in native]) if grouping == "source"
                  else np.ones(len(native), dtype=bool) for ids in (train_ids, held_ids))
    return spec, train, masks


def own_train_fractions(train, endpoints, k):
    by_image = {(r["source_id"], r["noise_level"]): i for i, r in enumerate(endpoints)}
    counts = np.zeros((len(endpoints), k))
    seen = set()
    for r in train:
        i = by_image[r["source_id"], r["noise_level"]]
        key = i, r["subject_id"]
        require(key not in seen and r["true_label_vision"] == endpoints[i]["label"], "Misaligned ownTRAIN outcome")
        seen.add(key)
        if r["valid_choice"]:
            counts[i, r["choice_vision"]] += 1
    require(len(by_image) == len(endpoints) and np.all(counts.sum(axis=1) > 0), "Missing ownTRAIN choice target")
    return counts / counts.sum(axis=1, keepdims=True)


def fit_context(train, native, features, norms):
    target = make_target(train, features.shape[-1], norms=norms)
    fractions = own_train_fractions(train, native, target.k)
    original = make_native(native, target.k)
    group = {cell: i for i, cell in enumerate(target.groups)}
    codes = np.array([group[r["noise_level"], r["label"]] for r in native])
    sizes = np.bincount(codes, minlength=len(group))
    fixed = original.matrix.copy()
    fixed[:, :target.k] = 0.
    valid = np.array([r["choice"] >= 0 for r in native])
    noise = np.array([r["noise_level"] for r in native])[valid]
    fits = {}
    for arm in ARMS:
        started = time.thread_time()
        x, offset, scale = design(features[valid], noise, arm)
        try:
            p, _, weights, fit = fit_report(x, fractions[valid], codes[valid], sizes, fixed, target, norms, CONFIG)
            replay = predict_report_probabilities(
                (features[valid, :1] if arm == ARMS[0] else features[valid]).reshape(len(x), -1),
                noise, weights, offset, scale)
            require(np.allclose(replay, p, atol=1e-13, rtol=0), "Fit probabilities do not replay")
            fits[arm] = dict(status="converged", weights=weights.tolist(), offset=offset.tolist(), scale=scale.tolist(),
                             fit=fit, process_seconds=time.thread_time()-started)
        except (ValueError, FloatingPointError) as exc:
            fits[arm] = dict(status="invalid", error=str(exc), process_seconds=time.thread_time()-started)
    return fits


def fit(plan_path, digest, task, output):
    plan = load_registration(plan_path, digest)
    output = new_path(output)
    started, cpu = time.perf_counter(), time.process_time()
    output.mkdir()
    with reserve(WORK / "cpu_fit_slots", timeout=30):
        protocol, human, native = inputs(plan, task)
        spec = plan["tasks"][task]
        jobs = {j["kernel_slug"]: j for j in read(checked(plan["jobs"]))["jobs"] if j["kernel_slug"] in spec["refs"]}
        archive = Archive(spec["inventories"], jobs, task)
        features, rates = extract(archive, jobs, native, task)
        require(all(np.allclose(rates[r, i], rates[0, i], atol=1e-13, rtol=1e-15) for r, i in rates),
                "R10 archived sensory program changed across repeats")
        arrays = np.stack([features[r["repeat"], r["index"]] for r in native])
        native_data = output / "causal_features.npz"
        np.savez_compressed(native_data, features=arrays)
        del features, rates
        anchors = native[:spec["images"]]
        fold_refs = {}
        for grouping, number in sorted(CONTEXTS):
            f, train, (learn, _) = partition(protocol, human, anchors, grouping, number)
            key = f"{grouping}_{number}"
            fits = fit_context(train, [r for r, use in zip(anchors, learn, strict=True) if use],
                               arrays[:len(anchors)][learn], dict(f["norms"], accuracy=f["accuracy_margin"]))
            path = output / f"{key}.json"
            write_json(path, dict(context=key, train_signature=f["train_signature"], human_train_rows=len(train),
                                  train_native_R0_paths=int(learn.sum()), fits=fits))
            fold_refs[key] = bind(path)
            print(f"{task} {key}: " + ", ".join(f"{k}={v['status']}" for k, v in fits.items()), flush=True)
    summary = output / "TRAIN_lock.json"
    write_json(summary, dict(schema=SCHEMA, status="locked_ownTRAIN_fits", registration=bind(plan_path), task=task,
        folds=fold_refs, native_data=bind(native_data), rehashed_native_files=archive.used, held_outcomes_used=False,
        full_corpus_weights_used=False, new_native_runs=0, process_seconds=time.process_time()-cpu,
        wall_seconds=time.perf_counter()-started))
    return bind(summary)


def evaluate(plan_path, digest, lock_path, lock_digest, output):
    plan = load_registration(plan_path, digest)
    lock = read(lock_path)
    require(sha(lock_path) == lock_digest and lock["registration"] == bind(plan_path)
            and lock["status"] == "locked_ownTRAIN_fits" and not lock["held_outcomes_used"]
            and not lock["full_corpus_weights_used"], "Sealed original ownTRAIN fits required")
    output = new_path(output)
    task = lock["task"]
    protocol, human, native = inputs(plan, task)
    with np.load(checked(lock["native_data"]), allow_pickle=False) as z:
        features = z["features"]
    require(features.shape == (len(native), 4, int(task[0])), "Causal archive feature shape changed")
    observer = read(checked(plan["tasks"][task]["observer"]))
    saved = {(f["grouping"], f["fold"]): f for f in observer["outer_folds"]}
    require(set(saved) == CONTEXTS and set(lock["folds"]) == {f"{g}_{n}" for g, n in CONTEXTS},
            "Complete original five-source and five-subject fits required")
    reports = {}
    for grouping, number in sorted(CONTEXTS):
        key = f"{grouping}_{number}"
        record = read(checked(lock["folds"][key]))
        f, train, (_, held_mask) = partition(protocol, human, native, grouping, number)
        require(record["train_signature"] == f["train_signature"] == saved[grouping, number]["train_signature"],
                "Choice/observer ownTRAIN histories differ")
        calibrated, = [o for o in saved[grouping, number]["calibrations"] if o["confidence"] == "parametric"]
        if calibrated["status"] != "converged" or any(o["status"] != "converged" for o in record["fits"].values()):
            reports[key] = dict(status="invalid_preserved", reporting_status={k:v["status"] for k,v in record["fits"].items()},
                                original_observer_status=calibrated["status"])
            continue
        held_ids = set(f["validation_ids"])
        held = [r for r in human if r[grouping + "_id"] in held_ids]
        require(len(held) == f["validation_rows"], "Original held human membership changed")
        selected = [r for r, use in zip(native, held_mask, strict=True) if use]
        norms = dict(f["norms"], accuracy=f["accuracy_margin"])
        target = make_target(held, int(task[0]), norms=norms)
        arms = {arm + "_" + field: np.array(record["fits"][arm][field]) for arm in ARMS
                for field in ("weights", "offset", "scale")}
        actual = score_views(target, selected, features[held_mask], arms, calibrated["calibration"], norms)
        comparator = no_image(target, make_target(train, int(task[0]), norms=norms))
        baseline = actual["views"]["native_winner"]["metrics"]
        require(all(abs(baseline[name] - calibrated["validation"][name]) < 1e-12 for name in NORM),
                "Protected original held neural reference did not replay")
        primary = actual["views"]["trajectory_and_noise"]["metrics"]
        reports[key] = dict(status="scored", observations=len(held), original_limits=norms, human_response_matrix=target.matrix.tolist(),
                            native_and_reporting=actual, no_image=comparator,
                            primary_better_than_no_image={n: primary[n] < comparator["metrics"][n] for n in NORM})
    with state_lock(output):
        require(not output.exists(), "Comparison already exists")
        write_json(output, dict(schema=SCHEMA, status="held_comparison_recorded", task=task,
            registration=bind(plan_path), TRAIN_lock=bind(lock_path), folds=reports, new_native_paths=0,
            held_subject_and_source_evaluated_separately=True, independent_new_cohort=False, goal_complete=False, recorded_at=now()))
    return bind(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    register_args = stages.add_parser("register")
    fit_args = stages.add_parser("fit")
    evaluate_args = stages.add_parser("evaluate")
    for stage in (register_args, fit_args, evaluate_args):
        stage.add_argument("--output", type=Path, required=True)
    for stage in (fit_args, evaluate_args):
        stage.add_argument("--registration", type=Path, required=True)
        stage.add_argument("--sha256", required=True)
    fit_args.add_argument("--task", choices=TASKS, required=True)
    evaluate_args.add_argument("--TRAIN-lock", type=Path, required=True)
    evaluate_args.add_argument("--TRAIN-sha256", required=True)
    args = parser.parse_args()
    if args.stage == "register":
        result = register(args.output)
    elif args.stage == "fit":
        result = fit(args.registration, args.sha256, args.task, args.output)
    else:
        result = evaluate(args.registration, args.sha256, args.TRAIN_lock, args.TRAIN_sha256, args.output)
    print(json.dumps(result))
