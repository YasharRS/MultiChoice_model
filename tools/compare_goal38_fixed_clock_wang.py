"""Read full-Wang activity at the same fixed sensory cutoff as the direct control."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import time

from tools.compare_goal38_sensory_reporting import (
    CAUSAL_WINDOW_MS, DT_MS, METRICS, WINDOW_MS, evaluate_arm, fit_arm, load_plan, save_new,
)
from tools.validate_goal38_reporting_folds import CONTEXTS, TASKS, WORK, checked, inputs, new_path, partition, require
import numpy as np

from behavioral.research.pooled_observation import make_target
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read, sha
from tools.score_goal38_descriptive_native import choice_only


SCHEMA = "goal38_fixed_clock_full_wang_report_v1"
ONSET_MS = 50.
POOL_NEURONS = 240


def register(sensory_registration, digest, held_files, output):
    sensory, _ = load_plan(sensory_registration, digest)
    task_refs = {}
    for task, path in zip(TASKS, held_files, strict=True):
        result = read(path)
        require(result["task"] == task and result["status"] == "paired_held_choice_comparison"
                and result["registration"] == bind(sensory_registration)
                and len(result["folds"]) == 10
                and all(r["controls"]["fixed_window"]["status"] == "scored" for r in result["folds"].values()),
                "The fixed sensory comparator must already be sealed")
        task_refs[task] = dict(held_sensory=bind(path), native_TRAIN=sensory["tasks"][task]["TRAIN"])
    return save_new(new_path(output), dict(schema=SCHEMA, status="locked_before_full_window_wang_fit", source=bind(__file__),
        sensory=bind(sensory_registration), recorded_at=now(), tasks=task_refs, elapsed_cutoff_ms=WINDOW_MS,
        physical_cutoff_ms=ONSET_MS + WINDOW_MS, causal_window_ms=CAUSAL_WINDOW_MS, pool_neurons=POOL_NEURONS,
        features="Integrated selective spike count leader from sensory onset through fixed cutoff, "
                 "causal rate at fixed cutoff, causal rate 50ms before cutoff, mean causal rate since onset.",
        native_archive="Same exact 2000-neuron trajectories and paired R0/R10 as original. "
                       "Fit on R0 in each ownTRAIN and score full R10 on original held images/participants.",
        interpretation="A new offline choice readout of genuine fixed-time Wang states. Uses no recorded native choice, "
                       "decision time or human truth as a feature. The same fixed elapsed window is used by both direct and Wang arms.",
        missing="No selective spikes gives timeout; ties in integrated spikes stay ties.",
        endpoints="Choice distributions and accuracy. This branch does not reinterpret 1000ms as a human response time.",
        new_native_runs=0))


def load_registration(registration, digest):
    lock = read(registration)
    require(sha(registration) == digest and lock["schema"] == SCHEMA and lock["source"] == bind(__file__)
            and lock["status"] == "locked_before_full_window_wang_fit", "Exact full-window lock required")
    dep = lock["sensory"]
    _, plan = load_plan(checked(dep), dep["sha256"])
    return lock, plan


def fixed_clock_features(counts, clock):
    onset = round(ONSET_MS / DT_MS)
    end = round((ONSET_MS + WINDOW_MS) / DT_MS)
    width = round(CAUSAL_WINDOW_MS / DT_MS)
    require(counts.ndim == 3 and counts.shape[-1] == len(clock) and len(clock) > end
            and counts.dtype.kind in "ui" and np.min(counts) >= 0 and np.max(counts) <= POOL_NEURONS
            and np.allclose(clock, np.arange(len(clock)) * DT_MS, atol=1e-8, rtol=0),
            "Unexpected physical clock or selective counts")
    cumulative = np.pad(np.cumsum(counts[:, :, :end + 1], axis=-1, dtype=np.int64), ((0, 0), (0, 0), (1, 0)))
    positions = np.arange(onset + 1, end + 2)
    rates = (cumulative[:, :, positions] - cumulative[:, :, positions - width]) / (POOL_NEURONS * CAUSAL_WINDOW_MS / 1000.)
    dose = cumulative[:, :, end + 1] - cumulative[:, :, onset]
    top = np.partition(dose, -2, axis=1)[:, -2:]
    silent = top[:, -1] == 0
    tied = ~silent & (top[:, -1] == top[:, -2])
    choice = np.where(tied | silent, -1, np.argmax(dose, axis=1))
    features = np.stack((choice[:, None] == np.arange(counts.shape[1]), np.log1p(rates[:, :, -1]),
                         np.log1p(rates[:, :, -1 - width]), np.log1p(rates.mean(axis=-1))), axis=1)
    features[choice < 0] = np.nan
    return features, choice, tied, silent


def archive_features(native, lock, task):
    proof = lock["rehashed_native_files"]
    grouped = defaultdict(list)
    for i, row in enumerate(native):
        p = row["physical_native_path"]
        require(p["version"] == 1 and p["slot"] == row["slot"] and p["batch"] == row["batch"]
                and p["seed"] == row["native_seed"], "Native physical path differs")
        grouped[p["ref"], p["batch"]].append((i, row))
    k = int(task[0])
    features = np.full((len(native), 4, k), np.nan)
    outcomes = np.full((len(native), 3), -2, dtype=np.int16)
    used = []
    for batch_idx, ((ref, batch), members) in enumerate(sorted(grouped.items()), 1):
        prefix = f"{ref}/1/human_outputs/batches/batch_{batch:04d}/"
        metadata, activity = (proof[prefix + n] for n in ("batch.json", "activity.npz"))
        used.extend((metadata, activity))
        m = read(checked(metadata))
        require(m["index"] == batch and m["input_window_ms"] == [ONSET_MS, ONSET_MS + WINDOW_MS],
                "Mismatched original fixed window")
        with np.load(checked(activity), allow_pickle=False) as z:
            counts, clock = z["pool_counts"], z["time_ms"]
        require(counts.shape == (20, k, 30000), "Full archived circuit coverage changed")
        fields = fixed_clock_features(counts, clock)
        for i, row in members:
            slot = row["slot"]
            item = m["items"][slot]
            require(slot in m["valid_slots"] and m["setting"] == row["setting"] and m["native_seed"] == row["native_seed"]
                    and all(item[key] == row[key] for key in ("index", "source_id", "label", "noise_level", "repeat", "expected_slot")),
                    "Archived stimuli or slots do not match fixed-time control")
            features[i] = fields[0][slot]
            outcomes[i] = [field[slot] for field in fields[1:]]
        if batch_idx % 80 == 0 or batch_idx == len(grouped):
            print(f"{task} full-window archive {batch_idx}/{len(grouped)}", flush=True)
    require(np.min(outcomes) >= -1 and np.array_equal(np.isfinite(features).all(axis=(1, 2)), outcomes[:, 0] >= 0),
            "Incomplete fixed-clock data")
    return features, outcomes, used


def fixed_rows(native, outcomes):
    return [dict(r, choice=int(c), tie=bool(t), timeout=bool(z)) for r, (c, t, z) in zip(native, outcomes, strict=True)]


def fit(registration, digest, task, output):
    lock, plan = load_registration(registration, digest)
    output = new_path(output)
    output.mkdir()
    started = time.perf_counter()
    with reserve(WORK / "cpu_fit_slots", timeout=30):
        protocol, human, native = inputs(plan, task)
        n = plan["tasks"][task]["images"]
        previous = read(checked(lock["tasks"][task]["native_TRAIN"]))
        features, outcomes, used = archive_features(native, previous, task)
        rows = fixed_rows(native[:n], outcomes[:n])
        cache = output / "fixed_clock.npz"
        np.savez_compressed(cache, features=features, outcomes=outcomes)
        folds = {}
        for grouping, number in sorted(CONTEXTS):
            context = f"{grouping}_{number}"
            spec, train, (learn, _) = partition(protocol, human, rows, grouping, number)
            norms = dict(spec["norms"], accuracy=spec["accuracy_margin"])
            target = make_target(train, int(task[0]), norms=norms)
            result = fit_arm(target, train, [r for r, use in zip(rows, learn, strict=True) if use], features[:n][learn], norms)
            folds[context] = save_new(output / f"{context}.json", dict(context=context, train_signature=spec["train_signature"],
                                      fit=result, train_stimuli=int(learn.sum())))
            print(task, context, result["status"], flush=True)
    return save_new(output / "TRAIN_lock.json", dict(schema=SCHEMA, status="locked_fixed_clock_TRAIN", task=task,
        registration=bind(registration), folds=folds, fixed_clock_cache=bind(cache), archives=used,
        held_outcomes_used=False, new_native_runs=0, wall_seconds=time.perf_counter()-started))


def evaluate(registration, digest, fit_path, fit_digest, output):
    lock, plan = load_registration(registration, digest)
    result = read(fit_path)
    require(sha(fit_path) == fit_digest and result["registration"] == bind(registration)
            and result["status"] == "locked_fixed_clock_TRAIN" and not result["held_outcomes_used"],
            "Sealed fixed-clock TRAIN required")
    task = result["task"]
    protocol, human, native = inputs(plan, task)
    prior = read(checked(lock["tasks"][task]["held_sensory"]))
    with np.load(checked(result["fixed_clock_cache"]), allow_pickle=False) as z:
        features, outcomes = z["features"], z["outcomes"]
    rows = fixed_rows(native, outcomes)
    comparisons = {}
    for grouping, number in sorted(CONTEXTS):
        context = f"{grouping}_{number}"
        old = prior["folds"][context]
        spec, _, (_, use) = partition(protocol, human, native, grouping, number)
        held_ids = set(spec["validation_ids"])
        held = [r for r in human if r[grouping + "_id"] in held_ids]
        fitted = read(checked(result["folds"][context]))
        require(fitted["train_signature"] == spec["train_signature"] and len(held) == spec["validation_rows"],
                "Fixed-clock held fold differs")
        if fitted["fit"]["status"] != "converged":
            comparisons[context] = dict(status="invalid_preserved", fit=fitted["fit"])
            continue
        norms = dict(spec["norms"], accuracy=spec["accuracy_margin"])
        target = make_target(held, int(task[0]), norms=norms)
        require(np.array_equal(target.matrix, old["human_matrix"]), "Direct and Wang human targets differ")
        active = [r for r, choose in zip(rows, use, strict=True) if choose]
        expected, hard = evaluate_arm(target, active, features[use], fitted["fit"])
        metrics = choice_only(target, expected)
        comparisons[context] = dict(status="scored", metrics=metrics, response_matrix=expected.tolist(),
            hard_fixed_wang=choice_only(target, hard), native_paths=len(active), human_matrix=old["human_matrix"], groups=old["groups"],
            difference_from_direct_fixed={k: metrics[k] - old["controls"]["fixed_window"]["metrics"][k] for k in METRICS},
            difference_from_native_clock={k: metrics[k] - old["wang_report"]["metrics"][k] for k in METRICS},
            within_original_limits={k: metrics[k] <= norms[n] for k, n in METRICS.items()})
    return save_new(new_path(output), dict(schema=SCHEMA, status="held_fixed_clock_Wang_comparison", task=task,
        registration=bind(registration), TRAIN_lock=bind(fit_path), sensory_comparison=lock["tasks"][task]["held_sensory"],
        folds=comparisons, new_native_runs=0, actual_original_circuit=True, fixed_choice_readout=True,
        recurrence_isolated=False, final_validated_fit=False, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    register_args = commands.add_parser("register")
    register_args.add_argument("--sensory-registration", type=Path, required=True)
    register_args.add_argument("--sensory-sha256", required=True)
    register_args.add_argument("--sensory-held", type=Path, nargs=2, required=True)
    fit_args = commands.add_parser("fit")
    fit_args.add_argument("--task", choices=TASKS, required=True)
    eval_args = commands.add_parser("evaluate")
    eval_args.add_argument("--TRAIN-lock", type=Path, required=True)
    eval_args.add_argument("--TRAIN-sha256", required=True)
    for command in (register_args, fit_args, eval_args):
        command.add_argument("--output", type=Path, required=True)
    for command in (fit_args, eval_args):
        command.add_argument("--registration", type=Path, required=True)
        command.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.command == "register":
        result = register(args.sensory_registration, args.sensory_sha256, args.sensory_held, args.output)
    elif args.command == "fit":
        result = fit(args.registration, args.sha256, args.task, args.output)
    else:
        result = evaluate(args.registration, args.sha256, args.TRAIN_lock, args.TRAIN_sha256, args.output)
    print(json.dumps(result))
