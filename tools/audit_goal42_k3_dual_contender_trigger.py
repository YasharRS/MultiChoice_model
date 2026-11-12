"""Audit a fixed class-blind dual-contender trigger on archived K3 t11 counts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from tools import audit_goal41_k3_focal_contender_availability as prior
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


WORK = prior.focal_scope.capacity.probe.WORK
OUT = WORK / "pooled_human_fit_20261112_v42"
SCHEMA = "goal42_K3_t11_dual_contender_trigger_exploratory_v1"
NEUTRAL = prior.NEUTRAL
FOCAL = prior.focal_scope
R0 = WORK / "pooled_human_fit_20261111_v37" / "K3_t11_readout_bound_01.json"
R0_SHA = "baf061279b202b3c54b77511810d6048c338ef764702e099a459c74f070290ae"
BANK = FOCAL.OUT / "k3_focal_repeat_native_bank_01.json"
BANK_SHA = "b58fc3c9f51a4ecb8b8ff3da192e4a44334be148ef52bfd11bb743b51722e0bc"
CONTENDER = FOCAL.OUT / "k3_focal_contender_availability_01.json"
CONTENDER_SHA = "665161f60679187f5cdc161993fe8fc3bbddb2211fe567f1df4e87078d97573e"

GATE = prior.RULE["availability_gate_tick"]
WINDOW = prior.RULE["trailing_rate_ticks"]
THRESHOLD = prior.RULE["strict_rolling_count_threshold"]
CLOCK = prior.RULE["clock_samples"]
DWELL = 250
EASY = (.68, .74)
DOG = prior.DOG
RULE = dict(
    threshold_Hz_strict=20., threshold_trailing_counts_strict=THRESHOLD,
    trailing_window_ticks=WINDOW, first_availability_tick=GATE, dt_ms=prior.RULE["dt_ms"],
    same_unordered_top_two_elapsed_ticks=DWELL, consecutive_samples_inclusive=DWELL+1,
    audit_early_minimum_ticks_before_baseline_commit=DWELL,
    timing="Both pools must exceed the third strictly for all dwell samples. The first such pair "
           "with distinct counts fires once. Labels and ties in rank do not choose a leader.",
    causality="The detector uses only spikes through the current tick. In this replay, the existing "
              "commit truncates the exposure audit and defines the early flag. Baseline timeout paths "
              "are audited through the last simulation tick, with early undefined.",
    exploratory="Rule fixed for this diagnostic after reviewing the earlier focal result and "
                "replayed interactively before this durable registration. No confirmatory inference, "
                "new readout, parameter selection or native dispatch.",
)


def output_path(path):
    path = path.resolve()
    require(path.parent == OUT.resolve() and path.parent.is_dir() and not path.exists(),
            "Use a fresh output directly in the Goal42 work folder")
    return path


def fixed_ref(path, digest):
    ref = bind(path)
    require(ref["sha256"] == digest, "Original proof changed: " + path.name)
    return ref


def inputs():
    scope, _, _ = prior.registration_inputs()
    return dict(scope=scope, original_R0=fixed_ref(R0, R0_SHA),
                fresh_R7=fixed_ref(BANK, BANK_SHA), earlier_contender=fixed_ref(CONTENDER, CONTENDER_SHA))


def sources():
    return [bind(path) for path in (Path(__file__), *prior.SOURCES)]


def register(output):
    return save_new(output_path(output), dict(
        schema=SCHEMA, status="exploratory_rule_sealed", recorded_at=now(),
        rule=RULE, inputs=inputs(), sources=sources(), easy_levels=list(EASY),
        human_rows_opened=False, held_outcomes_opened=False,
    ))


def first_trigger(rolling, gate=GATE, dwell=DWELL, threshold=THRESHOLD):
    """Return first (tick, leader, runner-up), preserving unordered pair identity in dwell."""
    earliest = None
    for left, right in combinations(range(3), 2):
        third = 3 - left - right
        left_counts, right_counts = rolling[left, gate:], rolling[right, gate:]
        minimum = np.minimum(left_counts, right_counts)
        qualifies = (minimum > threshold) & (minimum > rolling[third, gate:])
        edges = np.flatnonzero(np.diff(np.r_[False, qualifies, False]))
        for start, end in edges.reshape(-1, 2):
            start += dwell
            if start >= end:
                continue
            different = np.flatnonzero(left_counts[start:end] != right_counts[start:end])
            if not len(different):
                continue
            at = start + int(different[0])
            leader, runner = (left, right) if left_counts[at] > right_counts[at] else (right, left)
            candidate = (gate + int(at), leader, runner)
            if earliest is None or candidate[0] < earliest[0]:
                earliest = candidate
            break
    return earliest


def rolling_counts(counts):
    cumulative = counts.cumsum(axis=-1, dtype=np.int64)
    rolling = cumulative.copy()
    rolling[..., WINDOW:] -= cumulative[..., :-WINDOW]
    return rolling


def inspect(counts, choice, tick):
    require(counts.shape == (3, CLOCK) and counts.dtype.kind in "iu"
            and int(counts.min()) >= 0 and int(counts.max()) <= prior.RULE["population_size"],
            "Invalid archived pool counts")
    last = tick if tick >= 0 else CLOCK-1
    found = first_trigger(rolling_counts(counts[:, :last+1]))
    if found is None:
        return dict(choice=NEUTRAL.CLASSES[choice], choice_index=choice, commit_tick=tick, trigger=None)
    at, leader, runner = found
    return dict(choice=NEUTRAL.CLASSES[choice], choice_index=choice, commit_tick=tick,
                trigger=dict(tick=at, leader=leader, runner_up=runner,
                             early=(tick-at >= DWELL) if choice < 3 else None))


def archived_r3(refs, images):
    focal = {row["index"] for row in images}
    trajectories, anchors = {}, {}
    replay = NEUTRAL.raw_choice

    def capture(raw, selected, slot, row):
        choice, tick = replay(raw, selected, slot, row)
        idx, repeat = row["index"], row["repeat"]
        key = idx, repeat
        require(key not in trajectories, "An archived path appeared twice")
        trajectories[key] = dict(index=idx, repeat=repeat, physical=row["physical_native_path"],
                                 label=row["label"], noise=row["noise_level"],
                                 **inspect(raw["pool_counts"][slot], choice, tick))
        if idx in focal:
            anchors[key] = (None, raw["input_evidence"][slot].copy(), row["physical_native_path"], choice, tick)
        return choice, tick

    with (
        patch.object(NEUTRAL.Inventory, "__init__", FOCAL.inventory_repair.inventory_init),
        patch.object(NEUTRAL, "read_proof", FOCAL.schema_repair.compatible_read),
        patch.object(NEUTRAL, "raw_choice", capture),
    ):
        sample, decisions, proof = NEUTRAL.physical(refs)
    require(len(sample) == 150 and len(decisions) == len(trajectories) == 450
            and set(anchors) == {(i, r) for i in focal for r in range(3)},
            "Incomplete exact archived R3 scope")
    return trajectories, anchors, proof


def archived_r0(refs, lock):
    report = read(checked(lock["inputs"]["original_R0"]))
    require(not report["held_human_outcomes_read"] and report["exact_archived_images"] == 420,
            "Independent original R0 replay is required")
    fold = read(checked(refs["protocol"]))["tasks"]["3class"]["folds"]["source"][0]
    with np.load(checked(refs["frozen_inputs"]), allow_pickle=False) as frozen:
        owned = {int(i): (str(source), int(label), float(noise), rate)
                 for i, source, label, noise, rate in zip(
                     frozen["index"], frozen["source_ids"], frozen["labels"], frozen["noise"],
                     frozen["physical_additional_rates_Hz"], strict=True)}
    require(len(owned) == 420 and {r[0] for r in owned.values()} == set(fold["train_ids"]),
            "Original R0 ownTRAIN scope changed")
    by_batch = defaultdict(list)
    for row in report["per_path_attainable_ticks"]:
        by_batch[row["physical_path"]["batch"]].append(row)
    trajectories = {}
    for batch, rows in by_batch.items():
        prefix = f"human_outputs/batches/batch_{batch:04d}"
        files = report["exact_input_artifacts"]
        meta = read(checked(files[prefix+"/batch.json"]))
        with np.load(checked(files[prefix+"/activity.npz"]), allow_pickle=False) as raw:
            counts, clock, evidence = (raw[key] for key in ("pool_counts", "time_ms", "input_evidence"))
            gain = float(raw["gain_hz"])
        require(counts.shape == (20, 3, CLOCK) and meta["native_seed"] == NEUTRAL.SEED
                and meta["decision_readout_policy"] == NEUTRAL.bound.archive.POLICY
                and np.allclose(clock, np.arange(CLOCK)*prior.RULE["dt_ms"], atol=1e-8, rtol=0),
                "Original R0 clock, pool geometry, seed or readout changed")
        for row in rows:
            idx = row["index"]
            physical = row["physical_path"]
            slot = physical["slot"]
            source, label, noise, hz = owned[idx]
            item = meta["items"][slot]
            require(idx not in trajectories and physical["version"] == 1
                    and physical["seed"] == meta["native_seed"]
                    and (item["index"], item["source_id"], item["label"], item["noise_level"],
                         item["expected_slot"], item["repeat"]) == (idx, source, label, noise, slot, 0)
                    and (row["label"], row["noise"]) == (label, noise)
                    and np.allclose(gain*evidence[slot], hz, atol=1e-13, rtol=1e-15),
                    "Original R0 image, slot or sensory alignment changed")
            crossing = NEUTRAL.bound.archive.first_crossings(
                rolling_counts(counts[slot]), GATE, prior.RULE["dwell_elapsed_ticks"])
            require(crossing == row["original_gate_dwell_first_ticks"],
                    "Original R0 physical decision did not replay")
            choice = row["original_choice"]
            trajectories[idx] = dict(index=idx, repeat=0, physical=physical, label=label, noise=noise,
                                     **inspect(counts[slot], choice if choice >= 0 else 4,
                                               row["original_decision_tick"]))
    require(set(trajectories) == set(owned), "Missing exact R0 ownTRAIN paths")
    return trajectories


def exposure(rows):
    totals = Counter()
    for row in rows:
        trigger = row["trigger"]
        choice = row["choice_index"]
        correct = choice == row["label"]
        early = trigger is not None and trigger["early"] is True
        totals.update(dict(paths=1, correct=correct, omissions=choice >= 3, triggers=trigger is not None,
                           early=early, omitted_trigger=choice >= 3 and trigger is not None,
                           correct_early=correct and early,
                           correct_leader_early=correct and early and trigger["leader"] == choice,
                           early_dog_runner_other_winner=early and choice != DOG and trigger["runner_up"] == DOG,
                           early_dog_runner_winner_leader=early and choice != DOG
                           and trigger["runner_up"] == DOG and trigger["leader"] == choice))
    return dict(totals)


def summarize(trajectories):
    rows = list(trajectories.values())
    groups = sorted({(r["label"], r["noise"]) for r in rows})
    levels = sorted({r["noise"] for r in rows})
    return dict(total=exposure(rows),
                by_noise={str(n): exposure(r for r in rows if r["noise"] == n) for n in levels},
                by_class_noise={f"{NEUTRAL.CLASSES[c]}/{n}":
                                exposure(r for r in rows if (r["label"],r["noise"]) == (c,n))
                                for c,n in groups})


def run(registration, sha256, output):
    start, wall = process_time(), perf_counter()
    output = output_path(output)
    lock_ref = fixed_ref(registration, sha256)
    lock = read(checked(lock_ref))
    require(lock["schema"] == SCHEMA and lock["status"] == "exploratory_rule_sealed"
            and lock["rule"] == RULE and lock["inputs"] == inputs() and lock["sources"] == sources(),
            "Exploratory rule, bindings or assay source changed")
    _, refs, images = prior.registration_inputs()
    bank = read(checked(lock["inputs"]["fresh_R7"]))
    previous = read(checked(lock["inputs"]["earlier_contender"]))
    require(bank["status"] == "verified_exact_t11_focal_repeat_native_bank" and bank["version"] == 1
            and bank["science_paths"] == 70 and bank["technical_paths_counted"] == 0
            and not bank["held_outcomes_read"] and not bank["human_outcomes_read"]
            and previous["status"] == "exact_focal_contender_diagnostic_complete"
            and previous["bank"] == lock["inputs"]["fresh_R7"],
            "Independent exact focal bank proof changed")
    with reserve(WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        r0 = archived_r0(refs, lock)
        r3, anchors, proof = archived_r3(refs, images)
        with patch.object(prior, "inspect", inspect):
            r7, seeds = prior.fresh_traces(bank, images, anchors)
    by_index = {row["index"]: row for row in images}
    for (idx, _), row in r7.items():
        row.update(label=by_index[idx]["label"], noise=by_index[idx]["noise_level"])
    per_source = {im["source_id"]: exposure(row for (idx,_), row in r7.items() if idx == im["index"])
                  for im in images}
    return save_new(output, dict(
        schema=SCHEMA, status="fixed_detector_easy_exposure_rejected_native_dispatch", recorded_at=now(),
        registration=lock_ref, archive_proof=proof, fresh_seeds=seeds, original_seed=NEUTRAL.SEED,
        exact_owned_R0=summarize(r0), exact_archived_R3=summarize(r3), exact_focal_R7=summarize(r7),
        focal_R7_by_source=per_source, paths=dict(owned_R0=list(r0.values()), archived_R3=list(r3.values()),
                                               focal_R7=list(r7.values())),
        interpretation="Early Dog runner-up opportunities are diagnostic rather than guaranteed conversions. "
                       "The same blind rule reaches many baseline-correct easy leaders, including on the "
                       "full exact R0 bank. Keep t11 and decline this perturbation. Early R3/R7 and R0 "
                       "exposures are reported separately because R3/R0 share a seed and some paths.",
        human_rows_opened=False, held_outcomes_opened=False, human_fit_performed=False,
        new_native_paths=0, model_promoted=False, process_seconds=process_time()-start,
        wall_seconds=perf_counter()-wall,
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stage = parser.add_subparsers(dest="stage", required=True)
    stage.add_parser("register").add_argument("--output", type=Path, required=True)
    assay = stage.add_parser("run")
    assay.add_argument("--registration", type=Path, required=True)
    assay.add_argument("--sha256", required=True)
    assay.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    method = args.pop("stage")
    print((register if method == "register" else run)(**args))
