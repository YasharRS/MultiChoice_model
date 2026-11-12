"""Bound archived K3 second-bin response capacity under exact source-group guards."""

from argparse import ArgumentParser
from itertools import islice, product
from math import prod
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import rel_entr

from tools import audit_goal44_k3_second_bin_balance as paired
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal44_k3_second_bin_exact_source_capacity_v1"
PRIOR = paired.original.OUT / "k3_second_bin_balance_01.json"
PRIOR_SHA = "a92a8f9c77cee050dc66db9ad2f3cc4685692c3633c42b594f4a0d3d37834674"
BATCH = 4096
STATE_CAP = 2_000_000
TOL = paired.original.TOL


def design():
    prior = paired.original.frozen.fixed(PRIOR, PRIOR_SHA)
    previous = read(checked(prior))
    require(previous["analysis"]["all_group_qualified_patterns"] == 0
            and not previous["outer_held_outcomes_opened"], "Prior opposite-sign archive check required")
    lock = read(checked(previous["registration"]))
    return dict(schema=SCHEMA, status="locked_before_exact_source_capacity",
                prior=prior, prior_registration=previous["registration"],
                first_bin_lock=lock["prior_registration"], source=bind(__file__),
                scope="Original 150-image ownTRAIN pilot and three sealed archived center/plus/minus R3 arms. "
                      "No held or raw human rows. Replay common first-bin silence, clock, seed, slot and selective "
                      "prefix equality. Allow arbitrary image-specific arm choices only inside the prior 26 "
                      "active-second-bin eligibility set, with one arm for all three repeats per image.",
                bound="This relaxed oracle may depend on true labels or any observed outcomes. It is not a "
                      "deployable rule. For each original source group drop assignments losing any easy-correct "
                      "path, then deduplicate identical vectors of three outcomes per image. Exhaustively "
                      "enumerate and protect original source-group JSD, accuracy MAE, max bias, ties and omissions. "
                      "Report the maximum added focal Cow92 Dog among source-feasible assignments. If positive, "
                      "test pooled guards using the exact cross-product of distinct feasible group contingency "
                      "tables, including positive focal gain and strict pooled improvement over center and noise-only.",
                safety="If any source-group product exceeds the declared computational cap, report group sizes "
                       "only. A capped pooled cross-product does not imply impossibility.",
                numerical_tolerance=TOL, enumeration_batch=BATCH, exact_state_cap=STATE_CAP)


def cell_index(labels, noise):
    levels = paired.original.archive.neutral.LEVELS
    return np.array([levels.index(level) * 3 + label for level, label in zip(noise, labels, strict=True)])


def group_problem(schedules, targets, group):
    mask = np.ones(len(schedules["labels"]), dtype=bool) if group is None else schedules["groups"] == group
    y, noise, human = (values[mask] for values in (schedules["labels"], schedules["noise"], targets))
    center, plus, minus = schedules["outcomes"][:, mask]
    eligibility = schedules["eligible"][mask]
    cells = cell_index(y, noise)
    sizes = np.bincount(cells, minlength=15)
    require(len(sizes) == 15 and np.all(sizes > 0), "Original 15-cell scope changed")
    human_totals = np.zeros((15, 5))
    np.add.at(human_totals[:, :3], cells, human)
    options = []
    center_counts = np.zeros((15, 5), dtype=np.int16)
    for i, cell in enumerate(cells):
        counts = np.bincount(center[i], minlength=5)
        center_counts[cell] += counts
        if not eligibility[i]:
            continue
        alternatives = {}
        easy_correct = (noise[i] <= .74) & (center[i] == y[i])
        for outcomes in (center[i], plus[i], minus[i]):
            if np.any(easy_correct & (outcomes != center[i])):
                continue
            vector = np.bincount(outcomes, minlength=5)
            alternatives[tuple(outcomes)] = vector
        require(tuple(center[i]) in alternatives, "Center must preserve every easy-correct path")
        if len(alternatives) > 1:
            options.append((cell, np.stack(list(alternatives.values())).astype(np.int16) - counts))
    return dict(cells=cells, sizes=sizes, human=human, human_totals=human_totals, options=options,
                center=center, center_counts=center_counts, noise=noise, labels=y)


def metrics(counts, problem):
    sizes = problem["sizes"]
    human = problem["human_totals"] / sizes[:, None]
    native = counts / (3 * sizes[:, None])
    middle = (human + native) / 2
    divergence = (rel_entr(human, middle) + rel_entr(native, middle)).sum(axis=-1) / (2 * np.log(2))
    classes = np.arange(15) % 3
    accuracy_error = np.abs((human - native)[..., np.arange(15), classes]).mean(axis=-1)
    pooled_native = counts.sum(axis=-2) / (3 * sizes.sum())
    pooled_human = problem["human_totals"].sum(axis=0) / sizes.sum()
    bias = np.abs(pooled_native[..., :3] - pooled_human[:3]).max(axis=-1)
    return np.stack((divergence.mean(axis=-1), accuracy_error, bias, pooled_native[..., 3], pooled_native[..., 4]),
                    axis=-1)


def baseline(problem, margins):
    exact = paired.original.archive.grouped_native(problem["human"], np.eye(5)[problem["center"]].mean(1),
                                                   problem["labels"], problem["noise"], margins)
    observed = metrics(problem["center_counts"], problem)
    np.testing.assert_allclose(observed, [exact[k] for k in paired.ENDPOINTS], atol=3e-15, rtol=0)
    return observed


def summarize(problem):
    return dict(switchable_images=len(problem["options"]),
                choices_per_switchable_image=[len(v) for _, v in problem["options"]],
                total_response_assignments=prod(len(v) for _, v in problem["options"]))


def cutoff_batches(iterator):
    while batch := list(islice(iterator, BATCH)):
        yield batch


def feasible_group(problem, margins):
    options = problem["options"]
    selections = product(*(range(len(v)) for _, v in options))
    base = baseline(problem, margins)
    passed, states = 0, set()
    for batch in cutoff_batches(selections):
        assignment = np.array(batch, dtype=int)
        counts = np.broadcast_to(problem["center_counts"], (len(batch), 15, 5)).copy()
        for j, (cell, changes) in enumerate(options):
            counts[:, cell] += changes[assignment[:, j]]
        accepted = counts[np.all(metrics(counts, problem) <= base + TOL, axis=-1)]
        passed += len(accepted)
        states.update(arr.tobytes() for arr in accepted)
    require(states and problem["center_counts"].tobytes() in states, "Lost center feasible witness")
    return passed, np.array([np.frombuffer(raw, dtype=np.int16).reshape(15, 5) for raw in sorted(states)])


def pooled_check(problem, group_tables, focal, margins, prior):
    base = baseline(problem, margins)
    target = np.array([prior["analysis"]["no_image"][k] for k in paired.ENDPOINTS])
    cap = prod(len(x) for x in group_tables)
    if cap > STATE_CAP:
        return dict(status="cross_product_not_enumerated_under_cap", combinations=cap)
    counts_passing = 0
    focal_eligible = 0
    maximum = 0
    limit = np.minimum(base, target)[:2]
    for batch in cutoff_batches(product(*group_tables)):
        histograms = np.array(batch, dtype=np.int16).sum(axis=1, dtype=np.int16)
        gains = histograms[:, focal, 1] - problem["center_counts"][focal, 1]
        estimates = metrics(histograms, problem)
        ok = (gains > 0) & np.all(estimates <= base + TOL, axis=-1)
        focal_eligible += int((gains > 0).sum())
        ok &= np.all(estimates[:, :2] < limit - TOL, axis=-1)
        counts_passing += int(ok.sum())
        maximum = max(maximum, int(gains[ok].max(initial=0)))
    return dict(status="exact_cross_product_checked", combinations=cap, combinations_adding_focal=focal_eligible,
                qualified_pooled_combinations=counts_passing, maximum_qualified_focal_gain=maximum)


def run(registration, digest, output):
    cpu, wall = process_time(), perf_counter()
    output = paired.original.fresh(output)
    lock_ref = paired.original.frozen.fixed(registration, digest)
    lock = read(checked(lock_ref))
    require({k: v for k, v in lock.items() if k != "recorded_at"} == design(), "Capacity lock changed")
    with reserve(paired.original.frozen.WORK / "cpu_fit_slots", timeout=45):
        prior = read(checked(lock["prior"]))
        first = read(checked(lock["first_bin_lock"]))
        images, arms, margins = paired.exact_profiles(first)
        schedules = paired.exact_schedules(first["protected"], images, arms)
        targets = paired.original.frozen.own_train_targets(first["protected"]["sealed_ownTRAIN_counts"],
            schedules["all_ids"], schedules["all_groups"], schedules["folds"])[schedules["positions"]]
        focal = int(cell_index([0], [.92])[0])
        groups = [group_problem(schedules, targets, g) for g in (0, 1, 2)]
        sizes = [summarize(g) for g in groups]
        summary = dict(group_sizes=sizes)
        if any(g["total_response_assignments"] > STATE_CAP for g in sizes):
            summary.update(status="group_enumeration_not_started_under_cap", maximum_focal_gain=None)
        else:
            summary["group_feasibility"] = []
            tables = []
            for group in groups:
                passed, feasible = feasible_group(group, margins)
                maximum = int(feasible[:, focal, 1].max() - group["center_counts"][focal, 1])
                summary["group_feasibility"].append(dict(feasible_assignments=passed,
                    distinct_feasible_contingency_tables=len(feasible), maximum_focal_gain=maximum))
                tables.append(feasible)
            maximum = sum(g["maximum_focal_gain"] for g in summary["group_feasibility"])
            summary.update(status="exact_source_groups_checked", maximum_focal_gain=maximum)
            if maximum:
                summary["pooled"] = pooled_check(group_problem(schedules, targets, None), tables, focal, margins, prior)
            else:
                summary["pooled"] = dict(status="no_positive_focal_gain_can_pass_source_guards",
                                         qualified_pooled_combinations=0)
    return save_new(output, dict(schema=SCHEMA, status="verified_optimistic_archived_capacity",
        registration=lock_ref, analysis=summary, raw_human_rows_opened=False, outer_held_outcomes_opened=False,
        deployable_cutoff_selected=False, new_native_paths=0, process_seconds=process_time()-cpu,
        wall_seconds=perf_counter()-wall, recorded_at=now()))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    registration, execution = sub.add_parser("register"), sub.add_parser("run")
    for command in (registration, execution):
        command.add_argument("--output", type=Path, required=True)
    execution.add_argument("--registration", type=Path, required=True)
    execution.add_argument("--digest", required=True)
    args = vars(cli.parse_args())
    if args.pop("action") == "register":
        print(save_new(paired.original.fresh(args["output"]), dict(**design(), recorded_at=now())))
    else:
        print(run(**args))

