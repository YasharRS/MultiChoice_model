"""Isolate four-choice rival identity using a fixed conditional TRAIN estimator."""

from argparse import ArgumentParser
from pathlib import Path
from time import process_time

from tools import audit_goal39_image_choice_localization as grouped
from tools import audit_goal39_human_image_signal as human
from tools import audit_goal39_k3_regional_increment as kernels
from tools import goal39_k4_archive as archive

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal40_K4_conditioned_rival_signal_v1"
OUT = grouped.WORK / "pooled_human_fit_20261112_v40"
TASK = archive.TASK
STAGES = ("Conv3_RFF", "sensory_Hz")
BASE = "class_noise"
PSEUDO = .5
SOURCE_FILES = tuple(Path(m) for m in
                     (__file__, grouped.__file__, human.__file__, kernels.__file__, archive.__file__))


def registration(output):
    require(output.resolve().parent == OUT.resolve() and not output.exists(), "Use a fresh Goal40 output")
    start = process_time()
    execution = read(grouped.ROOT / "research/GOAL39_EXECUTION_20261112.json")
    original = execution["references"]["image_choice_localization_01"]
    ref = read(checked(original))
    require(ref["status"] == "ownTRAIN_image_association_complete" and not ref["held_outcomes_read"],
            "Require the original choice localization")
    stage = ref["tasks"][TASK]
    require(stage["images"] == 560 and stage["provenance"]["train_signature"] == archive.TRAIN_SIGNATURE
            and stage["provenance"]["mapping"]["sha256"] == archive.MAPPING_SHA256,
            "Require exact protected W0 and source_0 ownTRAIN")
    rng = np.random.default_rng(0)
    splits = [rng.permutation(20).tolist() for _ in range(20)]
    return save_new(output, dict(
        schema=SCHEMA, status="locked_before_scoring", source_files=[bind(p) for p in SOURCE_FILES],
        original=original, provenance=stage["provenance"], stages=list(STAGES),
        images=560, original_human_rows=11200, holdout="No original source_0 outer-held human outcomes.",
        fitting="Within each true class and complementary source folds, fit the three wrong-option fractions "
                "directly. Residual is relative to .5-smoothed class/noise conditional counts. "
                "Each image is weighted by its human wrong count; ridge is fixed to 1 with the existing "
                "train-centered and standardized linear kernel. Clip negative predictions, then sum to one.",
        primary="Wrong-response-mass-weighted conditional Brier. Refit for 499 unchanged whole-source-profile "
                "shuffles within original class and inner fold. Report Holm across the two frozen stages.",
        sensitivity="Twenty fixed 10/10 person splits in both directions, training and scoring on complementary "
                    "sources and different people. These overlapping splits are descriptive.",
        gates="Positive pooled and all-three-fold gains over class/noise in both primary and person-split "
              "assays, Holm tail at most .05 and no worsening of the already recorded difficulty Brier. "
              "No class label would be available to a future deployed connector.",
        participant_half_orders=splits, pseudo=PSEUDO, permutations=grouped.PERMUTATIONS,
        targets_opened=False, held_outcomes_allowed=False,
        registration_process_seconds=process_time()-start, recorded_at=now()))


def operators(features, labels, cells, inner):
    for label in range(4):
        options = np.flatnonzero(np.arange(4) != label)
        for fold in range(3):
            train = np.flatnonzero((labels == label) & (inner != fold))
            test = np.flatnonzero((labels == label) & (inner == fold))
            train_cell = (cells[train, None] == cells[None, train]).astype(float)
            test_cell = (cells[test, None] == cells[None, train]).astype(float)
            require((test_cell.sum(1) > 0).all(), "Complementary source stratum missing")
            train_cell /= train_cell.sum(1, keepdims=True)
            test_cell /= test_cell.sum(1, keepdims=True)
            matrices = {name: kernels.normalized_kernels(features[name], train, test, test_cell, train_cell)
                        for name in STAGES}
            yield fold, train, test, options, train_cell, test_cell, matrices


def normalized_counts(counts):
    return (counts + PSEUDO) / (counts.sum(1, keepdims=True) + counts.shape[1] * PSEUDO)


def evaluate(cached, learn, valid):
    errors = {name: np.zeros(3) for name in (BASE, *STAGES)}
    masses = np.zeros(3)
    for fold, train, test, options, train_cell, test_cell, matrices in cached:
        counts = learn[train][:, options]
        held_counts = valid[test][:, options]
        mass, held_mass = counts.sum(1), held_counts.sum(1)
        fit = mass > 0
        require(fit.any(), "No wrong-response observations in a complementary class")
        target = counts[fit] / mass[fit, None]
        observed = np.divide(held_counts, held_mass[:, None], out=np.zeros_like(held_counts, dtype=float),
                             where=held_mass[:, None] > 0)
        start = normalized_counts(train_cell @ counts)
        baseline = normalized_counts(test_cell @ counts)
        masses[fold] += held_mass.sum()
        errors[BASE][fold] += np.sum(held_mass[:, None] * (observed - baseline) ** 2)
        for name, (gram, cross) in matrices.items():
            system = gram[np.ix_(fit, fit)].copy()
            system.flat[::len(system)+1] += grouped.RIDGE * mass[fit].mean() / mass[fit]
            coefficients = solve(system, target - start[fit], assume_a="pos")
            p = np.maximum(baseline + cross[:, fit] @ coefficients, 0.)
            total = p.sum(1, keepdims=True)
            p = np.divide(p, total, out=baseline.copy(), where=total > 0.)
            errors[name][fold] += np.sum(held_mass[:, None] * (observed - p) ** 2)
    require(np.all(masses > 0), "Every source fold must contain wrong responses")
    return errors, masses


def collect(cached, pairs):
    errors = {name: [] for name in (BASE, *STAGES)}
    masses = []
    for learn, valid in pairs:
        values, mass = evaluate(cached, learn, valid)
        for name in errors:
            errors[name].append(values[name])
        masses.append(mass)
    return {name: np.asarray(values) for name, values in errors.items()}, np.asarray(masses)


def comparison(errors, masses, *, shuffled):
    result = {}
    limit = 1 if shuffled else len(masses)
    for name in STAGES:
        base, arm, weight = errors[BASE][:limit], errors[name][:limit], masses[:limit]
        delta = errors[BASE] - errors[name]
        report = dict(base_Brier=float(base.sum()/weight.sum()), stage_Brier=float(arm.sum()/weight.sum()),
                      pooled_gain=float((base-arm).sum()/weight.sum()),
                      fold_gains=((base-arm).sum(0)/weight.sum(0)).tolist())
        if shuffled:
            gains = delta.sum(1)/masses.sum(1)
            report["shuffle_tail"] = float((1+np.count_nonzero(gains[1:] >= gains[0]))/len(gains))
        else:
            report["positive_split_directions"] = int(np.count_nonzero(delta.sum(1)>0.))
            report["directions"] = len(masses)
        result[name] = report
    if shuffled:
        previous = 0.
        for i, name in enumerate(sorted(result, key=lambda k: result[k]["shuffle_tail"])):
            previous = max(previous, min(1., (len(result)-i)*result[name]["shuffle_tail"]))
            result[name]["holm_tail"] = previous
    return result


def run(lock_path, digest, output):
    require(output.resolve().parent == OUT.resolve() and not output.exists(), "Use a fresh Goal40 output")
    start = process_time()
    lock_ref = bind(lock_path)
    lock = read(checked(lock_ref))
    require(lock_ref["sha256"] == digest and lock["schema"] == SCHEMA and lock["status"] == "locked_before_scoring"
            and lock["source_files"] == [bind(p) for p in SOURCE_FILES] and not lock["held_outcomes_allowed"],
            "Exact prospective lock required")
    original = read(checked(lock["original"]))["tasks"][TASK]
    opened = False
    try:
        with reserve(grouped.WORK/"cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
            opened = True
            data = archive.load()
            require(data["provenance"] == lock["provenance"], "Original W0 identity changed")
            features, _, labels, cells, inner, blocks = grouped.prepare(data, 4, 560)
            fold = read(checked(data["provenance"]["protocol"]))["tasks"][TASK]["folds"]["source"][0]
            people = human.responses(checked(data["provenance"]["trials"]), TASK, data["ids"], data["sources"],
                                     data["noise"], labels, set(fold["train_ids"]))
            np.testing.assert_array_equal(people.sum(0), data["full"])
            require(people.shape == (20, 560, 4), "Original ownTRAIN participants do not match")
            cached = list(operators(features, labels, cells, inner))
            shuffled = grouped.permutations(blocks, len(labels))
            require(np.all(cells[shuffled] == cells[None,:]) and np.all(inner[shuffled] == inner[None,:]),
                    "Whole-source shuffle escaped original strata")
            whole = data["full"][shuffled]
            primary = comparison(*collect(cached, zip(whole, whole, strict=True)), shuffled=True)
            pairs = []
            for order in lock["participant_half_orders"]:
                a, b = people[order[:10]].sum(0), people[order[10:]].sum(0)
                pairs.extend(((a,b), (b,a)))
            split = comparison(*collect(cached, pairs), shuffled=False)
        eligibility = {}
        for name in STAGES:
            a, b = primary[name], split[name]
            difficulty = original["stages"][name]["difficulty"]
            eligibility[name] = dict(difficulty_nonworse_than_class_noise=difficulty["probe_loss"] <= difficulty["baseline_loss"],
                pooled_and_grouped_primary=min(a["pooled_gain"], *a["fold_gains"]) > 0. and a["holm_tail"] <= .05,
                pooled_and_grouped_disjoint_people=min(b["pooled_gain"], *b["fold_gains"]) > 0.)
        return save_new(output, dict(schema=SCHEMA,status="ownTRAIN_diagnostic_complete", registration=lock_ref,
            images=560, human_rows=11200, primary=primary, disjoint_people=split, eligibility=eligibility,
            supported_stages=[name for name, gate in eligibility.items() if all(gate.values())],
            ownTRAIN_targets_opened=True, held_outcomes_read=False, new_native_paths=0, gpu_jobs=0,
            process_seconds=process_time()-start, recorded_at=now()))
    except Exception as error:
        save_new(output, dict(schema=SCHEMA,status="execution_failed",registration=lock_ref,error_type=type(error).__name__,
            error=str(error), ownTRAIN_targets_opened=opened, held_outcomes_read=False, new_native_paths=0,
            process_seconds=process_time()-start, recorded_at=now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action",required=True)
    register = actions.add_parser("register")
    score = actions.add_parser("run")
    score.add_argument("--registration",type=Path,required=True)
    score.add_argument("--sha256",required=True)
    for action in (register,score):
        action.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    print(registration(args.output) if args.action=="register" else run(args.registration,args.sha256,args.output))

