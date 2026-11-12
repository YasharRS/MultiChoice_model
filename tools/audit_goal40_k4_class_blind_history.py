"""Screen a class-blind history term on protected K4 W0 full choices."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import brentq

from tools import audit_goal39_k4_history as prior
from tools.audit_goal39_k4_w0_choice_support import jsd
from tools.cpu_fit_slots import reserve
from tools import goal39_k4_archive as archive

SCHEMA = "goal40_k4_class_blind_full_choice_history_v1"
OUT = archive.WORK / "pooled_human_fit_20261112_v40"
PRIOR = OUT.with_name("pooled_human_fit_20261112_v39") / "k4_frozen_sensory_history_01.json"
K = len(archive.CLASSES)
CELLS = K * len(archive.LEVELS)
PERMUTATIONS = 199
HISTORY_CAP = float(np.log(2.))
HISTORY_RIDGE = .01
SMOOTHING_BOUNDS = (1e-4, .75)
SMOOTHING_RIDGE = .001
TOL = 1e-12


def now():
    return datetime.now(timezone.utc).isoformat()


def sources():
    paths = (__file__, prior.__file__, archive.__file__, prior.probe.__file__, jsd.__code__.co_filename)
    return [archive.reference(Path(path)) for path in paths]


def save_new(path, report):
    archive.require(path.resolve().parent == OUT.resolve(), "Use the Goal40 work directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


def lock(output):
    earlier = archive.read(PRIOR)
    registration = archive.read(archive.bound(earlier["registration"]))
    archive.require(earlier["schema"] == prior.SCHEMA
                    and earlier["status"] == "ownTRAIN_history_screen_complete"
                    and earlier["held_outcomes_read"] is False
                    and earlier["result"]["gates"]["passes_shuffled_control"]
                    and not earlier["result"]["qualifies_bounded_native_followup"]
                    and registration["source"] == prior.code()
                    and registration["inputs"] == prior.inputs(), "Exact Goal39 precursor required")
    save_new(output, dict(
        schema=SCHEMA, status="locked_before_full_choice_scoring", source=sources(),
        precursor=archive.reference(PRIOR), precursor_registration=earlier["registration"],
        inputs=registration["inputs"], trials=registration["trials"], protocol=registration["protocol"],
        protected_native_bank_sha256=archive.BANK_SHA256, protected_native_endpoints_sha256=archive.ENDPOINTS_SHA256,
        scope="K4 original source_0 ownTRAIN, 560 exact presented images and 11,200 human choices.",
        folds="Cross the original three inner source groups and three deterministic subject groups. "
              "Each evaluation block has source and participants disjoint from its complementary fitting rows. "
              "Use only a chronologically adjacent previous displayed image in the same participant/block/session "
              "and on the same side of the inner source partition as the current image. No missing-trial relinking.",
        reference="The conditional choice shares from ten exact native W0 repeats are mixed with a "
                  "uniform four-choice vector using one symmetric train-fitted smoothing coefficient. "
                  "Fit that coefficient by full observed-choice log loss with fixed L2. "
                  "Tie/timeout shares stay exactly as measured; no invented reports on rejected paths.",
        candidate="Use the identical fitted reference plus one nonnegative ridge-regularized logit offset "
                  "for the previous displayed image's unique frozen W0 Hz winner. Fit the offset on full "
                  "human TRAIN choices. The same offset applies to all classes, images, and noise levels. "
                  "No true class, noise, previous human choice or participant ID enters the forecast function.",
        controls="Compare to the same zero-history reporter and show the uncalibrated protected W0 native shares. "
                 "For 199 null replicates refit the offset after circular rotations of admissible ranks "
                 "within subject, session, block and current class/noise, without moving unavailable history. "
                 "Class/noise are used only for grouping the null, splitting, and scoring.",
        gate="Positive pooled and all source-group wrong-option Brier gains and one-sided matched rotation "
             "p<=.05. Full six-outcome Brier must improve. Matched image and class/noise JSD, class/noise "
             "accuracy MAE and protocol pooled response bias must not increase. Reject shares must match exact W0.",
        smoothing_bounds=list(SMOOTHING_BOUNDS), smoothing_ridge=SMOOTHING_RIDGE,
        history_bound=[0., HISTORY_CAP], history_ridge=HISTORY_RIDGE, permutations=PERMUTATIONS, seed=0,
        limits="A conditional CPU reporting screen; positive result does not establish native input scaling, "
               "a full Wang fit, DT/RT/confidence, or out-of-cohort generalization. Probabilities never drive Wang.",
        held_outcomes_allowed=False, native_runs=0, recorded_at=now()))


def positive_root(derivative, low, high):
    if derivative(low) >= 0.:
        return float(low)
    if derivative(high) <= 0.:
        return float(high)
    return float(brentq(derivative, low, high, xtol=TOL))


def fit_smoothing(native, choices):
    picked = native[np.arange(len(choices)), choices]
    direction = 1. / K - picked

    def derivative(amount):
        return float(-np.mean(direction / (picked + amount * direction)) + SMOOTHING_RIDGE * amount)

    return positive_root(derivative, *SMOOTHING_BOUNDS)


def fit_history(prob, ranks, choices):
    active = np.flatnonzero(ranks >= 0)
    archive.require(active.size > 0, "The complementary fold has no admissible predecessor")
    selected = prob[active, ranks[active]]
    matches = choices[active] == ranks[active]

    def derivative(offset):
        multiplier = np.exp(offset)
        shifted = multiplier * selected / (1. + (multiplier - 1.) * selected)
        return float(np.sum(shifted - matches) / len(choices) + HISTORY_RIDGE * offset)

    return positive_root(derivative, 0., HISTORY_CAP)


def add_history(prob, ranks, offset):
    result = prob.copy()
    active = np.flatnonzero(ranks >= 0)
    result[active, ranks[active]] *= np.exp(offset)
    result[active] /= result[active].sum(axis=1, keepdims=True)
    return result


def wrong_brier(prob, labels, choices, eligible):
    rows = np.flatnonzero((labels != choices) & eligible)
    wrong_probs = prob[rows].copy()
    wrong_probs[np.arange(len(rows)), labels[rows]] = 0.
    wrong_probs /= wrong_probs.sum(axis=1, keepdims=True)
    loss = np.square(wrong_probs).sum(axis=1) + 1. - 2. * wrong_probs[np.arange(len(rows)), choices[rows]]
    return float(loss.sum()), len(rows)


def full_brier(prob, actual):
    return float(np.square(prob - actual).sum(axis=1).mean())


def summarizes(pred, actual, image_ids, cells, labels):
    _, image = np.unique(image_ids, return_inverse=True)
    image_pred = np.zeros((image.max() + 1, K + 2))
    image_actual = np.zeros_like(image_pred)
    np.add.at(image_pred, image, pred)
    np.add.at(image_actual, image, actual)
    cell_pred = np.stack([pred[cells == cell].mean(0) for cell in range(CELLS)])
    cell_actual = np.stack([actual[cells == cell].mean(0) for cell in range(CELLS)])
    diff = cell_pred - cell_actual
    true = np.arange(CELLS) // len(archive.LEVELS)
    archive.require(np.array_equal(true[cells], labels), "Class order changed in metric aggregation")
    return dict(
        six_outcome_brier=full_brier(pred, actual),
        image_choice_jsd=float(jsd(image_actual / archive.HUMANS_PER_IMAGE,
                                   image_pred / archive.HUMANS_PER_IMAGE).mean()),
        class_noise_choice_jsd=float(jsd(cell_actual, cell_pred).mean()),
        class_noise_accuracy_mae=float(np.abs(diff[np.arange(CELLS), true]).mean()),
        max_pooled_response_bias=float(np.abs(diff.mean(axis=0)[:K]).max()),
        maximum_cell_response_gap=float(np.abs(diff[:, :K]).max()),
        tie_fraction=float(pred[:, K].mean()), timeout_fraction=float(pred[:, K + 1].mean()),
    )


def score(data, stimuli, rows, previous, groups):
    winners = {idx: value[1] for idx, value in stimuli.items()}
    image_ids = np.array([row["image"] for row in rows])
    labels = np.array([row["true_label_vision"] for row in rows])
    choices = np.array([row["choice"] for row in rows])
    cells = labels * len(archive.LEVELS) + np.array([archive.LEVELS.index(row["noise"]) for row in rows])
    people = np.array([row["subject_id"] for row in rows])
    source_folds = prior.probe.inner_assignment(rows, "source", K)
    person_folds = prior.probe.inner_assignment(rows, "subject", K)
    sf = np.array([source_folds[row["source_id"]] for row in rows])
    pf = np.array([person_folds[person] for person in people])
    lookup = {idx: pos for pos, idx in enumerate(data["ids"])}
    positions = np.array([lookup[i] for i in image_ids])
    archive.require(set(lookup) == set(winners) and np.array_equal(labels, data["labels"][positions])
                    and np.array_equal(np.array([row["noise"] for row in rows]), data["noise"][positions])
                    and np.array_equal(np.array([row["source_id"] for row in rows]), data["sources"][positions]),
                    "Protected archived R10 rows do not match original trial chronology")
    native = data["native"][positions]
    acceptance = native[:, :K].sum(1)
    active = acceptance > 0.
    conditioned = np.divide(native[:, :K], acceptance[:, None],
                            out=np.full((len(rows), K), 1. / K), where=active[:, None])
    actual = np.eye(K + 2)[choices]
    base = native.copy()
    candidate = native.copy()
    coverage = np.zeros(len(rows), dtype=int)
    null = np.zeros(PERMUTATIONS)
    details = []
    rng = np.random.default_rng(0)
    for source_fold in range(3):
        for person_fold in range(3):
            learn = np.flatnonzero((sf != source_fold) & (pf != person_fold) & active)
            evaluation = np.flatnonzero((sf == source_fold) & (pf == person_fold))
            coverage[evaluation] += 1
            archive.require(set(image_ids[learn]).isdisjoint(image_ids[evaluation])
                            and set(people[learn]).isdisjoint(people[evaluation]), "Leaked source or person")
            train_rank = prior.select_rank(previous[learn], set(image_ids[learn]), winners)
            eval_rank = prior.select_rank(previous[evaluation], set(image_ids[evaluation]), winners)
            smoothing = fit_smoothing(conditioned[learn], choices[learn])
            train_prob = (1. - smoothing) * conditioned[learn] + smoothing / K
            base_prob = (1. - smoothing) * conditioned[evaluation] + smoothing / K
            offset = fit_history(train_prob, train_rank, choices[learn])
            fitted = add_history(base_prob, eval_rank, offset)
            np.testing.assert_array_equal(base_prob[eval_rank < 0], fitted[eval_rank < 0])
            base[evaluation, :K] = base_prob * acceptance[evaluation, None]
            candidate[evaluation, :K] = fitted * acceptance[evaluation, None]
            args = labels[evaluation], choices[evaluation], active[evaluation]
            reference_wrong, wrong_count = wrong_brier(base_prob, *args)
            candidate_wrong, _ = wrong_brier(fitted, *args)
            archive.require(wrong_count > 0, "Missing wrong choices in an inner fold")
            train_strata = prior.grouped_rotations(learn, groups, cells, train_rank)
            eval_strata = prior.grouped_rotations(evaluation, groups, cells, eval_rank)
            archive.require(train_strata and eval_strata, "Missing matched predecessor shuffle strata")
            for replicate in range(PERMUTATIONS):
                shuffle_train = prior.rotate(train_rank, train_strata, rng)
                shuffle_eval = prior.rotate(eval_rank, eval_strata, rng)
                shuffled_offset = fit_history(train_prob, shuffle_train, choices[learn])
                shuffled = add_history(base_prob, shuffle_eval, shuffled_offset)
                shuffled_wrong, _ = wrong_brier(shuffled, *args)
                null[replicate] += reference_wrong - shuffled_wrong
            details.append(dict(
                source_fold=source_fold, subject_fold=person_fold, fit_rows=len(learn), evaluated_rows=len(evaluation),
                fit_rows_with_history=int((train_rank >= 0).sum()),
                evaluated_rows_with_history=int((eval_rank >= 0).sum()), wrong_rows_scored=wrong_count,
                train_rotation_strata=len(train_strata), evaluation_rotation_strata=len(eval_strata),
                smoothing=smoothing, history_coefficient=offset,
                wrong_brier_improvement_sum=reference_wrong - candidate_wrong,
                wrong_brier_gain=(reference_wrong - candidate_wrong) / wrong_count,
                six_outcome_brier_gain=full_brier(base[evaluation], actual[evaluation])
                - full_brier(candidate[evaluation], actual[evaluation])))
            print(f"K4 completed source {source_fold + 1}/3, participant {person_fold + 1}/3", flush=True)
    archive.require((coverage == 1).all() and np.isfinite(candidate).all() and (candidate >= 0.).all(),
                    "Each TRAIN observation must be forecast exactly once")
    np.testing.assert_array_equal(base[:, K:], native[:, K:])
    np.testing.assert_array_equal(candidate[:, K:], native[:, K:])
    np.testing.assert_allclose(base.sum(1), 1., rtol=0., atol=TOL)
    np.testing.assert_allclose(candidate.sum(1), 1., rtol=0., atol=TOL)

    def grouped_gain(key):
        return [
            sum(r["wrong_brier_improvement_sum"] for r in details if r[key] == f)
            / sum(r["wrong_rows_scored"] for r in details if r[key] == f)
            for f in range(3)
        ]

    arguments = actual, image_ids, cells, labels
    raw_metrics, base_metrics, candidate_metrics = (summarizes(x, *arguments) for x in (native, base, candidate))
    wrong_count = sum(row["wrong_rows_scored"] for row in details)
    observed = sum(row["wrong_brier_improvement_sum"] for row in details) / wrong_count
    null /= wrong_count
    tail = float((1 + (null >= observed - TOL).sum()) / (1 + PERMUTATIONS))
    by_source = grouped_gain("source_fold")
    comparisons = ("image_choice_jsd", "class_noise_choice_jsd", "class_noise_accuracy_mae",
                   "max_pooled_response_bias")
    gates = dict(
        pooled_wrong_brier_improvement=observed > TOL, all_source_groups_positive=min(by_source) > TOL,
        passes_matched_predecessor_shuffle=tail <= .05,
        full_six_outcome_brier_improvement=base_metrics["six_outcome_brier"] - candidate_metrics["six_outcome_brier"] > TOL,
        no_new_rejects=True,
        **{f"no_regression_{key}": candidate_metrics[key] <= base_metrics[key] + TOL for key in comparisons},
    )
    return dict(
        ownTRAIN_rows=len(rows), ownTRAIN_images=len(stimuli), actual_native_paths=len(stimuli) * archive.NATIVE_REPEATS,
        original_adjacent_ownTRAIN_rows=int((previous >= 0).sum()),
        evaluation_rows_with_history=sum(r["evaluated_rows_with_history"] for r in details),
        conditional_wrong_rows_scored=wrong_count, rows_with_no_native_acceptance=int((~active).sum()),
        pooled_conditional_wrong_brier_gain=observed, by_source=by_source, by_subject=grouped_gain("subject_fold"),
        shuffled_gain_q95=float(np.quantile(null, .95)), shuffled_tail=tail, folds=details,
        raw_protected_W0=raw_metrics, matched_no_history=base_metrics, class_blind_history=candidate_metrics,
        gates=gates, qualifies_bounded_native_followup=all(gates.values()),
    )


def run(registration, digest, output):
    archive.require(output.resolve().parent == OUT.resolve() and not output.exists(), "Use a fresh Goal40 report")
    ref = archive.reference(registration)
    spec = archive.read(archive.bound(ref, digest))
    archive.require(spec["schema"] == SCHEMA and spec["status"] == "locked_before_full_choice_scoring"
                    and spec["source"] == sources() and spec["inputs"] == prior.inputs()
                    and spec["held_outcomes_allowed"] is False, "Exact prospective lock required")
    earlier = archive.read(archive.bound(spec["precursor"]))
    archive.require(earlier["registration"] == spec["precursor_registration"], "Prior history lock changed")
    archive.bound(spec["precursor_registration"])
    with reserve(archive.WORK / "cpu_fit_slots", timeout=120):
        start = process_time()
        data = archive.load()
        archive.require(data["provenance"]["trials"] == spec["trials"]
                        and data["provenance"]["protocol"] == spec["protocol"]
                        and data["provenance"]["native_bank"]["sha256"] == spec["protected_native_bank_sha256"]
                        and data["provenance"]["native_endpoints"]["sha256"] == spec["protected_native_endpoints_sha256"],
                        "Exact protected chronological reference required")
        train, stimuli = prior.evidence(spec)
        rows, previous, groups = prior.read_trials(archive.bound(spec["trials"]), train, stimuli)
        result = score(data, stimuli, rows, previous, groups)
        elapsed = process_time() - start
    save_new(output, dict(schema=SCHEMA, status="ownTRAIN_class_blind_full_choice_screen_complete",
                          registration=ref, result=result, process_cpu_seconds=elapsed,
                          held_outcomes_read=False, native_runs=0, raw_human_upload=False, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    register_parser = sub.add_parser("register")
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--registration", type=Path, required=True)
    run_parser.add_argument("--sha256", required=True)
    for item in (register_parser, run_parser):
        item.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "register":
        lock(args.output)
    else:
        run(args.registration, args.sha256, args.output)
    print(archive.reference(args.output))

