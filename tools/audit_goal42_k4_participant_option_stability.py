"""Screen stable option-selective wrong choices using only original K4 source_0 ownTRAIN."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal41_k4_reciprocal_human_reliability as prior
import numpy as np


OUT = prior.archive.WORK / "pooled_human_fit_20261112_v42"
SCHEMA = "goal42_K4_option_selective_participant_stability_v1"
PRIOR_SHA = "e9c71e465334f78416dadddb8714bc0a09a58b95e4dc95d26fd696437c91182d"
SEED = 0
SHUFFLES = 499
BOOTSTRAPS = 200
PSEUDO_PER_ALTERNATIVE = .5
PREFERENCE_SHRINK = 5.


def fresh(path):
    path = Path(path).resolve()
    prior.require(path.parent == OUT.resolve() and not path.exists(), "Use a fresh Goal42 output")
    return path


def design():
    ref = prior.bind(prior.OUT / "k4_reciprocal_human_reliability_registration_01.json")
    original = prior.read(prior.archive.bound(ref, PRIOR_SHA))
    prior.require(original["schema"] == prior.SCHEMA and original["targets_opened"] is False
                  and original["held_outcomes_allowed"] is False, "Original preregistered K4 protocol required")
    refs = original["inputs"]
    ids, sources, labels, noise, cells, groups, train, _, focal = prior.original_design(refs)
    prior.require(len(train) == 112 and len(ids) == 560 and all(len(x) == 28 for x in focal),
                  "Original source_0 support differs")
    lock = dict(
        schema=SCHEMA, status="locked_before_targets", task=prior.archive.TASK, context="source_0",
        source_files=[prior.bind(path) for path in (Path(__file__), *prior.SOURCES)],
        original_design=ref, protocol=refs["protocol"], trials=refs["trials"],
        train_signature=prior.archive.TRAIN_SIGNATURE, images=560, sources=112, participants=20,
        pooled_choice_observations=11200, focal_choice_observations=1120,
        folds="Original 3 inner source groups; all noise versions of a source stay in its group. "
              "Compute each training profile from the other two groups.",
        conditioning="Wrong trials only. In each training complement, estimate a single pooled conditional "
                     "wrong-option distribution for each true-class/noise cell. Hold it fixed for both "
                     "groups, every person and all shuffles. The true category is excluded.",
        pooled_statistic="For each known participant sum observed minus expected wrong-option counts "
                         "over training cells. Divide by training wrong count plus shrinkage. On the "
                         "evaluation group, take the dot product with observed-minus-expected wrong-option "
                         "indicators. Aggregate over folds and divide by total evaluation wrong count.",
        focal_statistic="At .92 noise and each focal true class, contrast training preference for its "
                        "reciprocal rival versus the average of the other two wrong options. Multiply by "
                        "evaluation wrong-trial reciprocal indicator minus its pooled conditional probability.",
        focal_directions=[prior.names(*pair) for pair in prior.FOCAL],
        pseudocount_per_alternative=PSEUDO_PER_ALTERNATIVE, preference_shrink=PREFERENCE_SHRINK,
        shuffles=SHUFFLES, seed=SEED, bootstraps=BOOTSTRAPS,
        null="Shuffle entire 4-option preference vectors between participants within each of four "
             "rank-based strata of five participants, defined by total ownTRAIN wrong count. Keep the "
             "same mapping across groups, options and focal directions. All evaluation counts and "
             "pooled cell probabilities remain fixed. One-sided descriptive shuffle tails.",
        uncertainty="200 two-way participant/source bootstrap draws of fixed evaluation contributions. "
                    "Preserve participant wrong-count strata and source class/group strata and all five "
                    "noise variants. Percentile intervals condition on the estimated training profiles.",
        gate="Positive pooled and each of three source-group alignments with shuffle tail <= .05, "
             "and separately positive alignments overall and in every group for both focal directions "
             "with Holm-adjusted shuffle tail <= .05. An association only justifies a synthetic "
             "mechanism control, not a native fit, personalized model, or GPU dispatch.",
        targets_opened=False, held_outcomes_allowed=False, new_native_paths=0, raw_human_uploaded=False,
    )
    return lock, (ids, sources, labels, noise, cells, groups, train, focal)


def participant_profiles(choices, labels, cells, groups):
    """Return conditional deviations in each training/evaluation split; no optimization."""
    allowed = ~np.eye(4, dtype=bool)[labels]
    wrong_indicators = choices * allowed
    wrong_trials = wrong_indicators.sum(axis=2)
    preferences, residuals = [], []
    for fold in prior.FOLDS:
        train = groups != fold
        pooled = np.empty_like(allowed, dtype=float)
        for cell in np.unique(cells):
            mask = cells == cell
            indices = mask & train
            prior.require(indices.any(), "Missing complementary training cell")
            count = wrong_indicators[:, indices].sum(axis=(0, 1))
            pseudo = PSEUDO_PER_ALTERNATIVE * allowed[np.flatnonzero(mask)[0]]
            pooled[mask] = (count + pseudo) / (count + pseudo).sum()
        residual = wrong_indicators - wrong_trials[:, :, None] * pooled
        preference = residual[:, train].sum(axis=1) / (wrong_trials[:, train].sum(axis=1, keepdims=True)
                                                       + PREFERENCE_SHRINK)
        np.testing.assert_allclose(preference.sum(1), 0., atol=1e-12, rtol=0.)
        preferences.append(preference)
        residuals.append(residual)
    return preferences, residuals, wrong_trials


def design_resampling(wrong, sources, labels, groups):
    order = np.argsort(wrong.sum(axis=1), kind="stable")
    strata = order.reshape(4, 5)
    rng = np.random.default_rng(SEED)
    permutations = np.tile(np.arange(len(order)), (SHUFFLES + 1, 1))
    people_weights = np.zeros((BOOTSTRAPS, len(order)), dtype=int)
    for members in strata:
        for row in permutations[1:]:
            row[members] = rng.permutation(members)
        picks = rng.choice(members, (BOOTSTRAPS, len(members)), replace=True)
        people_weights += np.eye(len(order), dtype=int)[picks].sum(axis=1)
    _, source = np.unique(sources, return_inverse=True)
    source_weights = np.zeros((BOOTSTRAPS, len(np.unique(source))), dtype=int)
    for fold in prior.FOLDS:
        for label in range(4):
            members = np.unique(source[(groups == fold) & (labels == label)])
            picks = rng.choice(members, (BOOTSTRAPS, len(members)), replace=True)
            source_weights += np.eye(source_weights.shape[1], dtype=int)[picks].sum(axis=1)
    np.testing.assert_array_equal(people_weights.sum(1), np.full(BOOTSTRAPS, len(order)))
    np.testing.assert_array_equal(source_weights.sum(1), np.full(BOOTSTRAPS, source_weights.shape[1]))
    return permutations, people_weights, source_weights[:, source]


def evaluate(choices, labels, cells, groups, sources, focal):
    preferences, residuals, wrong = participant_profiles(choices, labels, cells, groups)
    shuffle, people_weights, source_weights = design_resampling(wrong, sources, labels, groups)
    scans = [("pooled", np.arange(len(labels)), None, None)]
    scans.extend((prior.names(label, rival), positions, label, rival)
                 for (label, rival), positions in zip(prior.FOCAL, focal, strict=True))
    results = {}
    for name, indices, label, rival in scans:
        contributions = np.zeros(wrong.shape)
        shuffle_numerator = np.zeros(len(shuffle))
        wrong_total = int(wrong[:, indices].sum())
        by_group = []
        for fold in prior.FOLDS:
            test = indices[groups[indices] == fold]
            preference, residual = preferences[fold], residuals[fold][:, test]
            if rival is None:
                observed = np.einsum("pk,pik->pi", preference, residual)
                shuffled = np.einsum("spk,pk->s", preference[shuffle], residual.sum(axis=1))
            else:
                alternatives = [k for k in range(4) if k not in (label, rival)]
                contrast = preference[:, rival] - preference[:, alternatives].mean(axis=1)
                observed = contrast[:, None] * residual[:, :, rival]
                shuffled = np.einsum("sp,p->s", contrast[shuffle], residual[:, :, rival].sum(axis=1))
            np.testing.assert_allclose(shuffled[0], observed.sum(), atol=1e-12, rtol=0.)
            count = int(wrong[:, test].sum())
            prior.require(count > 0, "No wrong responses in a focal source group")
            contributions[:, test] = observed
            shuffle_numerator += shuffled
            by_group.append(dict(source_group=fold, wrong_trials=count, alignment=float(observed.sum()/count)))
        score = shuffle_numerator[0] / wrong_total
        null = shuffle_numerator[1:] / wrong_total
        boot_num = np.einsum("bp,bi,pi->b", people_weights, source_weights, contributions)
        boot_den = np.einsum("bp,bi,pi->b", people_weights, source_weights[:, indices], wrong[:, indices])
        prior.require(np.all(boot_den > 0), "Bootstrap draw lacks wrong trials")
        results[name] = dict(
            descriptive=dict(alignment=float(score), wrong_trials=wrong_total, by_group=by_group),
            shuffle=dict(tail=float((1 + np.count_nonzero(null >= score)) / len(shuffle)),
                         null_95=float(np.quantile(null, .95)), null_median=float(np.median(null))),
            fixed_profile_bootstrap=dict(percentile_95=np.quantile(boot_num/boot_den, [.025, .975]).tolist()),
        )
    focal_names = sorted((name for name, *_ in scans[1:]), key=lambda key: results[key]["shuffle"]["tail"])
    running = 0.
    for index, name in enumerate(focal_names):
        running = max(running, min(1., (len(focal_names) - index) * results[name]["shuffle"]["tail"]))
        results[name]["shuffle"]["holm_tail"] = running
    for row in results.values():
        descriptive, null = row["descriptive"], row["shuffle"]
        row["passes"] = (descriptive["alignment"] > 0.
                         and all(block["alignment"] > 0. for block in descriptive["by_group"])
                         and null.get("holm_tail", null["tail"]) <= .05)
    return results


def run(registration, digest, output):
    output = fresh(output)
    receipt = prior.bind(registration)
    lock = prior.read(prior.archive.bound(receipt, digest))
    start, wall, opened = process_time(), perf_counter(), False
    try:
        with prior.reserve(prior.archive.WORK / "cpu_fit_slots", timeout=30), prior.threadpool_limits(limits=1):
            expected, data = design()
            prior.require({k: v for k, v in lock.items() if k != "recorded_at"} == expected,
                          "Prospective participant-option registration changed")
            ids, sources, labels, noise, cells, groups, train, focal = data
            trial_path = prior.checked(lock["trials"])
            opened = True
            choices = prior.human.responses(trial_path, prior.archive.TASK, ids, sources, noise, labels, train)
            prior.require(choices.shape == (20, 560, 4), "Exact 11,200 original ownTRAIN rows required")
            original = prior.read(prior.checked(lock["original_design"]))
            for (label, rival), positions in zip(prior.FOCAL, focal, strict=True):
                totals = choices[:, positions].sum((0, 1))
                focal_count = original["protected_aggregate_count_check"][prior.names(label, rival)]
                prior.require(totals[rival] == focal_count["human_reciprocal_choices"]
                              and totals.sum() - totals[label] == focal_count["human_wrong_total"],
                              "Original ownTRAIN focal counts changed")
            results = evaluate(choices, labels, cells, groups, sources, focal)
        return prior.save_new(output, dict(
            schema=SCHEMA, status="ownTRAIN_participant_option_stability_complete", registration=receipt,
            ownTRAIN_images=560, ownTRAIN_sources=112, ownTRAIN_observations=11200, participants=20,
            results=results, qualifies_synthetic_mechanism_control=all(r["passes"] for r in results.values()),
            ownTRAIN_targets_opened=True, held_outcomes_read=False, new_native_paths=0, human_fit_accepted=False,
            optimizer_calls=0, process_seconds=process_time()-start, wall_seconds=perf_counter()-wall,
            recorded_at=prior.now()))
    except Exception as error:
        prior.save_new(output, dict(
            schema=SCHEMA, status="execution_failed", registration=receipt, error_type=type(error).__name__,
            error=str(error), ownTRAIN_targets_opened=opened, held_outcomes_read=False, new_native_paths=0,
            process_seconds=process_time()-start, wall_seconds=perf_counter()-wall, recorded_at=prior.now()))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    register = sub.add_parser("register")
    run_parser = sub.add_parser("run")
    for action in (register, run_parser):
        action.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--registration", type=Path, required=True)
    run_parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.action == "register":
        prospective, _ = design()
        print(prior.save_new(fresh(args.output), dict(**prospective, recorded_at=prior.now())))
    else:
        print(run(args.registration, args.sha256, args.output))
