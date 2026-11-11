"""Test one fixed early-rate reliability cue before fitting any readout."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import time

from tools import screen_goal38_k3_same_time_ambiguity as prior

import numpy as np


previous = prior.previous
bound = previous.bound
OUT = bound.OUTPUT
ATOL = previous.ATOL
SCHEMA = "goal38_K3_early_strength_information_registration_v1"
PRIOR_LOCK = "7324cbfec62f703118c18cecd9106cca1ad439326e1833ad12b7d0f70432703a"
PRIOR_RESULT = "b7f1ab6716fe8e1a1a9e104c9699fa52c0e0a3e3926a6086d82b8c065b5de928"
INPUT_REVIEW = "75fe16621d6b416ecb4c6673646f77051b3703a031696ef02b9bcc5e913164e1"
RATE_REPORT = "8001050fd384ff8f5254fd3d8351899144c2268880e6b7a209ef4578c4b741e3"
MIN_PAIRS = 20
MIN_SOURCES = 12
MIN_POOLED_EFFECT = .10
POLICY = dict(
    cue="Total additional Poisson Hz, summed across classes, averaged using physical bin lengths over the first five frozen bins, 166.7 ms from onset. The exact same t11 archived schedules are verified in the inherited raw replay. Zero future bins and no native-readout retiming.",
    biological_scope="Sensory rate, not measured current, choice probability, or proof of causal reliability. A held decision remains fixed and the cue is class-, stimulus-, noise- and label-blind.",
    association="Human count out of all 20 for eligible competitors other than the observed original winner. Form unordered within-inner-validation-fold pairs with identical true class, noise, archived winner and exact eligibility set. Use sign(rate difference)*sign(count difference), exclude any tied comparison, report rate and outcome ties. No empirical p-values. Folds group all five noises of each image source. Exclude timeouts/single-eligible paths only from this association because no competitor target exists.",
    information_gate=dict(direction="negative in every original inner validation fold",
                          minimum_non_tied_pairs_per_fold=MIN_PAIRS, minimum_distinct_informative_sources_per_fold=MIN_SOURCES,
                          maximum_pooled_comparable_pair_rank_association=-MIN_POOLED_EFFECT),
    proposed_transform="Only after the information gate, A=(n−midrank_train(rate)+0.5)/(n+1), bounded and decreasing. Compare each original validation rate to its complementary inner TRAIN rates; TRAIN scale uses features alone. Retain the old exact eligible excess above threshold Q and mixture P=(1−lambda*A)*delta_original+lambda*A*Q, unchanged clock and omissions.",
    feasibility="After association only, same optimistic three-coefficient LP as the previous branch and same 420-path ownTRAIN aggregates: overall accuracy human-human margin, reference 68/74 macro MAE, Cow92 dog share greater than old global fit by 1e-6. No LP solution is kept. Original JSD, pooled bias, timing and omission guards would still apply in any separate, newly authorized fit. No fitting here.",
    no_true_class_or_noise_at_prediction=True,
    task_scope="Original 420 source_0 ownTRAIN images and pooled 8400 human observations, source-grouped 150/135/135 inner validation. This is conditional on the fixed original head's ownTRAIN learning, no whole-model generalization or held score."
)


def lock(output):
    cpu, wall = time.process_time(), time.perf_counter()
    inputs = dict(
        prior_registration=previous.ref(OUT/"K3_same_time_ambiguity_registration_01.json", PRIOR_LOCK),
        prior_result=previous.ref(OUT/"K3_same_time_ambiguity_01.json", PRIOR_RESULT),
        sensory_review=previous.ref(bound.ROOT/"research/GOAL32_FROZEN_INPUT_AUDIT_RESULT_20261105.json", INPUT_REVIEW),
    )
    old_plan, result, review = [previous.read(previous.checked(ref)) for ref in inputs.values()]
    spec = review["tasks"]["3class"]
    previous.need(result["registration"] == inputs["prior_registration"] and result["source"] == bound.archive.bind(prior.__file__)
                  and result["status"] == "closed_optimistic_necessary_guard_failed_no_fit"
                  and spec["report"]["sha256"] == RATE_REPORT and spec["TRAIN_images"] == 420
                  and review["held_outcomes_used"] is False, "Require the sealed prior failure and exact frozen TRAIN cue")
    inputs.update(old_plan["inputs"])
    inputs["sensory_report"] = spec["report"]
    for ref in inputs.values():
        previous.checked(ref)
    return bound.publish(output, dict(schema=SCHEMA, status="sealed_before_physical_or_target_arrays", task="3class", context="source_0",
        source=bound.archive.bind(__file__), input_proofs=inputs, original_margins=old_plan["original_margins"], policy=POLICY,
        target_arrays_opened=False, held_outcomes_allowed=False, recorded_at=bound.archive.utc_now(),
        process_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall))


def early_cue(refs, ids, labels, noise):
    report = previous.read(previous.checked(refs["sensory_report"]))
    previous.need(report["arrays"] == refs["frozen_inputs"] and report["mapping_sha256"] == bound.HEAD
                  and report["ownTRAIN_signature"] == previous.SIGNATURE and report["held_outcomes_used"] is False
                  and report["gain_multiplier"] == 16. and report["contrast"] == .25, "Changed t11 sensory identity")
    with np.load(previous.checked(refs["frozen_inputs"]), allow_pickle=False) as data:
        rates, lengths, sources = (data[name] for name in ("physical_additional_rates_Hz", "bin_lengths_seconds", "source_ids"))
        previous.need(np.array_equal(data["index"], ids) and np.array_equal(data["labels"], labels)
                      and np.array_equal(data["noise"], noise), "Archived physical and target rows are misaligned")
    duration = float(lengths[:5].sum())
    previous.need(rates.shape == (420, 30, 3) and rates.dtype == np.float64 and np.isfinite(rates).all() and np.all(rates >= 0.)
                  and lengths.shape == (30,) and abs(duration - .1667) <= ATOL and len(set(sources)) == 84,
                  "Expected exactly 166.7 ms of original sensory schedules")
    strength = np.einsum("nbk,b->n", rates[:, :5], lengths[:5])/duration
    for row in report["noise_temporal_summaries"]:
        if row["prefix"] == 5:
            previous.need(abs(strength[noise == row["noise"]].mean() - row["mean_total_additional_Hz"]) < 1.e-9,
                          "Early mean did not reproduce the prior archived audit")
    return strength, sources, duration


def pooled_targets(refs, ids, inner):
    with np.load(previous.checked(refs["targets"]), allow_pickle=False) as data:
        full, train, valid = (data[key] for key in ("full", "inner_train", "inner_valid"))
    previous.need(full.shape == (540, 3) and train.shape == valid.shape == (3, 540, 3)
                  and all(a.dtype == np.float64 and np.isfinite(a).all() and np.all(a >= 0.) for a in (full, train, valid))
                  and np.array_equal(np.flatnonzero(full.sum(1)), ids), "Invalid original ownTRAIN pooled support")
    selected = full[ids]
    count20 = 20*selected/selected.sum(1, keepdims=True)
    counts = np.rint(count20).astype(int)
    previous.need(np.allclose(count20, counts, atol=1.e-10, rtol=0.) and np.all(counts.sum(1) == 20), "Original human denominator changed")
    for fold in range(3):
        training = inner != fold
        for scoped, use in ((train[fold], training), (valid[fold], ~training)):
            previous.need(np.array_equal(np.flatnonzero(scoped.sum(1)), ids[use]), "Original inner source support changed")
            rows = scoped[ids[use]]
            previous.need(np.allclose(20*rows/rows.sum(1, keepdims=True), counts[use], atol=1.e-10, rtol=0.),
                          "Original inner pooled choice fractions changed")
    return counts


def association(strength, counts, sources, inner, labels, noise, choice, ready):
    use = ready.sum(1) > 1
    rivals = ready & (np.arange(3) != choice[:, None])
    response_count = (counts*rivals).sum(1)
    result = []
    for fold in range(3):
        strata = defaultdict(list)
        for i in np.flatnonzero(use & (inner == fold)):
            strata[(labels[i], noise[i], choice[i], tuple(ready[i]))].append(i)
        n_positive, n_negative, n_rate_ties, n_count_ties, n_joint_ties = 0, 0, 0, 0, 0
        informative_sources = set()
        for rows in strata.values():
            for a, b in combinations(rows, 2):
                previous.need(sources[a] != sources[b], "Duplicate source in one conditional comparison")
                rate_diff = strength[a] - strength[b]
                count_diff = response_count[a] - response_count[b]
                if abs(rate_diff) <= ATOL or count_diff == 0:
                    n_rate_ties += int(abs(rate_diff) <= ATOL)
                    n_count_ties += int(count_diff == 0)
                    n_joint_ties += int(abs(rate_diff) <= ATOL and count_diff == 0)
                else:
                    n_positive += int(rate_diff*count_diff > 0.)
                    n_negative += int(rate_diff*count_diff < 0.)
                    informative_sources.update((str(sources[a]), str(sources[b])))
        n = n_positive+n_negative
        result.append(dict(fold=fold, validation_paths=int((inner == fold).sum()), multi_eligible_paths=int((use & (inner == fold)).sum()),
                           strata=len(strata), informative_sources=len(informative_sources), non_tied_pairs=n,
                           same_direction_pairs=n_positive, inverse_direction_pairs=n_negative,
                           rate_ties=n_rate_ties, target_ties=n_count_ties, joint_ties=n_joint_ties,
                           rank_association=None if n == 0 else (n_positive-n_negative)/n))
    n = sum(r["non_tied_pairs"] for r in result)
    pooled = None if n == 0 else sum(r["same_direction_pairs"]-r["inverse_direction_pairs"] for r in result)/n
    enough = all(r["non_tied_pairs"] >= MIN_PAIRS and r["informative_sources"] >= MIN_SOURCES for r in result)
    stable = all(r["rank_association"] is not None and r["rank_association"] < 0. for r in result)
    return dict(folds=result, comparable_pair_rank_association=pooled, non_tied_pairs=n,
                human_represented_in_eligible_rival_mass=int(response_count[use].sum()),
                adequate_pairs_and_sources=enough, inverse_direction_in_all_folds=stable,
                pass_information_gate=bool(enough and stable and pooled <= -MIN_POOLED_EFFECT))


def optimistic_check(strength, inner, labels, noise, choice, ready, score, old, margins):
    original = np.eye(5)[np.where(choice >= 0, choice, 4)]
    active = choice >= 0
    excess = np.where(ready, score-1., 0.)
    previous.need(np.all(excess[ready] > 0.), "Invalid original eligible excess")
    q = excess[active]/excess[active].sum(1, keepdims=True)
    ambiguity = np.zeros(len(strength))
    for fold in range(3):
        use = inner == fold
        train = np.sort(strength[~use])
        left = np.searchsorted(train, strength[use], side="left")
        right = np.searchsorted(train, strength[use], side="right")
        ambiguity[use] = (len(train) - (left+right)*.5 + .5)/(len(train)+1)
    delta = np.zeros_like(original)
    delta[active, :3] = ambiguity[active, None]*(q-original[active, :3])
    full = original+delta
    previous.need(np.all((ambiguity > 0.) & (ambiguity < 1.)) and np.all(full >= 0.)
                  and np.array_equal(full[:, :3] > 0., ready) and np.array_equal(full[:, 3:], original[:, 3:])
                  and np.allclose(full.sum(1), 1., atol=ATOL, rtol=0.), "Feature-only gate changed physical support")
    return dict(physical_summary=prior.physical_summary(labels, noise, ambiguity, delta),
                necessary_guard=prior.necessary_guard(original, delta, labels, noise, inner, old, margins))


def evaluate(registration, digest, output):
    cpu, wall = time.process_time(), time.perf_counter()
    locked = bound.archive.bind(registration)
    plan = previous.read(registration)
    previous.need(locked["sha256"] == digest and plan["schema"] == SCHEMA and plan["policy"] == POLICY
                  and plan["source"] == bound.archive.bind(__file__) and plan["target_arrays_opened"] is False
                  and plan["held_outcomes_allowed"] is False and not output.exists(), "Require the exact locked zero-fit test")
    refs = plan["input_proofs"]
    for ref in refs.values():
        previous.checked(ref)
    original = previous.read(previous.checked(refs["bound_registration"]))
    ids, labels, noise, inner, choice, ready, score, _, files = previous.physical_paths(original, refs)
    strength, sources, duration = early_cue(refs, ids, labels, noise)
    targets = pooled_targets(refs, ids, inner)
    check = association(strength, targets, sources, inner, labels, noise, choice, ready)
    feasible = None
    status = "closed_conditional_information_gate_failed_no_fit"
    if check["pass_information_gate"]:
        old = previous.read(previous.checked(refs["global_result"]))
        feasible = optimistic_check(strength, inner, labels, noise, choice, ready, score, old, plan["original_margins"])
        status = "passed_necessary_guards_no_fit" if feasible["necessary_guard"]["joint_passed"] else "closed_optimistic_necessary_guard_failed_no_fit"
    return bound.publish(output, dict(schema="goal38_K3_early_strength_information_ownTRAIN_v1", status=status,
        registration=locked, source=bound.archive.bind(__file__), original_ownTRAIN_paths=len(ids), original_observations_represented=8400,
        original_raw_archive_files_rehashed=files, prefix_duration_seconds=duration, association=check, optimistic_feasibility=feasible,
        original_clock_unchanged=True, original_ties=0, original_timeouts=2, target_arrays_opened=True, raw_human_rows_read=False,
        held_outcomes_read=False, new_fits=0, coefficients_retained=False, new_native_paths=0, new_neural_repetitions=0,
        written_per_path_alternative_responses=False, model_promoted=False, goal_complete=False,
        process_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("register").add_argument("--output", required=True, type=Path)
    run = stages.add_parser("evaluate")
    run.add_argument("--registration", required=True, type=Path)
    run.add_argument("--sha256", required=True)
    run.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(lock(args.output) if args.stage == "register" else evaluate(args.registration, args.sha256, args.output)))
