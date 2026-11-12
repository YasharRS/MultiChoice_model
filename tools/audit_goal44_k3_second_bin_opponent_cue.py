"""Test one archived K3 Dog/Horse opponent cue with grouped fitting."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tools import audit_goal44_k3_second_bin_balance as prior
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal44_k3_second_bin_opponent_cue_v1"
CAPACITY = prior.original.OUT / "k3_second_bin_source_capacity_01.json"
CAPACITY_SHA = "418092641967c72571163d7fc6af6f3336bf51985b04fa31701373256b9906b3"
TOL = prior.original.TOL
QUANTILES = np.arange(1, 10) / 10
ENDPOINTS = prior.ENDPOINTS


def design():
    capacity_ref = prior.original.frozen.fixed(CAPACITY, CAPACITY_SHA)
    capacity = read(checked(capacity_ref))
    require(capacity["analysis"]["pooled"]["qualified_pooled_combinations"] > 0
            and [g["maximum_focal_gain"] for g in capacity["analysis"]["group_feasibility"]] == [0, 0, 3]
            and not capacity["outer_held_outcomes_opened"],
            "Require the verified optimistic response capacity concentrated in one source group")
    old_lock = read(checked(capacity["registration"]))
    old = read(checked(old_lock["prior"]))
    require(not old["outer_held_outcomes_opened"], "Retain original ownTRAIN scope")
    return dict(schema=SCHEMA, status="locked_before_opponent_cue_outcomes", capacity=capacity_ref,
                capacity_registration=capacity["registration"], old_paired_result=old_lock["prior"],
                first_bin_lock=old_lock["first_bin_lock"],
                sources=[bind(p) for p in (__file__, prior.__file__, prior.original.__file__)],
                rule="After a common bit-identical silent first bin and exactly matched selective count prefix, "
                     "read only the center's second precomputed bin at 83.3 ms. Compute (Dog rate minus Horse "
                     "rate) divided by the sum of all three rates. When the signed difference is nonzero "
                     "and its magnitude is at or below one common cutoff, choose the archived arm that "
                     "boosts the weaker member of that pair. Otherwise retain center. One image has one "
                     "assignment for all three archived slot repetitions. Options are predefined circuit "
                     "channels; stimulus class, noise, responses, and later bins are not routing inputs.",
                fitting="Use the original three ownTRAIN source groups. For each evaluation group use only "
                        "the two complementary groups to compute cue deciles from eligible nonzero cues. "
                        "Select the smallest decile cutoff with strict pooled training gains in both JSD "
                        "and accuracy MAE, no lost easy correct path, and all five endpoints nonworse "
                        "in each fitting group and pooled. Use center if none. Focal gain is assessed "
                        "only after applying cross-fitted cutoffs; fitting folds without such capacity "
                        "are not assigned a focal target.",
                advancement="Require strict pooled gains over center and original noise-only in both choice "
                            "endpoints, positive pooled focal Cow92 Dog gain, zero easy-correct losses, "
                            "and all five endpoints nonworse in all original groups and pooled. Also "
                            "enumerate every response-changing breakpoint of this same single cue as "
                            "an optimistic joint-ownTRAIN capacity diagnostic; that bound never chooses "
                            "a deployable cutoff or alters the grouped selection.",
                scope="150 original pilot images, 1350 archived paired paths across the three immutable "
                      "arms. Original ownTRAIN sealed aggregates only. Existing precomputed bin clock; "
                      "a new mixed-input simulation would still need physical replay certification. "
                      "No native simulation, held outcomes, or time/confidence fitting.",
                deciles=QUANTILES.tolist(), numerical_tolerance=TOL)


def first_bin_rates(scope, schedules):
    with np.load(checked(scope["frozen_t11_rates"]), allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["index"], schedules["all_ids"])
        rates = archive["physical_additional_rates_Hz"][schedules["positions"], :2]
    require(np.isfinite(rates).all() and (rates >= 0.).all(), "Invalid physical evidence")
    total = rates[:, 1].sum(axis=1)
    eligible = schedules["eligible"]
    np.testing.assert_array_equal(eligible, np.all(rates[:, 0] == 0., axis=1) & (total > 0.))
    return rates[:, 1], total


def cue_and_direction(rates, total, eligible):
    signed = np.divide(rates[:, 1] - rates[:, 2], total, out=np.zeros(len(total)), where=eligible)
    use = eligible & (np.abs(signed) > TOL)
    # Indices match prior.ARMS: center, boost Dog, boost Horse.
    arm = np.where(signed < 0., 1, 2)
    return np.where(use, np.abs(signed), np.inf), np.where(use, arm, 0)


def review(routed, mask, context):
    names = ("labels", "noise", "targets")
    labels, noise, target = (context[k][mask] for k in names)
    require(len(set(zip(labels, noise, strict=True))) == 15, "Original fifteen cells required")
    candidate = prior.original.archive.grouped_native(target, np.eye(5)[routed[mask]].mean(1),
                                                       labels, noise, context["margins"])
    protected = context["center"][mask]
    easy = (noise[:, None] <= .74) & (protected == labels[:, None])
    return dict(metrics=candidate, lost_easy=int((easy & (routed[mask] != protected)).sum()),
                changed=int((routed[mask] != protected).sum()))


def assessment(routed, mask, baseline, context):
    result = review(routed, mask, context)
    result["nonworse"] = (result["lost_easy"] == 0
                          and all(result["metrics"][k] <= baseline["metrics"][k] + TOL for k in ENDPOINTS))
    return result


def strict_gain(result, center, control=None):
    comparator = center["metrics"]
    if control is not None:
        comparator = {k: min(comparator[k], control[k]) for k in ENDPOINTS[:2]}
    return all(result["metrics"][k] < comparator[k] - TOL for k in ENDPOINTS[:2])


def evaluate(schedules, targets, margins, prior_result, rates, totals):
    labels, noise, group = (schedules[k] for k in ("labels", "noise", "groups"))
    center = schedules["outcomes"][0]
    context = dict(labels=labels, noise=noise, targets=targets, center=center, margins=margins)
    cue, arm = cue_and_direction(rates, totals, schedules["eligible"])
    alternate = schedules["outcomes"][arm, np.arange(len(arm))]
    all_rows = np.ones(len(arm), dtype=bool)
    grouped = {g: group == g for g in (0, 1, 2)}
    baseline = {g: review(center, mask, context) for g, mask in grouped.items()}
    base = review(center, all_rows, context)
    no_image = prior_result["analysis"]["no_image"]
    require(all(abs(base["metrics"][k] - prior_result["analysis"]["baseline"]["pooled"][k]) <= TOL
                for k in ENDPOINTS), "Original independent center check failed")
    focal = (labels == 0) & (noise == .92)
    before = int((center[focal] == 1).sum())

    def route(cut):
        return np.where((cue <= cut)[:, None], alternate, center)

    predicted = center.copy()
    reports = []
    for g, test in grouped.items():
        train = ~test
        train_base = review(center, train, context)
        options = cue[train & np.isfinite(cue)]
        selected = None
        for cut in np.unique(np.quantile(options, QUANTILES)) if len(options) else ():
            proposal = route(cut)
            score = assessment(proposal, train, train_base, context)
            if score["nonworse"] and strict_gain(score, train_base) and all(
                    assessment(proposal, grouped[k], baseline[k], context)["nonworse"]
                    for k in grouped if k != g):
                selected = float(cut)
                predicted[test] = proposal[test]
                break
        evaluation = assessment(predicted, test, baseline[g], context)
        reports.append(dict(group=g, cutoff=selected, available_fit_cues=len(options), evaluation=evaluation,
                            focal_dog_change=int((predicted[test & focal] == 1).sum()
                                                 - (center[test & focal] == 1).sum())))
    pooled = assessment(predicted, all_rows, base, context)
    pooled_focal_gain = int((predicted[focal] == 1).sum()) - before
    qualifies = (pooled["nonworse"] and strict_gain(pooled, base, no_image) and pooled_focal_gain > 0
                 and all(g["evaluation"]["nonworse"] for g in reports))
    changed = np.isfinite(cue) & np.any(alternate != center, axis=1)
    capacity = []
    for cut in np.r_[-1., np.unique(cue[changed])]:
        selected = route(cut)
        aggregate = assessment(selected, all_rows, base, context)
        gain = int((selected[focal] == 1).sum()) - before
        capacity.append(dict(focal_gain=gain, lost_easy=aggregate["lost_easy"],
                             changed=aggregate["changed"], pooled=aggregate["metrics"],
                             protects_groups=all(assessment(selected, mask, baseline[g], context)["nonworse"]
                                                 for g, mask in grouped.items()),
                             protects_pooled=aggregate["nonworse"],
                             beats_center_and_no_image=strict_gain(aggregate, base, no_image)))
    return dict(eligible_images=int(schedules["eligible"].sum()), directional_cue_images=int(np.isfinite(cue).sum()),
                switchable_images=int(changed.sum()),
                directional_cue_images_by_group=[int((np.isfinite(cue) & mask).sum()) for mask in grouped.values()],
                switchable_images_by_group=[int((changed & mask).sum()) for mask in grouped.values()],
                baseline=base["metrics"], no_image=no_image,
                cross_fitted_groups=reports, cross_fitted_pooled=pooled, original_focal_dog=before,
                focal_paths=int(focal.sum())*3, cross_fitted_focal_dog_change=pooled_focal_gain,
                qualified_for_separate_native_plan=qualifies,
                exact_same_cue_pattern_count=len(capacity),
                max_focal_gain_preserving_easy=max(x["focal_gain"] for x in capacity if x["lost_easy"] == 0),
                patterns_with_all_guards=sum(x["focal_gain"] > 0 and x["protects_groups"] and x["protects_pooled"]
                                             and x["beats_center_and_no_image"] for x in capacity),
                exact_capacity_patterns=capacity)


def run(registration, digest, output):
    cpu, wall = process_time(), perf_counter()
    output = prior.original.fresh(output)
    lock_ref = prior.original.frozen.fixed(registration, digest)
    lock = read(checked(lock_ref))
    require({k: v for k, v in lock.items() if k != "recorded_at"} == design(), "Exact prospective rule required")
    with reserve(prior.original.frozen.WORK / "cpu_fit_slots", timeout=45):
        first = read(checked(lock["first_bin_lock"]))
        images, arms, margins = prior.exact_profiles(first)
        scope = first["protected"]
        schedules = prior.exact_schedules(scope, images, arms)
        rates, totals = first_bin_rates(scope, schedules)
        targets = prior.original.frozen.own_train_targets(scope["sealed_ownTRAIN_counts"],
            schedules["all_ids"], schedules["all_groups"], schedules["folds"])[schedules["positions"]]
        result = evaluate(schedules, targets, margins, read(checked(lock["old_paired_result"])), rates, totals)
    return save_new(output, dict(schema=SCHEMA, status="verified_grouped_archived_opponent_cue",
        registration=lock_ref, analysis=result, raw_human_rows_opened=False, outer_held_outcomes_opened=False,
        new_native_paths=0, deployed_cutoff_selected=False, process_seconds=process_time()-cpu,
        wall_seconds=perf_counter()-wall, recorded_at=now()))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    register, execute = sub.add_parser("register"), sub.add_parser("run")
    for command in (register, execute):
        command.add_argument("--output", type=Path, required=True)
    execute.add_argument("--registration", type=Path, required=True)
    execute.add_argument("--digest", required=True)
    args = vars(cli.parse_args())
    if args.pop("action") == "register":
        print(save_new(prior.original.fresh(args["output"]), dict(**design(), recorded_at=now())))
    else:
        print(run(**args))

