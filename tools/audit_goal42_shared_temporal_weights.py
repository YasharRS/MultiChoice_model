"""Bound one shared temporal sensory weighting on exact original ownTRAIN rates."""

from argparse import ArgumentParser
from math import ceil, floor, isfinite
from pathlib import Path
from time import perf_counter, process_time

from tools import audit_goal42_temporal_rank_feasibility as prior

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = prior.k3.OUT
SCHEMA = "goal42_shared_causal_temporal_weight_capacity_v1"
PREVIOUS = OUT / "temporal_rank_feasibility_01.json"
PREVIOUS_SHA = "cb404085bbd0d40a3070a754e5f9f790be11f97983fa18198fba903ec43386fc"
EASY = (.68, .74)
PROTECTIONS = ("all_original_easy_unique", "original_correct_easy_unique")
WITNESS_MARGIN_HZ = 1e-5
TIME_LIMIT_SECONDS = 10.
DESIGN = dict(
    temporal_weights="For each task/clock, choose one nonnegative effective temporal simplex shared across every image and class. An effective bin weight is overlap_duration times a common temporal gain, divided by summed weighted duration. The fixed clocks use archived bin edges and partial overlap.",
    easy_protection="Preserve every unique 68% and 74% fixed-duration sensory winner, including originally incorrect winners. Use only archived input rank. The second fixed sensitivity protects only originally correct unique leaders. Both skip and report exact ties or zero reference rows.",
    objective="Maximize total unique focal rival wins among equal-weight source_0 ownTRAIN images. Use only Cow92 to Dog for K3, and Cup92 to Pear together with Pear92 to Cup for K4. The two K4 directions must meet their separate integer human-share targets with the same weight vector.",
    upper="An optimistic MILP replaces required strict margins by nonnegative margins, so ties may count. Prune only individually impossible prior certificates. Use the solver's integer dual bound when finite, otherwise the independent per-image count cap. The upper includes numerical rounding allowance. No shared native trajectory is bounded.",
    witness="Solve with positive focal and easy margins, then independently recompute every weighted rate and strict leader on saved original input. A replayed common weight proves sensory rank feasibility. Solver timeouts or bounds without verified weights prove neither exact attainability nor improvement.",
    thresholds="After input/constraints freeze, derive ceil(human choices/20) equal-stimulus deterministic win count for each direction from previous published focal aggregate only. These are illustrative targets under this deterministic model and are not acceptance thresholds.",
    interpretation="This is a shared linear sensory-rank capacity diagnostic. It optimizes conditional counts on ownTRAIN and cannot establish a held choice fit, the effect of causally reshaping native input, or any bound on stochastic recurrent Wang behavior.",
)


def previous():
    reference = prior.k3.fixed(PREVIOUS, PREVIOUS_SHA)
    report = read(checked(reference))
    frozen = read(checked(report["before_aggregate_freeze"]))
    require(report["status"] == "verified_ownTRAIN_sensory_rank_bounds"
            and report["all_certificates_independently_replayed"] == frozen["count"] == 7000
            and not report["raw_human_rows_opened"] and not report["held_outcomes_opened"]
            and not frozen["human_aggregates_opened"], "Exact prospective independent rank bank required")
    return reference, report, frozen


def plan():
    reference, report, frozen = previous()
    old_lock = read(checked(report["registration"]))
    require(old_lock["schema"] == prior.SCHEMA and old_lock["status"] == "locked_before_rates_or_human_aggregates"
            and report["registration"] == frozen["registration"]
            and old_lock["clocks_from_onset_ms"] == list(prior.CLOCKS), "Original registered clocks differ")
    return dict(schema=SCHEMA, status="locked_before_shared_MILP",
                design=DESIGN, predecessor=reference, input_registration=report["registration"],
                witness_archive=frozen["certificate_archive"],
                source_files=[bind(__file__), bind(prior.__file__)],
                per_MILP_watchdog_seconds=TIME_LIMIT_SECONDS, held_outcomes_allowed=False)


def register(output):
    return save_new(prior.k3.fresh(output), dict(**plan(), recorded_at=now()))


def assemble(data, support, widths, focal_pairs, individual_bounds, protection):
    rates = data["rates"][:, support]
    baseline = widths[support] / widths[support].sum()
    values = np.einsum("ntk,t->nk", rates, baseline)
    order = np.argsort(values, axis=1)
    top = order[:, -1]
    unique = values[np.arange(len(top)), top] - values[np.arange(len(top)), order[:, -2]] > prior.RANK_TOL
    easy = np.isin(data["noise"], EASY)
    all_easy_unique = np.flatnonzero(easy & unique)
    require(protection in PROTECTIONS, "Unknown easy protection")
    protected = (all_easy_unique if protection == PROTECTIONS[0] else
                 np.flatnonzero(easy & unique & (top == data["labels"])))
    k = rates.shape[-1]
    differences = np.array([prior.gaps_for(rates[i], int(top[i])).T for i in protected]).reshape(-1, len(baseline))
    baseline_margins = differences @ baseline
    easy_margin = np.maximum(prior.RANK_TOL, np.minimum(WITNESS_MARGIN_HZ, baseline_margins/2.))
    require(np.all(baseline_margins >= easy_margin), "Original duration weights must preserve their own unique easy leaders")
    targets, eligible = {}, {}
    for label, option in focal_pairs:
        indices = np.flatnonzero((data["labels"] == label) & (data["noise"] == .92))
        require(len(indices) == 28, "Original focal source block differs")
        name = (label, option)
        targets[name] = indices
        eligible[name] = indices[individual_bounds[indices, option, 1] > prior.RANK_TOL]
    return dict(rates=rates, baseline=baseline, labels=data["labels"], noise=data["noise"], top=top,
                easy_total=int(easy.sum()), protected=protected, all_easy_unique=all_easy_unique,
                duration_ms=widths[support] / prior.TICKS_PER_MS, easy_differences=differences, easy_margin=easy_margin,
                targets=targets, eligible=eligible, classes=k)


def replay(data, weights):
    require(weights.shape == data["baseline"].shape and np.isfinite(weights).all() and np.all(weights >= 0.)
            and abs(weights.sum()-1.) <= 1e-9, "Shared temporal witness is outside the simplex")
    actual = np.einsum("ntk,t->nk", data["rates"], weights/weights.sum())
    order = np.argsort(actual, axis=1)
    winner = order[:, -1]
    difference = actual[np.arange(len(winner)), winner]-actual[np.arange(len(winner)), order[:, -2]]
    unique = difference > prior.RANK_TOL
    protected = data["protected"]
    kept = unique[protected] & (winner[protected] == data["top"][protected])
    counts = {}
    for (label, option), indices in data["targets"].items():
        chosen = indices[unique[indices] & (winner[indices] == option)]
        require(set(chosen) <= set(data["eligible"][label, option]), "Witness contradicts exact individual upper bound")
        counts[label, option] = int(len(chosen))
    easy = np.isin(data["noise"], EASY)
    original_unique = data["all_easy_unique"]
    all_kept = unique[original_unique] & (winner[original_unique] == data["top"][original_unique])
    accuracy = {}
    for level in EASY:
        at = data["noise"] == level
        observed = int(np.sum(at & unique & (winner == data["labels"])))
        baseline_correct = int(np.sum(at[original_unique] &
                                      (data["top"][original_unique] == data["labels"][original_unique])))
        accuracy[str(level)] = dict(images=int(at.sum()), fixed_correct=baseline_correct,
                                    shared_correct=observed, fixed_minus_shared=baseline_correct-observed)
    effective_duration_ms = 1. / float(np.sum(weights**2 / data["duration_ms"]))
    return dict(weights=weights.tolist(), all_protected_easy_unique_leaders_preserved=bool(np.all(kept)),
                all_original_easy_unique_leaders_preserved=bool(np.all(all_kept)),
                original_easy_unique_leaders_changed=int((~all_kept).sum()), easy_by_noise=accuracy,
                active_bins=int((weights > prior.RANK_TOL).sum()), effective_duration_ms=effective_duration_ms,
                maximum_duration_relative_gain=float(np.max(weights / data["baseline"])),
                protected_leaders_preserved=int(kept.sum()), protected_unique_leaders=int(len(kept)),
                minimum_preserved_easy_margin_hz=float(np.min(difference[protected])),
                easy_true_unique_choices=int(np.sum(easy & unique & (winner == data["labels"]))),
                focal_counts=counts, total_focal_wins=sum(counts.values()))


def constraint_parts(data, margin, targets=None):
    n = len(data["baseline"])
    items = [(key, i) for key, eligible in data["eligible"].items() for i in eligible]
    p = len(items)
    rows, lower, upper = [], [], []

    def add(vector, lo, hi=np.inf):
        scale = max(1., float(np.max(np.abs(vector))))
        rows.append(vector / scale)
        lower.append(lo / scale)
        upper.append(hi / scale)

    add(np.r_[np.ones(n), np.zeros(p)], 1., 1.)
    for row, strict in zip(data["easy_differences"], data["easy_margin"], strict=True):
        add(np.r_[row, np.zeros(p)], strict if margin else 0.)
    for j, ((_, option), i) in enumerate(items):
        for gap in prior.gaps_for(data["rates"][i], option).T:
            # For z=0, the minimum bin gap satisfies the inequality by construction.
            big_m = max(0., margin - float(gap.min()))
            vector = np.r_[gap, np.zeros(p)]
            vector[n+j] = -big_m
            add(vector, margin-big_m)
    if targets:
        for key, target in targets.items():
            indicator = np.array([owner == key for owner, _ in items], dtype=float)
            add(np.r_[np.zeros(n), indicator], float(target))
    return LinearConstraint(csr_matrix(np.stack(rows)), lower, upper), items


def solve(data, margin, targets=None):
    constraint, items = constraint_parts(data, margin, targets)
    n, p = len(data["baseline"]), len(items)
    result = milp(
        np.r_[np.zeros(n), -np.ones(p)], integrality=np.r_[np.zeros(n, dtype=int), np.ones(p, dtype=int)],
        bounds=Bounds(np.zeros(n+p), np.ones(n+p)), constraints=constraint,
        options=dict(time_limit=TIME_LIMIT_SECONDS, mip_rel_gap=0.),
    )
    require(result.status in (0, 1, 2), "Shared temporal MILP failed without a usable solver status: " + result.message)
    dual = getattr(result, "mip_dual_bound", None)
    integer_upper = min(p, floor(-dual+1e-6)) if dual is not None and isfinite(dual) else p
    if result.status == 2:
        integer_upper = None
    if result.x is None:
        witness = None
        integer_incumbent = None
    else:
        w = np.asarray(result.x[:n])
        z = np.asarray(result.x[n:])
        require(np.all(w >= -1e-7) and abs(w.sum()-1.) <= 1e-7
                and np.all(np.abs(z-np.rint(z)) <= 1e-5), "MILP incumbent is not simplex/integer feasible")
        w = np.maximum(w, 0.)
        witness = replay(data, w/w.sum())
        integer_incumbent = int(np.rint(z).sum())
        require(integer_upper is not None and integer_incumbent <= integer_upper, "Integer dual bound below incumbent")
    return dict(status={0:"optimal",1:"time_limit",2:"infeasible"}[result.status],
                solver_status=result.status, solver_message=result.message, mip_dual_bound=dual,
                integer_upper=integer_upper, integer_incumbent=integer_incumbent,
                mip_gap=getattr(result, "mip_gap", None), mip_nodes=getattr(result, "mip_node_count", None),
                minimum_margin_hz=margin, witness=witness)


def reaches(witness, targets):
    return (witness is not None and witness["all_protected_easy_unique_leaders_preserved"]
            and all(witness["focal_counts"][key] >= target for key, target in targets.items()))


def capacity(data, targets):
    baseline = replay(data, data["baseline"])
    relaxed = solve(data, 0.)
    strict = solve(data, WITNESS_MARGIN_HZ)
    require(relaxed["integer_upper"] is not None and baseline["all_protected_easy_unique_leaders_preserved"],
            "Original fixed-duration easy protection must be feasible")
    candidates = [w for w in (baseline, strict["witness"], relaxed["witness"])
                  if w is not None and w["all_protected_easy_unique_leaders_preserved"]]
    best = max(candidates, key=lambda w: w["total_focal_wins"])
    require(best["total_focal_wins"] <= relaxed["integer_upper"], "Independent strict witness exceeds relaxed upper bound")
    feasible = next((w for w in candidates if reaches(w, targets)), None)
    if feasible is not None:
        verdict = "strict_witness_meets_all_targets"
        threshold_attempts = {}
    elif relaxed["integer_upper"] < sum(targets.values()) or any(
            len(data["eligible"][key]) < target for key, target in targets.items()):
        verdict = "targets_impossible_under_optimistic_bound"
        threshold_attempts = {}
    else:
        constrained_upper = solve(data, 0., targets)
        threshold_attempts = {"relaxed_simultaneous": constrained_upper}
        if constrained_upper["status"] == "infeasible":
            verdict = "targets_impossible_even_with_relaxed_ties"
        elif reaches(constrained_upper["witness"], targets):
            feasible = constrained_upper["witness"]
            verdict = "strict_witness_meets_all_targets"
        else:
            constrained_strict = solve(data, WITNESS_MARGIN_HZ, targets)
            threshold_attempts["positive_margin_simultaneous"] = constrained_strict
            feasible = constrained_strict["witness"]
            verdict = "strict_witness_meets_all_targets" if reaches(feasible, targets) else "optimistic_upper_only_unresolved"
            if verdict == "optimistic_upper_only_unresolved":
                feasible = None
    return dict(baseline=baseline, relaxed_total=relaxed, positive_margin_total=strict,
                best_independently_verified=best, total_upper=relaxed["integer_upper"],
                upper_lower_equal=relaxed["integer_upper"] == best["total_focal_wins"], simultaneous_targets=targets,
                simultaneous_verdict=verdict, simultaneous_witness=feasible, threshold_attempts=threshold_attempts,
                protected_easy_unique_leaders=len(data["protected"]), easy_images=data["easy_total"],
                easy_ties_or_zero_not_protected=data["easy_total"]-len(data["all_easy_unique"]),
                originally_unique_easy_leaders_not_protected=len(data["all_easy_unique"])-len(data["protected"]),
                individual_eligible={k:len(v) for k,v in data["eligible"].items()})


def serializable(value, task):
    if isinstance(value, dict):
        choices = prior.CHOICES[task]
        return {
            (choices[key[0]]+"_to_"+choices[key[1]] if isinstance(key, tuple) else key): serializable(item, task)
            for key,item in value.items()
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not isfinite(value):
        return None
    return value


def run(registration, digest, output):
    start, wall = process_time(), perf_counter()
    output = prior.k3.fresh(output)
    pretarget = prior.k3.fresh(output.with_name(output.stem+"_pretarget.json"))
    reference = prior.k3.fixed(registration, digest)
    lock = read(checked(reference))
    require({key: value for key, value in lock.items() if key != "recorded_at"} == plan(), "Prospective shared MILP lock differs")
    prior_ref, earlier, frozen = previous()
    with reserve(prior.k3.WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        ticks, rates = prior.physical_inputs(read(checked(lock["input_registration"])))
        require({task:prior.k3.seal_array(data["rates"]) for task,data in rates.items()} == frozen["task_rate_hashes"],
                "Original physical rates differ from previous per-image certificate")
        old_bounds, _, _ = prior.verify_saved(checked(lock["witness_archive"]), rates, ticks)
        designs = {}
        for task, data in rates.items():
            designs[task] = {}
            for j, window in enumerate(prior.CLOCKS):
                overlap = prior.window_overlap(ticks, window)
                designs[task][window] = {protection: assemble(data, overlap > 0, overlap, prior.FOCAL[task],
                                                              old_bounds[task][:, j], protection)
                                         for protection in PROTECTIONS}
        feature_receipt = save_new(pretarget, dict(
            registration=reference, per_image_certificate=lock["witness_archive"], task_rate_hashes=frozen["task_rate_hashes"],
            constraint_shapes={task:{str(window): {key: [len(design["protected"]), len(design["baseline"])]
                                                    for key, design in variants.items()}
                                      for window,variants in clocks.items()} for task,clocks in designs.items()},
            published_human_focal_values_used=False, recorded_at=now(),
        ))
        reports = {}
        for task, clocks in designs.items():
            choices = prior.CHOICES[task]
            human_focal = {}
            for label, option in prior.FOCAL[task]:
                cell = earlier["focal"][task+"_"+choices[label]+"_to_"+choices[option]]
                require(cell["stimuli"] == 28 and cell["human_observations"] == 560,
                        "Original human focal observation counts differ")
                human_focal[label, option] = dict(choices=cell["human_choices"], observed_fraction=cell["human_choice_share"],
                                                  minimum_equal_stimulus_wins=ceil(cell["human_choices"]/20))
            targets = {key: row["minimum_equal_stimulus_wins"] for key,row in human_focal.items()}
            reports[task] = dict(published_human_focal=serializable(human_focal, task), windows={})
            for window, variants in clocks.items():
                reports[task]["windows"][str(window)] = {}
                for protection, data in variants.items():
                    value = capacity(data, targets)
                    reports[task]["windows"][str(window)][protection] = serializable(value, task)
                    print(f"{task} {window}ms {protection}: "
                          f"{value['best_independently_verified']['total_focal_wins']}..{value['total_upper']}; "
                          f"{value['simultaneous_verdict']}", flush=True)
    return save_new(output, dict(
        schema=SCHEMA, status="shared_temporal_sensory_capacity_verified", registration=reference,
        input_freeze=feature_receipt, prior_individual_feasibility=prior_ref, reports=reports,
        model_promoted=False, human_fit_accepted=False, raw_human_rows_opened=False, held_outcomes_opened=False,
        new_model_fits=0, new_native_paths=0, process_seconds=process_time()-start, wall_seconds=perf_counter()-wall,
        recorded_at=now(),
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("register").add_argument("--output", type=Path, required=True)
    audit = modes.add_parser("run")
    audit.add_argument("--registration", type=Path, required=True)
    audit.add_argument("--sha256", required=True)
    audit.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(register(args.output) if args.mode == "register" else run(args.registration, args.sha256, args.output))
