"""Check joint fixed-time choice feasibility with exact aggregate support."""
from argparse import ArgumentParser
from fractions import Fraction
import json
import math
from pathlib import Path
import time

from tools import audit_goal38_k3_same_time_rivals as prior


SUPPORT_SHA = "ea5ea85e38cd1ac3bd78626e6fc7c4cae1351c7caf5a6095f46463a3059d59bb"
RULE = {
    "construction": "Minimize JSD separately in each exact box-simplex using rational clipped proportional allocation, then evaluate every guard on the same allocation.",
    "primary": "Original ownTRAIN choice and accuracy margins, reference pooled response bias, unchanged omissions.",
    "secondary": "Additionally pin Cow92 Dog to its human fraction and keep mean easy 68/74 accuracy error at or below reference.",
    "negative_decision": "A missing constructive witness leaves joint feasibility unresolved.",
}
ZERO = Fraction(0)
ONE = Fraction(1)
GUARD_TOL = 1e-12


def read(ref):
    return prior.archive.read(prior.checked(ref))


def register(output):
    support = {"path": str(prior.OUTPUT / "K3_same_time_rival_bound_01.json"), "sha256": SUPPORT_SHA}
    report = read(support)
    prior_plan = read(report["registration"])
    prior.need(report["schema"] == "goal38_K3_same_time_rival_ownTRAIN_bound_v1"
               and report["status"] == "optimistic_necessary_bounds_hold_only"
               and report["task"] == "3class" and report["context"] == "source_0"
               and report["joint_feasibility_evaluated"] is False
               and report["held_outcomes_read"] is False and prior_plan["outer_held_allowed"] is False
               and prior_plan["train_signature"] == prior.SIGNATURE,
               "Expected original TRAIN fixed-time support")
    return prior.publish(output, dict(
        schema="goal38_K3_joint_fixed_time_registration_v1", status="sealed_before_joint_solve",
        recorded_at=prior.archive.utc_now(), source=prior.archive.bind(__file__), support=support,
        prior_registration=report["registration"], train_signature=prior.SIGNATURE,
        original_margins=prior_plan["original_margins"], rule=RULE,
        held_allowed=False, raw_outcomes_allowed=False, new_native_paths=0,
    ))


def proportions(counts, total):
    prior.need(len(counts) == 4 and all(type(count) is int and 0 <= count <= total for count in counts),
               "Expected three choice counts and a timeout count")
    return tuple(Fraction(count, total) for count in counts)


def proportional_box(target, lower, upper):
    """For positive targets the JSD derivative is a function of p / target."""
    if any(lo > hi for lo, hi in zip(lower, upper, strict=True)) or not sum(lower) <= ONE <= sum(upper):
        return None
    # At an interval between successive breakpoints the clipped row is linear
    # in its shared scale. Interpolate exactly to the required unit mass.
    edges = sorted({ZERO} | {bound / h for h, lo, hi in zip(target, lower, upper, strict=True)
                             if h for bound in (lo, hi)})
    previous = lower
    for scale in edges:
        point = tuple(min(hi, max(lo, scale * h)) for h, lo, hi in zip(target, lower, upper, strict=True))
        mass = sum(point)
        if mass >= ONE:
            if mass == ONE:
                return point
            weight = (ONE - sum(previous)) / (mass - sum(previous))
            return tuple(a + weight * (b - a) for a, b in zip(previous, point, strict=True))
        previous = point
    # Zero human target has a constant JSD derivative of one half.
    point = list(previous)
    remaining = ONE - sum(point)
    for index, h in enumerate(target):
        if h == ZERO:
            delta = min(remaining, upper[index] - point[index])
            point[index] += delta
            remaining -= delta
    prior.need(remaining == ZERO, "Failed to conserve the supported response mass")
    return tuple(point)


def jsd(p, h):
    terms = [float(value) * math.log2(float(2 * value / (x + y)))
             for x, y in zip(p, h, strict=True) for value in (x, y) if value]
    return math.fsum(terms) / 2


def metrics(rows, human, groups):
    errors = [abs(p[label] - h[label]) for p, h, (_, label) in zip(rows, human, groups, strict=True)]
    easy = [error for error, (noise, _) in zip(errors, groups, strict=True) if noise in (.68, .74)]
    return dict(
        choice_jsd=math.fsum(jsd(p, h) for p, h in zip(rows, human, strict=True)) / len(groups),
        accuracy_mae=float(sum(errors) / len(groups)),
        max_response_bias=float(max(abs(sum(p[k] - h[k] for p, h in zip(rows, human, strict=True)))
                                    for k in range(3)) / len(groups)),
        easy_accuracy_mae=float(sum(easy) / len(easy)),
        cow92_dog=float(rows[groups.index((.92, 0))][1]),
    )


def evaluate(registration, digest, output):
    cpu, start = time.process_time(), time.perf_counter()
    registration = prior.archive.bind(registration)
    prior.need(registration["sha256"] == digest, "Require the exact prospective registration")
    plan = read(registration)
    prior.need(plan["schema"] == "goal38_K3_joint_fixed_time_registration_v1"
               and plan["status"] == "sealed_before_joint_solve" and plan["source"] == prior.archive.bind(__file__)
               and plan["rule"] == RULE and plan["support"]["sha256"] == SUPPORT_SHA
               and plan["held_allowed"] is False and plan["raw_outcomes_allowed"] is False,
               "Registered analysis changed")
    report = read(plan["support"])
    cells = report["cells"]
    groups = [(cell["noise"], cell["label"]) for cell in cells]
    expected = {(noise, label) for noise in (.68, .74, .80, .86, .92) for label in range(3)}
    prior.need(len(groups) == 15 and set(groups) == expected
               and all((cell["images"], cell["human_observations"]) == (28, 560) for cell in cells),
               "Original balanced cell coverage changed")
    human = [proportions(cell["human_counts"], 560) for cell in cells]
    reference = [proportions(cell["baseline_counts"], 28) for cell in cells]
    lower = [proportions(cell["singleton_count_lower"], 28) for cell in cells]
    upper = [proportions(cell["eligible_count_upper"], 28) for cell in cells]
    prior.need(all(sum(h) == ONE and sum(p) == ONE and h[3] == ZERO and p[3] == lo[3] == hi[3]
                   and all(l <= x <= u for l, x, u in zip(lo, p, hi, strict=True))
                   for h, p, lo, hi in zip(human, reference, lower, upper, strict=True))
               and sum(p[3] for p in reference) * 28 == 2 and report["baseline"]["ties"] == 0,
               "Original reference, timeouts or eligibility bounds changed")
    baseline = metrics(reference, human, groups)
    for key in ("choice_jsd", "accuracy_mae", "max_response_bias"):
        prior.need(abs(baseline[key] - report["baseline"][key]) < GUARD_TOL, "Reference metric did not replay")
    focal = groups.index((.92, 0))

    def check(focal_target=None):
        limits = dict(choice_jsd=plan["original_margins"]["choice_jsd"],
                      accuracy_mae=plan["original_margins"]["accuracy"],
                      max_response_bias=baseline["max_response_bias"])
        lo, hi = lower.copy(), upper.copy()
        if focal_target is not None:
            limits["easy_accuracy_mae"] = baseline["easy_accuracy_mae"]
            if not lo[focal][1] <= focal_target <= hi[focal][1]:
                return dict(status="focal_target_outside_support", limits=limits)
            lo[focal] = (lo[focal][0], focal_target, *lo[focal][2:])
            hi[focal] = (hi[focal][0], focal_target, *hi[focal][2:])
        rows = [proportional_box(h, l, u) for h, l, u in zip(human, lo, hi, strict=True)]
        if any(row is None for row in rows):
            return dict(status="no_constructive_witness", limits=limits)
        prior.need(all(sum(row) == ONE and all(a <= x <= b for a, x, b in zip(l, row, u, strict=True))
                       for row, l, u in zip(rows, lo, hi, strict=True)), "Allocation escaped exact support")
        measured = metrics(rows, human, groups)
        passes = {key: measured[key] <= limit + GUARD_TOL for key, limit in limits.items()}
        return dict(status="constructive_witness_found" if all(passes.values()) else "joint_feasibility_unresolved",
                    metrics=measured, limits=limits, passes=passes,
                    aggregate_allocation=[dict(noise=noise, label=label, shares=[str(p) for p in row])
                                          for (noise, label), row in zip(groups, rows, strict=True)])

    primary, secondary = check(), check(human[focal][1])
    prior.need(abs(primary["metrics"]["choice_jsd"] -
                   report["separate_optimistic_lower_bounds"]["choice_jsd"]) < GUARD_TOL,
               "Independent minimum-JSD construction differs from the prior bound")
    return prior.publish(output, dict(
        schema="goal38_K3_joint_fixed_time_diagnostic_v1", status=primary["status"], registration=registration,
        support=plan["support"], original_native_paths=420, original_human_observations_represented=8400,
        timeouts_preserved=2, ties_preserved=0, baseline=baseline, human_cow92_dog=float(human[focal][1]),
        primary=primary, secondary=secondary, held_outcomes_read=False, raw_human_outcomes_read=False,
        new_native_paths=0, new_fits=0, candidate_readout_selected=False, goal_complete=False,
        process_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-start,
    ))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    actions.add_parser("register").add_argument("--output", type=Path, required=True)
    run = actions.add_parser("evaluate")
    run.add_argument("--registration", type=Path, required=True)
    run.add_argument("--sha256", required=True)
    run.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = register(args.output) if args.action == "register" else evaluate(args.registration, args.sha256, args.output)
    print(json.dumps(result))
