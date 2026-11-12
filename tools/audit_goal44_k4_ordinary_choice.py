"""Exact ordinary-choice reallocation bound around the verified K4 t6 replay."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import rel_entr

from tools import audit_goal44_k4_deadline as prior
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now


PLAN = prior.PLAN.with_name("K4_t6_ordinary_choice_registration_01.json")
OUT = prior.RESULT.with_name("K4_t6_ordinary_choice_bound_01.json")
SOURCE_REPORT_SHA = "d12ba4e7ac09929d6763141f51a029a343acc7f9877602402a35ba16b45542c5"
FOCAL = {(0.92, 2): 3, (0.92, 3): 2}
ARMS = ("all_choices", "focal_reciprocals_fixed", "measured_support_only")
N = prior.COUNTS_PER_CELL


def plan():
    report = prior.reference(prior.RESULT)
    prior.require(report["sha256"] == SOURCE_REPORT_SHA, "Original verified deadline report required")
    status = prior.read(prior.RESULT)
    prior.require(status["status"] == "verified_archived_ownTRAIN_diagnostic"
                  and status["held_human_outcomes_read"] is False
                  and all(status["recovered_relative_choice_guards"].values())
                  and not status["optimistic_omission_bound"]["both_margins_possible"],
                  "Use the original matched t6 failure localization")
    original = prior.read(prior.bound(status["registration"]))
    return dict(schema="goal44_k4_t6_ordinary_choice_bound_v1", report=report,
                registration=status["registration"], protocol=original["inputs"]["protocol"],
                t6_endpoints=original["inputs"]["endpoints"]["t6"], targets=original["inputs"]["aggregates"],
                source=prior.reference(Path(__file__)), archive_source=prior.reference(Path(prior.__file__)),
                edit_scope="Count the minimum ordinary-response relabelings within the 20 fixed true-class/noise "
                           "cells. Keep both deadline responses, the remaining omission and all ties fixed. "
                           "Preserve existing correct easy choices. Original input, choices, and human targets stay unchanged.",
                variants=["All options allowed", "Freeze both previously absent Cup/Pear reciprocal counts at 92%",
                          "For every cell, permit only options already observed there with the original rule"],
                arithmetic="Enumerate all feasible four-choice histograms per cell, find minimum Jensen-Shannon "
                           "divergence at every integer reallocation cost and convolve the exact cell frontiers. "
                           "Relax the behavioral mechanism, timing, confidence and bias. Inspect the accuracy "
                           "margin of the minimum-cost JSD witness separately. No candidate, no held access.")


def allocations(total):
    return np.array([(a, b, c, total-a-b-c) for a in range(total+1)
                     for b in range(total-a+1) for c in range(total-a-b+1)], dtype=np.int16)


def local_frontier(original, fixed, target, noise, label, arm):
    n = int(original[:4].sum() - fixed.sum())
    moves = allocations(n)
    table = moves + fixed
    allowed = np.ones(len(table), dtype=bool)
    if noise <= .74:
        allowed &= table[:, label] >= original[label]
    focal = FOCAL.get((noise, label))
    if arm == "focal_reciprocals_fixed" and focal is not None:
        allowed &= table[:, focal] == original[focal]
    if arm == "measured_support_only":
        allowed &= np.all(moves[:, original[:4] == fixed] == 0, axis=1)
    table = table[allowed]
    prior.require(len(table) and np.any(np.all(table == original[:4], axis=1)), "Baseline not feasible")
    model = np.column_stack((table, np.broadcast_to(original[4:], (len(table), 2)))) / N
    middle = .5 * (target + model)
    score = (rel_entr(target, middle) + rel_entr(model, middle)).sum(axis=1) / (2 * np.log(2.))
    cost = (np.abs(table - original[:4]).sum(axis=1) // 2).astype(int)
    changes = np.full(cost.max() + 1, np.inf)
    np.minimum.at(changes, cost, score)
    # Record one exact witness per attainable integer cost.
    entries = {}
    for k, row in enumerate(cost):
        if row not in entries and score[k] == changes[row]:
            entries[row] = model[k]
    return changes, entries


def frontier(cells, target, margin, arm):
    values = np.array([0.])
    history = []
    for (noise, label), (original, fixed), human in zip(prior.GROUPS, cells, target, strict=True):
        local, witnesses = local_frontier(original, fixed, human, noise, label, arm)
        next_ = np.full(len(values) + len(local) - 1, np.inf)
        choices = np.full(len(next_), -1, dtype=int)
        for k in sorted(witnesses):
            view = next_[k:k+len(values)]
            totals = values + local[k]
            better = totals < view
            view[better] = totals[better]
            choices[k:k+len(values)][better] = k
        values = next_
        history.append((choices, witnesses))
    values /= len(cells)
    ok = np.flatnonzero(values <= margin + prior.TOLERANCE)
    cost = int(ok[0]) if len(ok) else None
    chosen = cost if cost is not None else int(np.argmin(values))
    histograms = []
    rest = chosen
    for choices, witnesses in reversed(history):
        k = choices[rest]
        histograms.append(witnesses[k])
        rest -= k
    prior.require(rest == 0, "Exact frontier witness did not replay")
    matrix = np.array(histograms[::-1])
    score = prior.metrics(target, matrix)
    before = np.array([row[0] for row in cells]) / N
    actual_cost = round(float(np.abs(matrix-before).sum()*N/2))
    prior.require(actual_cost == chosen and abs(score["choice_jsd"]-values[chosen]) <= prior.TOLERANCE,
                  "Independent score/edit replay disagrees with frontier")
    return dict(minimum_ordinary_changes_to_JSD_margin=cost,
                minimum_attainable_JSD=float(values.min()), witness_changes=chosen, witness_metrics=score,
                witness_cell_count_changes=[
                    dict(noise=noise, true_class=prior.CLASSES[label], model_counts_delta=row.tolist())
                    for (noise, label), row in zip(prior.GROUPS, np.rint(N*(matrix-before)).astype(int), strict=True)
                    if row.any()])


def run(digest):
    cpu, wall = process_time(), perf_counter()
    lock = prior.reference(PLAN)
    prior.require(lock["sha256"] == digest and not OUT.exists() and
                  {k:v for k,v in prior.read(PLAN).items() if k != "recorded_at"} == plan(),
                  "Use the locked exact archived input and fresh output")
    specification = prior.read(PLAN)
    report = prior.read(prior.bound(specification["report"]))
    fold = prior.read(prior.bound(specification["protocol"]))["tasks"]["4class"]["folds"]["source"][0]
    prior.require(fold["train_signature"] == prior.TRAIN_SIGNATURE, "Original ownTRAIN source grouping changed")
    rows = prior.load_endpoints(specification["t6_endpoints"], set(fold["train_ids"]))
    stored = prior.read(prior.bound(specification["targets"]))
    prior.require(stored["original_TRAIN_signature"] == prior.TRAIN_SIGNATURE and not stored["held_outcomes_read"],
                  "Sealed ownTRAIN counts required")
    target = np.array(stored["human_response_matrix"], dtype=np.float64)
    replacements = {r["index"]:prior.CLASSES.index(r["fallback_choice"])
                    for r in report["arms"]["t6"]["replay"] if r["fallback_choice"] is not None}
    baseline = prior.choice_matrix(rows, replacements)
    original = np.rint(N*baseline).astype(np.int16)
    fixed = np.zeros_like(original[:, :4])
    for i, c in replacements.items():
        row = rows[i]
        fixed[prior.GROUPS.index((row["noise_level"], row["label"])), c] += 1
    prior.require(all(original[prior.GROUPS.index(cell), rival] == 0 for cell, rival in FOCAL.items()) and
                  all(abs(x-report["arms"]["t6"]["with_fallback"][k]) < prior.TOLERANCE
                      for k,x in prior.metrics(target,baseline).items()),
                  "Fixed archived fallback outcomes did not replay")
    margins = fold["human_human_margins"]
    answers = {arm:frontier(list(zip(original,fixed,strict=True)),target,margins["choice_jsd"],arm)
               for arm in ARMS}
    for arm in answers.values():
        arm["JSD_witness_meets_accuracy_margin"] = arm["witness_metrics"]["accuracy_mae"] <= margins["accuracy"]
    result = dict(schema="goal44_k4_t6_ordinary_choice_result_v1", status="verified_ownTRAIN_optimistic_count_bound",
                  registration=lock, images=len(rows), ordinary_editable=len(rows)-sum(r["timeout"] or r["tie"]
                      for r in rows.values()), margins=margins, arms=answers, human_held_outcomes_read=False,
                  new_native_paths=0, candidate_fits=0, human_fit_accepted=False, goal_complete=False,
                  actual_process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall)
    save_new(OUT,result)
    return dict(report=prior.reference(OUT), arms={k:{f:v[f] for f in ("minimum_ordinary_changes_to_JSD_margin",
                "minimum_attainable_JSD","JSD_witness_meets_accuracy_margin")} for k,v in answers.items()})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    sub.add_parser("register")
    audit = sub.add_parser("audit")
    audit.add_argument("--sha256",required=True)
    args = parser.parse_args()
    print(save_new(PLAN,dict(**plan(),recorded_at=now())) if args.action=="register" else run(args.sha256))

