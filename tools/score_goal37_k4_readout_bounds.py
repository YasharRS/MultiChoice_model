"""Score exact per-cell optimistic bounds from the archived K4 reachability proof."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from fractions import Fraction
import json
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import rel_entr

from tools.kaggle_parallel_vision import state_lock, write_json
from tools.log_gain_native_api import bind, read, sha


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read_exact(path, digest):
    need(sha(path) == digest, "Certified input changed")
    return read(path)


def per_cell(paths, human_counts, label, field):
    """Minimum attainable error for arbitrary per-path selection among reachable winners."""
    n = len(paths)
    human = np.array(human_counts, dtype=np.int64)
    need(n == 84 and human.shape == (6,) and human.sum() == 560, "Original balanced cell support differs")
    allowed = np.zeros((n, len(human)), dtype=bool)
    allowed[:, :4] = np.asarray([row[field] for row in paths]) >= 0
    allowed[:, -1] = ~allowed[:, :4].any(1)
    target = Fraction(int(human[label]), int(human.sum()))
    can_correct = allowed[:, label]
    must_correct = can_correct & (allowed.sum(1) == 1)
    lo, hi = int(must_correct.sum()), int(can_correct.sum())
    accuracy = min(abs(Fraction(count, n) - target) for count in range(lo, hi + 1))

    # Each category provides n slots. Incremental JSD is convex in the count.
    # Assigning a path to any slot for a reachable winner permits every feasible count.
    h = human / human.sum()
    frequencies = np.arange(n + 1) / n
    midpoint = (h[:, None] + frequencies) / 2
    contribution = (rel_entr(h[:, None], midpoint) + rel_entr(frequencies, midpoint)) / (2 * np.log(2))
    costs = np.diff(contribution, axis=1)
    need(np.min(np.diff(costs, axis=1)) >= -1e-14, "JSD cost is not convex")
    matrix = np.where(allowed[:, :, None], costs, np.inf).reshape(n, -1)
    path_index, slot = linear_sum_assignment(matrix)
    category = slot // n
    need(len(path_index) == n and np.all(allowed[path_index, category]), "Assignment escaped eligible choices")
    histogram = np.bincount(category, minlength=len(human))
    jsd = float(contribution[np.arange(len(human)), histogram].sum())
    incremental = float(contribution[:, 0].sum() + matrix[path_index, slot].sum())
    need(abs(jsd - incremental) <= 1e-12, "Assignment cost and reconstructed JSD disagree")
    return dict(min_correct=lo, max_correct=hi, accuracy_error=float(accuracy),
                accuracy_error_exact=str(accuracy), JSD_error=jsd)


def score(reach, omission):
    need(reach["status"] == "complete" and omission["status"] == "verified_cached_diagnostic"
         and reach["actual_paths"] == 3360 and omission["actual_paths_per_arm"] == 1680
         and omission["original_ownTRAIN_images"] == 560
         and omission["original_human_TRAIN_observations"] == 11200
         and not reach["outer_held_outcomes_scored"] and not omission["held_human_outcomes_read"],
         "Require the original paired TRAIN support and certified archives")
    margins = omission["original_margins"]
    result = {}
    for arm in ("a1", "a1p5"):
        old_cells = {(row["noise"], row["true_class"]): row for row in omission["records"][arm]["cells"]}
        native = reach["arms"][arm]
        need(len(native["paths"]) == 1680 and len(native["cells"]) == len(old_cells) == 20,
             "Incomplete original class/noise cells")
        result[arm] = {}
        for field, name in (("earliest_valid_ticks", "original_50ms_dwell"),
                            ("earliest_no_dwell_ticks", "optimistic_no_dwell")):
            cells = []
            for cell in native["cells"]:
                noise, label, cls = cell["noise"], cell["label"], cell["class_name"]
                paths = [row for row in native["paths"] if row["noise"] == noise and row["label"] == label]
                old = old_cells[(noise, cls)]
                need(sum(r["chosen"] == label for r in paths) == old["actual_native_counts"][label]
                     and sum(r["chosen"] == -1 for r in paths) == old["actual_omissions"],
                     "Paired paths differ from earlier recount")
                metrics = per_cell(paths, old["human_counts"], label, field)
                need(all(metrics[key] == cell[field][key] for key in ("min_correct", "max_correct")),
                     "Separate cell bounds disagree")
                cells.append(dict(noise=noise, class_name=cls, **metrics))
            minimum_mae = sum(Fraction(c["accuracy_error_exact"]) for c in cells) / len(cells)
            minimum_jsd = sum(c["JSD_error"] for c in cells) / len(cells)
            result[arm][name] = dict(
                cells=cells, minimum_accuracy_mae=float(minimum_mae), minimum_accuracy_mae_exact=str(minimum_mae),
                minimum_choice_JSD=minimum_jsd, can_reach_accuracy_margin=float(minimum_mae) <= margins["accuracy"],
                can_reach_choice_JSD_margin=minimum_jsd <= margins["choice_jsd"])
    return result


def main():
    cli = ArgumentParser(description=__doc__)
    for flag in ("reachability", "omission", "output"):
        cli.add_argument("--" + flag, type=Path, required=True)
    cli.add_argument("--reachability-sha256", required=True)
    cli.add_argument("--omission-sha256", required=True)
    args = cli.parse_args()
    output = args.output.resolve()
    need(output.is_relative_to(Path(__file__).resolve().parents[2] / "work") and output.parent.is_dir(),
         "Use an unused output in work")
    with state_lock(output):
        need(not output.exists(), "Preserve the existing evaluation")
        start = time.process_time()
        reach = read_exact(args.reachability, args.reachability_sha256)
        omission = read_exact(args.omission, args.omission_sha256)
        comparison = score(reach, omission)
        result = dict(schema="goal37_k4_readout_oracle_choice_bound_v1", status="complete",
                      recorded_at=datetime.now(timezone.utc).isoformat(),
                      source=bind(__file__), reachability=bind(args.reachability), omission=bind(args.omission),
                      original_margins=omission["original_margins"], arms=comparison,
                      scope="Optimistic independent reachable-winner assignments within each original TRAIN cell. "
                            "The individual accuracy and JSD optima can use different assignments. "
                            "They do not define a shared causal readout or replace any actual response.",
                      outer_held_outcomes_scored=False, new_native_paths=0, actual_process_seconds=time.process_time()-start,
                      new_behavioral_fits=0, human_fit_accepted=False, goal_complete=False)
        write_json(output, result)
    print(json.dumps({arm: {name: {key: value for key, value in info.items() if key != "cells"}
                            for name, info in modes.items()} for arm, modes in comparison.items()}))


if __name__ == "__main__":
    main()
