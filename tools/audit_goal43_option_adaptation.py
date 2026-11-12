"""Bound causal option-specific sensory adaptation with fixed protected input."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from tools import audit_goal42_temporal_rank_feasibility as prior
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


OUT = prior.k3.WORK / "pooled_human_fit_20261112_v43"
PREVIOUS = prior.k3.OUT / "causal_challenger_weight_01.json"
PREVIOUS_SHA = "9e5e017a5b911ee9664f538117338387e5cbe684afc1f6be494a0bf7947a02a8"
SCHEMA = "goal43_option_specific_sensory_adaptation_capacity_v1"
HORIZON_MS = 250
HISTORY_TICKS = 500
HALF_SATURATION_HZ = 40.
MAX_STRENGTH = .5
GUARDS = ("all_original_easy_unique", "original_correct_easy_unique")
FOCAL_TARGETS = {"3class": (9,), "4class": (4, 5)}
DESIGN = dict(
    schedule="At each bin start, average each option's unmodified Hz over the previous 50 ms. "
             "Treat the pre-onset portion as zero additional sensory rate. The 0.1 ms grid and bin overlap are exact.",
    formula="For history mean m_k, h_k=m_k/(40Hz+m_k). Let h_bar be the current sensory-rate-weighted mean of h. "
            "Deliver r'_k=r_k*(1+strength*(h_bar-h_k)), or zero for a blank bin. No true class, noise, image identifier or future bin enters the transform.",
    guarantees="Exactly conserve per-bin sensory mass up to roundoff, preserve zero rate support, and bound each option multiplier to [0.5,1.5]. "
               "Shared 50ms/40Hz rule across K3 and K4; one scalar strength per task, same scalar for all images.",
    scope="Original source_0 ownTRAIN rates of K3 t11 (420) and K4 W0 (560), first 250 ms after onset. "
          "No human rows, held outcomes, simulated trials or new fit.",
    upper="Enumerate all breakpoints of the affine winner/rival margins over strength in [0,.5], then all interval midpoints. "
          "Count focal ties in a generous envelope; separately require a strict witnessed replay. Protect either all original unique "
          "easy input leaders or the originally correct unique leaders at 68% and 74% noise. Both guards are fixed.",
    targets="Previously published human shares imply illustrative equal-image deterministic targets 9/28 for Cow92 to Dog and "
            "simultaneously 4/28 Cup92 to Pear and 5/28 Pear92 to Cup. These are feasibility references, not human-fit acceptance thresholds.",
    interpretation="A capacity failure excludes this one deterministic sensory rule under the stated guards. "
                   "A pass justifies a separate grouped TRAIN behavior comparison before any native dispatch. This does not bound stochastic Wang.",
)


def output_path(path):
    path = path.resolve()
    require(path.parent == OUT.resolve() and path.suffix == ".json" and not path.exists(),
            "A fresh JSON result under Goal43 work is required")
    return path


def plan():
    previous = prior.k3.fixed(PREVIOUS, PREVIOUS_SHA)
    previous_report = read(checked(previous))
    require(previous_report["status"] == "verified_ownTRAIN_causal_rule_screen"
            and not any(previous_report["qualifies_bounded_native_test"].values()),
            "Verified negative causal common gain required")
    previous_lock = read(checked(previous_report["registration"]))
    return dict(schema=SCHEMA, status="locked_before_adaptation_scoring", design=DESIGN,
                previous_screen=previous, input_registration=previous_lock["input_lock"],
                source_files=[bind(__file__), bind(prior.__file__)],
                held_outcomes_allowed=False, raw_human_rows_allowed=False)


def adaptation_direction(rates, ticks):
    require(rates.ndim == 3 and rates.shape[1] == len(ticks)-1 and np.isfinite(rates).all()
            and np.all(rates >= 0) and np.all(np.diff(ticks) > 0), "Invalid original sensory rates")
    start = ticks[:-1]
    stop = ticks[1:]
    weights = np.maximum(0, np.minimum(start[:, None], stop[None, :])
                         - np.maximum(start[:, None]-HISTORY_TICKS, start[None, :]))
    past = np.einsum("ut,ntk->nuk", weights / HISTORY_TICKS, rates)
    h = past / (HALF_SATURATION_HZ + past)
    total = rates.sum(axis=2, keepdims=True)
    average = np.divide((rates*h).sum(axis=2, keepdims=True), total,
                        out=np.zeros_like(total), where=total > 0)
    return rates * (average - h)


def paired_margins(base, change, rows, options):
    rivals = np.arange(base.shape[1])[None, :] != options[:, None]
    a = base[rows, options, None] - base[rows]
    b = change[rows, options, None] - change[rows]
    return a[rivals].reshape(len(rows), -1), b[rivals].reshape(len(rows), -1)


def all_cells(margins, threshold):
    a, b = margins
    varying = b != 0.
    roots = (threshold-a[varying]) / b[varying]
    edges = np.unique(np.r_[0., roots[(roots > 0.) & (roots < MAX_STRENGTH)], MAX_STRENGTH])
    return np.sort(np.r_[edges, edges[:-1]+np.diff(edges)/2.])


def envelope(easy, focal, targets, threshold):
    a = np.concatenate([easy[0], *[group[0] for group in focal]], axis=0)
    b = np.concatenate([easy[1], *[group[1] for group in focal]], axis=0)
    cells = all_cells((a,b), threshold)
    maximum = np.zeros(len(focal), dtype=int)
    best_count, best = -1, None
    simultaneous = None
    feasible = 0
    for strength in cells:
        if not np.all(easy[0] + strength*easy[1] >= threshold):
            continue
        feasible += 1
        count = np.array([np.sum(np.all(offset + strength*direction >= threshold, axis=1))
                          for offset, direction in focal])
        maximum = np.maximum(maximum, count)
        if count.sum() > best_count:
            best_count, best = int(count.sum()), dict(strength=float(strength), counts=count.tolist())
        if simultaneous is None and np.all(count >= targets):
            simultaneous = dict(strength=float(strength), counts=count.tolist())
    require(feasible > 0 and best is not None, "Unchanged strength must preserve easy reference leaders")
    return dict(cells_checked=len(cells), cells_preserving_easy=feasible, max_per_direction=maximum.tolist(),
                max_combined=best_count, best=best, meets_all_targets=simultaneous)


def analyze(task, data, ticks):
    rates, labels, noise = (data[name] for name in ("rates", "labels", "noise"))
    direction = adaptation_direction(rates, ticks)
    max_rates = rates + MAX_STRENGTH*direction
    np.testing.assert_allclose(max_rates.sum(2), rates.sum(2), rtol=1e-14, atol=1e-12)
    require(np.array_equal(max_rates == 0., rates == 0.) and float(max_rates.max()) <= 10000.,
            "Zero support or Hz domain changed")
    widths = prior.window_overlap(ticks, HORIZON_MS)
    weights = widths / widths.sum()
    base, change = (np.einsum("ntk,t->nk", x, weights) for x in (rates, direction))
    leader = base.argmax(1)
    indices = np.arange(len(base))
    orig_gaps = paired_margins(base, change, indices, leader)[0].min(1)
    easy = np.isin(noise, (.68,.74)) & (orig_gaps > prior.RANK_TOL)
    targets = FOCAL_TARGETS[task]
    focal_rows = [np.flatnonzero((labels == true) & (noise == .92)) for true,_ in prior.FOCAL[task]]
    require(all(len(rows) == 28 for rows in focal_rows), "Focal coverage differs")
    focal_options = [np.full(len(rows), option) for rows,(_,option) in zip(focal_rows,prior.FOCAL[task],strict=True)]
    focal = [paired_margins(base, change, rows, options) for rows,options in zip(focal_rows,focal_options,strict=True)]
    fixed_counts = [int(np.sum(np.all(offset > prior.RANK_TOL, axis=1))) for offset,_ in focal]
    guards = {}
    for name, subset in zip(GUARDS, (easy, easy & (leader == labels)), strict=True):
        rows = np.flatnonzero(subset)
        constraints = paired_margins(base, change, rows, leader[rows])
        optimistic = envelope(constraints, focal, targets, -prior.RANK_TOL)
        strict = envelope(constraints, focal, targets, prior.RANK_TOL)
        for witness in (strict["best"], strict["meets_all_targets"]):
            if witness is None:
                continue
            physical = np.einsum("ntk,t->nk", rates + witness["strength"]*direction, weights)
            zeros = np.zeros_like(physical)
            kept = paired_margins(physical, zeros, rows, leader[rows])[0]
            replay = [int(np.sum(np.all(paired_margins(physical, zeros, rr, oo)[0] >= prior.RANK_TOL*.99, axis=1)))
                      for rr,oo in zip(focal_rows,focal_options,strict=True)]
            require(np.all(kept >= prior.RANK_TOL*.99) and replay == witness["counts"],
                    "Independent physical schedule replay disagrees")
        guards[name] = dict(protected_easy=len(rows), optimistic=optimistic, strict_replayed=strict)
    return dict(focal_names=[prior.CHOICES[task][a]+"_to_"+prior.CHOICES[task][b] for a,b in prior.FOCAL[task]],
                archived_fixed_counts=fixed_counts, illustrative_targets=list(targets), guards=guards,
                active_images=int(np.any(direction != 0., axis=(1,2)).sum()), images=len(rates),
                rank_screen_passed=guards[GUARDS[1]]["strict_replayed"]["meets_all_targets"] is not None)


def run(registration, sha, output):
    cpu, wall = process_time(), perf_counter()
    output = output_path(output)
    lock_ref = prior.k3.fixed(registration, sha)
    lock = read(checked(lock_ref))
    require({key:value for key,value in lock.items() if key != "recorded_at"} == plan(), "Frozen design differs")
    with reserve(OUT.parent / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        ticks, data = prior.physical_inputs(read(checked(lock["input_registration"])))
        results = {task:analyze(task, values, ticks) for task,values in data.items()}
    return save_new(output, dict(schema=SCHEMA, status="verified_ownTRAIN_rank_capacity", registration=lock_ref,
                                 results=results, process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall,
                                 raw_human_rows_opened=False, held_outcomes_opened=False, new_native_paths=0,
                                 human_fit_accepted=False, recorded_at=now()))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("register", "run"):
        sub = commands.add_parser(command)
        sub.add_argument("--output", type=Path, required=True)
        if command == "run":
            sub.add_argument("--registration", type=Path, required=True)
            sub.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.command == "register":
        print(save_new(output_path(args.output), dict(**plan(), recorded_at=now())))
    else:
        print(run(args.registration, args.sha256, args.output))


if __name__ == "__main__":
    main()
