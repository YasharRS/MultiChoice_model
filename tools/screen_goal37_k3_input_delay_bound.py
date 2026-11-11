"""Test whether bounded causal delay could change early K3 input ranks."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from tools.kaggle_parallel_vision import state_lock, write_json
from tools.protected_kinetic_api import bind, read


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work" / "pooled_human_fit_20261111_v37"
RESEARCH = ROOT / "research"
SCOPE = RESEARCH / "GOAL37_K3_RESIDUAL_INFORMATION_20261111.json"
REVIEW = RESEARCH / "GOAL37_K3_RESIDUAL_INFORMATION_REVIEW_20261111.json"
TRANSFER = RESEARCH / "GOAL37_K3_COMPETITION_HISTORY_TRANSFER_20261111.json"
CLASSES = ("cow", "dog", "horse")
PREFIXES = (300., 1000.)
DELAY = 100.
TOL = 1e-12
SCHEMA = "goal37_k3_input_delay_bound_registration_v1"


def require(test, message):
    if not test:
        raise ValueError(message)


def checked(binding):
    path = Path(binding["path"]).resolve(strict=True)
    require(bind(path) == binding, "Immutable input changed: " + path.name)
    return path


def fresh(path, payload):
    path = path.resolve()
    require(path.is_relative_to(WORK.resolve()) and path.parent.is_dir(), "Use a new Goal37 work path")
    with state_lock(path):
        require(not path.exists(), "Preserve the original diagnostic")
        write_json(path, payload)
    return payload


def register(output):
    start = time.process_time()
    scope, independent = read(SCOPE), read(REVIEW)
    require(independent["status"] == "verified_conditional_residual_gate_not_passed"
            and independent["plan"] == bind(SCOPE) and independent["exact_input_reproduced"]
            and not independent["outer_held_outcomes_scored"], "Existing exact t11 input proof required")
    native = scope["inputs"]["frozen_inputs"]
    checked(native)
    return fresh(output, dict(schema=SCHEMA, status="registered_before_rank_analysis",
        source=bind(__file__), previous_cost_review=bind(TRANSFER), scope=bind(SCOPE),
        original_input_review=bind(REVIEW), ownTRAIN_rates=native, protocol=scope["inputs"]["protocol"],
        maximum_delay_ms=DELAY, prefixes_ms=list(PREFIXES), images=420, context="source_0", task="3class",
        design="Each nonnegative component may be delayed by at most 100 ms, with no advance, gain change or "
               "cross-class transfer. Because every prefix integral is monotone, the largest possible lead "
               "for a class uses zero delay on that class and the maximum delay on both rivals. Allow the "
               "three delays to differ across images only to upper-bound any fixed class-delay rule. "
               "Report input ranks and temporal mass, not decision predictions.",
        rationale="Test whether the known weak dog input could reflect delayed evidence rather than low "
                  "amplitude. The delay limit is twice the original 50 ms dwell. No selection on human scores.",
        registered_at=datetime.now(timezone.utc).isoformat(), actual_process_seconds=time.process_time()-start,
        human_outcomes_read=False, native_runs=0, goal_complete=False))


def integrate(rates, edges_ms, end_ms):
    width_ms = np.diff(edges_ms)
    used_seconds = np.clip(end_ms - edges_ms[:-1], 0, width_ms) * .001
    return np.einsum("nbk,b->nk", rates, used_seconds)


def winners(mass, rivals):
    rival_peak = np.stack([np.max(rivals[:, [j for j in range(3) if j != k]], axis=1)
                           for k in range(3)], axis=1)
    return (mass > TOL) & (mass - rival_peak > TOL)


def temporal_median(rates, edges):
    widths = np.diff(edges) * .001
    mass = rates * widths[None, :, None]
    total = mass.sum(axis=1)
    cum = mass.cumsum(axis=1)
    target = total * .5
    first = (cum >= target[:, None, :]).argmax(axis=1)
    n, k = np.indices(first.shape)
    value = np.full(total.shape, np.nan)
    valid = total > TOL
    last_mass = mass[n, first, k]
    prior = cum[n, first, k] - last_mass
    value[valid] = (edges[first][valid] +
                    (target[valid] - prior[valid]) / last_mass[valid] * widths[first][valid] * 1000)
    return value


def summarize(rates, edges, labels, noise):
    median = temporal_median(rates, edges)
    full_mass = integrate(rates, edges, 1000.)
    dog_rival = np.array([0, 2])[np.argmax(full_mass[:, [0, 2]], axis=1)]
    indices = np.arange(len(rates))
    dog_latency_delta = median[:, 1] - median[indices, dog_rival]
    groups = []
    for prefix in PREFIXES:
        ordinary = integrate(rates, edges, prefix)
        slowest = integrate(rates, edges, prefix - DELAY)
        baseline, attainable = winners(ordinary, ordinary), winners(ordinary, slowest)
        require(np.all(~baseline | attainable), "Optimistic delay bound lost an existing leader")
        for n in sorted(set(noise)):
            for label, label_name in enumerate(CLASSES):
                mask = (noise == n) & (labels == label)
                require(int(mask.sum()) == 28, "Original ownTRAIN class/noise support changed")
                t50 = [[float(x) for x in median[mask, k] if np.isfinite(x)] for k in range(3)]
                group = dict(prefix_ms=prefix, true_class=label_name, noise=float(n), images=28,
                    ordinary_leaders=dict(zip(CLASSES, baseline[mask].sum(axis=0).tolist())),
                    optimistic_attainable_leaders=dict(zip(CLASSES, attainable[mask].sum(axis=0).tolist())),
                    additional_attainable_leaders=dict(zip(CLASSES, (attainable & ~baseline)[mask].sum(axis=0).tolist())),
                    median_t50_ms={name: float(np.median(v)) if v else None for name, v in zip(CLASSES, t50)},
                    positive_support={name: len(v) for name, v in zip(CLASSES, t50)})
                if label == 0 and n == .92:
                    rival = ordinary[indices, dog_rival]
                    available = mask & (rival > TOL)
                    timing = dog_latency_delta[mask & np.isfinite(dog_latency_delta)]
                    group.update(paired_dog_relative_to_strongest_full_window_rival=dict(
                        integrated_rate_ratio_median=float(np.median(ordinary[available, 1] / rival[available])),
                        t50_difference_median_ms=float(np.median(timing)), positive_timing_pairs=len(timing),
                        t50_dog_lag_above_one_bin=int(np.sum(timing > 1000 / 30))))
                groups.append(group)
    return groups


def run(plan_path, digest, output):
    start = time.process_time()
    binding = bind(plan_path)
    plan = read(plan_path)
    require(binding["sha256"] == digest and plan["source"] == bind(__file__)
            and plan["schema"] == SCHEMA and plan["maximum_delay_ms"] == DELAY
            and tuple(plan["prefixes_ms"]) == PREFIXES and not plan["human_outcomes_read"],
            "Only the prospective fixed-delay bound can be evaluated")
    for field in ("previous_cost_review", "scope", "original_input_review", "protocol"):
        checked(plan[field])
    protocol = read(plan["protocol"]["path"])["tasks"]["3class"]["folds"]["source"][0]
    with np.load(checked(plan["ownTRAIN_rates"]), allow_pickle=False) as data:
        rates = data["physical_additional_rates_Hz"]
        labels, noise, sources = data["labels"], data["noise"], data["source_ids"]
        lengths = data["bin_lengths_seconds"]
        require(rates.shape == (420, 30, 3) and rates.dtype == np.float64 and np.all(np.isfinite(rates))
                and np.all(rates >= 0) and np.all(rates * .0001 <= 1)
                and len(set(data["index"])) == 420 and set(sources) == set(protocol["train_ids"])
                and len(set(zip(sources, noise))) == 420 and lengths.shape == (30,) and np.all(lengths > 0)
                and abs(float(lengths.sum()) - 1.) <= TOL, "Exact original ownTRAIN physical input differs")
        edges = np.r_[0., np.cumsum(lengths) * 1000.]
        cells = summarize(rates, edges, labels, noise)
    focal = [row for row in cells if row["true_class"] == "cow" and row["noise"] == .92]
    return fresh(output, dict(schema="goal37_k3_input_delay_bound_result_v1", status="complete",
        registration=binding, source=bind(__file__), verified_input_images=420,
        verified_ownTRAIN_sources=len(set(sources)), maximum_delay_ms=DELAY,
        focal_cow92=focal, cells=cells, no_fit=True, human_outcomes_read=False,
        new_native_paths=0, decision_rule_selected=False, human_fit_accepted=False, goal_complete=False,
        actual_process_seconds=time.process_time()-start, recorded_at=datetime.now(timezone.utc).isoformat()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--register", type=Path)
    cli.add_argument("--plan", type=Path)
    cli.add_argument("--plan-sha256")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.register and not any((args.plan, args.plan_sha256, args.output)):
        result = register(args.register)
    elif args.plan and args.plan_sha256 and args.output and not args.register:
        result = run(args.plan, args.plan_sha256, args.output)
    else:
        cli.error("Use --register alone or supply --plan, --plan-sha256 and --output")
    print(json.dumps({k: result.get(k) for k in ("status", "focal_cow92", "actual_process_seconds")}))


if __name__ == "__main__":
    main()
