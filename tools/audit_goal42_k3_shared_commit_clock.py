"""Bound a stimulus-independent random commit clock on exact t11 trajectories."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import linprog
from scipy.spatial.distance import jensenshannon
from threadpoolctl import threadpool_limits

from tools import audit_goal37_k3_readout_bounds as old
from tools import audit_goal42_k3_dual_contender_trigger as archive
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


SCHEMA = "goal42_K3_stimulus_independent_commit_clock_capacity_v1"
MARGIN = "accuracy"
N, K, G, CLOCK = 420, 3, 15, 30000
DWELL, WINDOW, THRESHOLD = 500, 500, 240
GATES = np.arange(500, CLOCK, dtype=np.int32)
GROUPS = [(noise, label) for noise in (.68, .74, .8, .86, .92) for label in range(K)]
POLICY = dict(
    scope="420 exact t11 source_0 ownTRAIN R0 traces and 8,400 already sealed aggregate choices.",
    mechanism="Draw the availability gate from one fixed distribution independent of stimulus, population, outcome and neural state. "
              "Use the actual first unique leader strictly over 20 Hz for the locked 50 ms dwell following that gate. "
              "One candidate for every original 0.1 ms tick between stimulus onset and simulation end.",
    capacity="All convex mixtures over distinct archive response histograms, retaining the original global timeout and "
             "max absolute pooled response-bias caps. Optimize accuracy MAE over original 15 equally weighted cells. "
             "Separately maximize focal Cow92 Dog probability under the same caps.",
    limitations="Reweighting existing physical trajectories supplies conditional expected responses only. "
                "This is a necessary capacity test for this clock family, not an independent prediction test or new neural repeats. "
                "It does not fit reporting endpoints, enforce easy/nominal controls or infer uncertainty beyond R0.",
)
DOSE_CHOICE_SHA = "fba0a03bc52cd8885ef65e7523f12c4d6cfeda5d225476854c1d1eacf7916ec6"


def source_bindings():
    return [bind(Path(path)) for path in (__file__, old.__file__, archive.__file__)]


def refs():
    native = archive.fixed_ref(archive.R0, archive.R0_SHA)
    return dict(native=native, ownTRAIN=read(checked(native))["plan"],
                controls=archive.fixed_ref(archive.OUT / "k3_input_off_choice_01.json", DOSE_CHOICE_SHA))


def register(output):
    return save_new(archive.output_path(output), dict(
        schema=SCHEMA, status="locked_before_clock_capacity_scoring", registration_time=now(),
        inputs=refs(), sources=source_bindings(), policy=POLICY, held_outcomes_allowed=False,
        raw_human_rows_allowed=False, new_simulation_allowed=False))


def gate_decisions(counts, gates=GATES, *, dwell=DWELL, threshold=THRESHOLD):
    """Read all gate choices exactly from disjoint runs of a threshold-ready unique leader."""
    require(counts.ndim == 2 and counts.shape[0] == K and counts.dtype.kind in "iu", "Invalid rolling counts")
    require(np.all(np.diff(gates) >= 0) and len(gates) > 0 and 0 <= gates[0] <= gates[-1] < counts.shape[1],
            "Gate ticks outside the original clock")
    # Exclude all pre-stimulus entries from eligibility. Dwell has to begin at/after the gate.
    peaks = counts.max(axis=0)
    labels = np.where((peaks > threshold) & (np.sum(counts == peaks, axis=0) == 1),
                      counts.argmax(axis=0), -1)
    edges = np.flatnonzero(np.diff(np.r_[-2, labels, -2]))
    starts, ends = edges[:-1], edges[1:]
    legal = (ends - starts > dwell) & (labels[starts] >= 0)
    starts, ends = starts[legal], ends[legal]
    j = np.searchsorted(ends - dwell - 1, gates, side="left")
    found = j < len(starts)
    choices = np.full(len(gates), 4, dtype=np.uint8)
    ticks = np.full(len(gates), -1, dtype=np.int32)
    ticks[found] = np.maximum(starts[j[found]], gates[found]) + dwell
    choices[found] = labels[starts[j[found]]]
    return choices, ticks


def archived_histograms(native, plan):
    require(native["exact_archived_images"] == N and not native["held_human_outcomes_read"]
            and plan["archived_policy"] == old.POLICY and not plan["held_human_outcomes_read"],
            "Exact protected R0/readout scope differs")
    by_batch = defaultdict(list)
    rows = native["per_path_attainable_ticks"]
    for row in rows:
        by_batch[row["physical_path"]["batch"]].append(row)
    with np.load(checked(plan["frozen_inputs"]), allow_pickle=False) as z:
        owned = {int(i): (str(source), int(label), float(noise), hz) for i, source, label, noise, hz in zip(
            z["index"], z["source_ids"], z["labels"], z["noise"], z["physical_additional_rates_Hz"], strict=True)}
    fold = read(checked(plan["protocol"]))["tasks"]["3class"]["folds"]["source"][0]
    require(len(rows) == len(owned) == N and {r[0] for r in owned.values()} == set(fold["train_ids"])
            and {r["index"] for r in rows} == set(owned)
            and plan["ownTRAIN_signature"] == fold["train_signature"], "Original ownTRAIN inputs differ")
    histogram = np.zeros((len(GATES), G, 5), dtype=np.int16)
    all_ticks = np.arange(len(GATES))
    origin = int(old.ORIGINAL_GATE_TICK - GATES[0])
    for batch, selected in sorted(by_batch.items()):
        prefix = f"human_outputs/batches/batch_{batch:04d}"
        files = native["exact_input_artifacts"]
        meta = read(checked(files[prefix + "/batch.json"]))
        with np.load(checked(files[prefix + "/activity.npz"]), allow_pickle=False) as z:
            counts, clock, evidence, gain = z["pool_counts"], z["time_ms"], z["input_evidence"], float(z["gain_hz"])
        require(counts.shape == (20, K, CLOCK) and counts.dtype.kind in "iu"
                and 0 <= counts.min() and counts.max() <= 240
                and np.allclose(clock, np.arange(CLOCK) * .1, atol=1e-8, rtol=0)
                and meta["decision_readout_policy"] == plan["archived_policy"]
                and meta["model_sha256"] == plan["frozen_head_sha256"], "Protected clock or pool identity changed")
        for row in selected:
            idx, physical = row["index"], row["physical_path"]
            slot = physical["slot"]
            source, label, noise, hz = owned[idx]
            item = meta["items"][slot]
            require(physical["version"] == 1 and physical["seed"] == meta["native_seed"]
                    and (item["index"], item["source_id"], item["label"], item["noise_level"],
                         item["expected_slot"], item["repeat"]) == (idx, source, label, noise, slot, 0)
                    and (row["label"], row["noise"]) == (label, noise)
                    and np.allclose(gain * evidence[slot], hz, atol=1e-13, rtol=1e-15),
                    "Protected row, physical slot or exact input changed")
            decision, commit = gate_decisions(archive.rolling_counts(counts[slot]))
            require(decision[origin] == (row["original_choice"] if row["original_choice"] >= 0 else 4)
                    and commit[origin] == row["original_decision_tick"], "Exact protected decision failed replay")
            histogram[all_ticks, GROUPS.index((noise, label)), decision] += 1
    require(np.all(histogram.sum(axis=2) == 28) and not histogram[:, :, 3].any(),
            "Require 28 paths and separate rejects in every cell")
    return histogram, origin


def choice_metrics(matrix, target):
    correct = (np.arange(G), np.array([label for _, label in GROUPS]))
    return dict(
        accuracy_mae=float(np.mean(abs(matrix[correct] - target[correct]))),
        choice_jsd=float(np.mean(jensenshannon(matrix, target, axis=1, base=2) ** 2)),
        max_response_bias=float(abs((matrix - target).mean(axis=0)[:K]).max()),
        tie_fraction=float(matrix[:, 3].mean()), timeout_fraction=float(matrix[:, 4].mean()),
    )


def solve_capacity(bank, target, protected, *, focal_only=False):
    """Solve a relaxed mixture and check optimal primal/dual certificates."""
    m = len(bank)
    n = m if focal_only else m + G
    response = bank.mean(axis=1)[:, :K].T
    population = target.mean(axis=0)[:K]
    max_bias = protected["max_response_bias"]
    a = np.vstack((response, -response, bank[:, :, 4].mean(axis=1)))
    rhs = np.r_[population + max_bias, -population + max_bias, protected["timeout_fraction"]]
    c = np.zeros(n)
    if focal_only:
        c[:] = -bank[:, GROUPS.index((.92, 0)), 1]
    else:
        correct = bank[:, np.arange(G), [label for _, label in GROUPS]].T
        human_correct = target[np.arange(G), [label for _, label in GROUPS]]
        a = np.vstack((np.c_[a, np.zeros((len(rhs), G))],
                       np.c_[correct, -np.eye(G)], np.c_[-correct, -np.eye(G)]))
        rhs = np.r_[rhs, human_correct, -human_correct]
        c[m:] = 1. / G
    equality = np.r_[np.ones(m), np.zeros(n - m)]
    result = linprog(c, A_ub=a, b_ub=rhs, A_eq=equality[None], b_eq=[1.], bounds=(0, None),
                     method="highs", options={"primal_feasibility_tolerance": 1e-9,
                                               "dual_feasibility_tolerance": 1e-9})
    require(result.success and result.status == 0, "Clock mixture optimizer failed")
    y, z = result.ineqlin.marginals, result.eqlin.marginals
    dual = float(rhs @ y + z[0])
    primal = float(c @ result.x)
    residual = float(max(np.max(a @ result.x - rhs), abs(equality @ result.x - 1.), -np.min(result.x), 0.))
    dual_residual = float(max(np.max(a.T @ y + equality * z[0] - c), np.max(y), 0.))
    require(residual <= 1e-8 and dual_residual <= 1e-8 and abs(primal - dual) <= 1e-8,
            "Clock mixture primal or dual certificate failed")
    weights = result.x[:m]
    matrix = np.einsum("s,sgk->gk", weights, bank)
    metrics = choice_metrics(matrix, target)
    observed = float(matrix[GROUPS.index((.92, 0)), 1]) if focal_only else metrics["accuracy_mae"]
    require(abs(observed - (-primal if focal_only else primal)) <= 1e-8, "Replay differs from clock optimum")
    return weights, dict(optimum=observed, primal=primal, dual=dual, primal_violation=residual,
                         dual_violation=dual_residual, metrics=metrics, focal_dog_fraction=float(matrix[12, 1]))


def run(registration, digest, output):
    cpu, wall = process_time(), perf_counter()
    output = archive.output_path(output)
    lock = archive.fixed_ref(registration, digest)
    plan = read(checked(lock))
    require(plan["schema"] == SCHEMA and plan["policy"] == POLICY and plan["inputs"] == refs()
            and plan["sources"] == source_bindings(), "Clock capacity registration changed")
    native, training, comparator = (read(checked(plan["inputs"][k])) for k in ("native", "ownTRAIN", "controls"))
    h = {(r["noise"], r["label"]): r["counts"] for r in training["targets"]}
    require(set(h) == set(GROUPS) and all(sum(row) == 560 for row in h.values()), "Original cell counts differ")
    target = np.asarray([[*h[g][:K], 0, h[g][-1]] for g in GROUPS]) / 560.
    with reserve(archive.OUT.parent / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        histogram, origin = archived_histograms(native, training)
        protected = choice_metrics(histogram[origin] / 28., target)
        for name, value in protected.items():
            require(abs(value - comparator["scores"]["native_t11"][name]) < 1e-12,
                    "Original protected comparator differs")
        _, representative = np.unique(histogram.reshape(len(GATES), -1), axis=0, return_index=True)
        bank = histogram[representative] / 28.
        results = {}
        for name, focal_only in (("minimum_accuracy_error", False), ("maximum_focal_dog", True)):
            weights, record = solve_capacity(bank, target, protected, focal_only=focal_only)
            record["nonzero_representative_clock_weights"] = [
                dict(gate_ms=float(GATES[representative[j]] / 10), weight=float(weights[j]))
                for j in np.flatnonzero(weights > 1e-10)]
            results[name] = record
    margin = training["locked_original_margins"][MARGIN]
    return save_new(output, dict(
        schema=SCHEMA, status="capacity_measured", registration=lock, recorded_at=now(),
        original_ownTRAIN_paths=N, original_human_observations=8400, gate_ticks=len(GATES),
        distinct_aggregate_histograms=len(bank), original_gate_replayed=old.ORIGINAL_GATE_TICK,
        protected=protected, no_image=comparator["scores"]["no_image"],
        original_human_human_accuracy_margin=margin, results=results,
        human_focal_dog_fraction=float(target[GROUPS.index((.92, 0)), 1]),
        can_meet_accuracy_necessary_condition=results["minimum_accuracy_error"]["optimum"] <= margin + 1e-8,
        inference_scope=POLICY["limitations"], native_acceptance_established=False, held_outcomes_opened=False,
        raw_human_rows_opened=False, new_native_paths=0, process_seconds=process_time() - cpu,
        wall_seconds=perf_counter() - wall))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("register", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("--output", type=Path, required=True)
        if name == "run":
            sub.add_argument("--registration", type=Path, required=True)
            sub.add_argument("--sha256", required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    print(register(**args) if command == "register" else run(digest=args.pop("sha256"), **args))


if __name__ == "__main__":
    main()

