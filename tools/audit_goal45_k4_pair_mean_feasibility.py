"""Bound a single class-shared reciprocal mean adjustment before native simulation."""

from argparse import ArgumentParser
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from threadpoolctl import threadpool_limits

from tools import audit_goal45_k4_fixed_total_pulse as pulse
from tools import audit_goal45_k4_tick_pulse as tick
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


PLAN = pulse.OUT / "K4_pair_mean_pulse_feasibility_registration_01.json"
REPORT = pulse.OUT / "K4_pair_mean_pulse_feasibility_01.json"
PAIR = (2, 3)
MAX_SWAP = .25
RATE = pulse.RATES["nominal_preferred_50_24_Hz"]
DURATION = 50
TOL = 1e-9


def design():
    sealed = bind(tick.RESULT)
    require(sealed["sha256"] == "af7bf7920a55a887738c9d7a9aaeb65623a31de84b058c54cfdf3761e288a390",
            "The exact failed native-grid pulse screen is required")
    bound = read(checked(sealed))
    require(not bound["any_pulse_family_covers_both"] and not bound["held_outcomes_read"],
            "The mean-preserving physical result is required")
    return dict(schema="goal45_K4_pair_mean_pulse_feasibility_v1", source=bind(__file__), previous=sealed,
        helpers=[bind(pulse.__file__), bind(tick.__file__)], original_bin_report=bind(pulse.RESULT),
        pair=list(PAIR), maximum_swap=MAX_SWAP, pulse_hz=RATE, pulse_ms=DURATION,
        hypothesis="Increase the expected drive of the weaker member of the fixed Cup/Pear pair by a single symmetric "
                   "linear mixing coefficient common to both classes, all images and every bin. Preserve exact total, "
                   "the other two options, and at least half of the original pairwise contrast. Distinct from learned "
                   "multiclass coupling and previous mean-preserving transient variation.",
        design="A continuous LP finds the minimum common swap that can supply the prior nominal 50.24Hz 50ms "
               "bin-aligned benchmark pulse to both reciprocal focal cells under an optimistic image-aware choice of "
               "pulse start probabilities. Compare the minimum with the physical easy rank cap, derived independently "
               "from all .68/.74 ownTRAIN stimuli at 250, 1000 and final 250ms. Preserve every strict original sensory "
               "leader in those three dose windows in the capped comparison. Check the native-grid feasibility at the "
               "returned coefficient as a sensitivity, with no retuning. Use only published ownTRAIN focal shares.",
        interpretation="An input feasibility diagnostic, not a choice score or a deployable stochastic law. The nominal "
                       "benchmark is a sensory target only. No changes to W0, no held reads, no raw human data or "
                       "new native simulation. The easy sensory proxy does not substitute for native easy choice protection.")


def direction(programs):
    delta = np.zeros_like(programs)
    delta[..., PAIR[0]] = programs[..., PAIR[1]] - programs[..., PAIR[0]]
    delta[..., PAIR[1]] = -delta[..., PAIR[0]]
    return delta


def easy_limits(base, delta, ticks):
    starts, stops = ticks[:-1], ticks[1:]
    windows = ((ticks[0], ticks[0]+2500), (ticks[0], ticks[-1]), (ticks[-1]-2500, ticks[-1]))
    records = []
    for start, stop in windows:
        width = np.maximum(0, np.minimum(stops, stop)-np.maximum(starts, start)) / (stop-start)
        old, change = [np.einsum("t,ntk->nk", width, array) for array in (base, delta)]
        leader = old.argmax(1)
        gap = old[np.arange(len(old)), leader, None] - old
        slope = change[np.arange(len(old)), leader, None] - change
        active = np.sum(gap > TOL, axis=1) == 3
        threatened = (gap > TOL) & (slope < 0.) & active[:, None]
        raw = np.divide(gap, -slope, out=np.full_like(gap, np.inf), where=threatened)
        cap = np.minimum(MAX_SWAP, raw.min(1))
        records.append(dict(start_ms=float(start/10), stop_ms=float(stop/10), strict_leaders=int(active.sum()),
                            swap_cap=float(cap.min()), caps=cap.tolist()))
    return records


def joint_minimum(programs, changes, stimuli, ticks, human, cap):
    rows, columns, values, rhs = [], [], [], []
    groups = {label: [] for label in PAIR}
    column = 1

    def constraint(entries, limit):
        for index, value in entries:
            rows.append(len(rhs))
            columns.append(index)
            values.append(value)
        rhs.append(limit)

    for index, meta in stimuli.items():
        label = meta["label"]
        rival = pulse.focal.FOCAL[label]
        base, slope = programs[index], changes[index, :, rival]
        windows = pulse.intervals(base.sum(1), ticks, RATE, DURATION)
        starts = list(range(column, column+len(windows)))
        column += len(windows)
        groups[label].extend(starts)
        constraint([(option, 1.) for option in starts], 1.)
        for bin_index, (baseline, adjustment) in enumerate(zip(base[:, rival], slope, strict=True)):
            members = [(option, RATE) for option, (first, stop) in zip(starts, windows, strict=True)
                       if first <= bin_index < stop]
            constraint([(0, -adjustment), *members], baseline)

    for label, choices in groups.items():
        constraint([(option, -1.) for option in choices], -28.*human[label])
    objective = np.zeros(column)
    objective[0] = 1.
    matrix = coo_matrix((values, (rows, columns)), shape=(len(rhs), column)).tocsr()
    solution = linprog(objective, A_ub=matrix, b_ub=rhs, bounds=[(0., cap), *[(0., None)]*(column-1)],
                       method="highs-ds")
    require(solution.status in (0, 2), f"Mean shift LP failed: {solution.message}")
    if not solution.success:
        return dict(feasible=False, variables=column, constraints=len(rhs), swap_limit=cap)
    require(np.max(matrix @ solution.x - rhs) < 1e-7, "Returned solution violates the pulse constraints")
    return dict(feasible=True, minimum_swap=float(solution.x[0]), variables=column, constraints=len(rhs), swap_limit=cap)


def replay(programs, changes, stimuli, ticks, fraction):
    altered = programs + fraction*changes
    np.testing.assert_allclose(altered.sum(2), programs.sum(2), atol=TOL, rtol=1e-14)
    np.testing.assert_array_equal(altered[..., :2], programs[..., :2])
    require((altered >= 0.).all() and (altered < 10000.).all(), "Mean shift left the physical domain")
    duration = DURATION*10
    table = {label: [] for label in PAIR}
    for index, meta in stimuli.items():
        program = altered[index]
        rival = pulse.focal.FOCAL[meta["label"]]
        bins, _ = pulse.exact_bound(pulse.intervals(program.sum(1), ticks, RATE, DURATION), program[:, rival]/RATE)
        sampled = np.repeat(program, np.diff(ticks), axis=0)
        actual = tick.exact_bound(sampled.sum(1), sampled[:, rival], RATE, duration)
        require(bins <= actual+TOL, "Bin-aligned ceiling exceeded native-grid ceiling")
        table[meta["label"]].append((bins, actual))
    return {str(label): dict(zip(("bin_aligned", "native_tick"), np.mean(values, axis=0).tolist(), strict=True))
            for label, values in table.items()}


def run(digest):
    cpu, wall = process_time(), perf_counter()
    receipt = bind(PLAN)
    lock = read(checked(receipt))
    require(receipt["sha256"] == digest and not REPORT.exists() and
            {key: value for key, value in lock.items() if key != "recorded_at"} == design(), "Use the exact locked screen")
    original = read(checked(lock["original_bin_report"]))
    refs, stimuli, evidence, gain, ticks = pulse.focal.inputs()
    require(refs == original["original_refs"], "Protected physical inputs changed")
    programs = evidence*gain
    changes = direction(programs)
    protocol = read(checked(refs["protocol"]))
    inspection = read(checked(refs["visual_inspection"]))
    _, _, samples, ids, _ = pulse.focal.sensory.frozen_inputs(inspection, protocol)
    easy = [i for i in ids if samples[i]["noise_level"] <= .74]
    require(len(easy) == 224, "Original easy scope changed")
    human = {label: original["directions"][f"{pulse.focal.archive.CLASSES[label]}_to_"
                         f"{pulse.focal.archive.CLASSES[pulse.focal.FOCAL[label]]}"]["human_share"] for label in PAIR}
    limits = easy_limits(programs[easy], changes[easy], ticks)
    cap = min(row["swap_cap"] for row in limits)
    relaxed = joint_minimum(programs, changes, stimuli, ticks, human, MAX_SWAP)
    guarded = joint_minimum(programs, changes, stimuli, ticks, human, cap)
    results = {}
    for name, solution in (("uncapped_easy", relaxed), ("all_easy_leaders_preserved", guarded)):
        if solution["feasible"]:
            fraction = solution["minimum_swap"]
            solution["independent_ceiling_replay"] = replay(programs, changes, stimuli, ticks, fraction)
            require(all(solution["independent_ceiling_replay"][str(label)]["bin_aligned"] >= share-TOL
                        for label, share in human.items()), "Independent interval replay failed the LP solution")
            solution["easy_rank_losses_at_solution"] = [sum(a < fraction-TOL for a in row["caps"]) for row in limits]
        results[name] = solution
    result = dict(schema="goal45_K4_pair_mean_pulse_feasibility_result_v1", registration=receipt,
                  human_shares=human, comparisons=results, easy_rank_cap=cap, easy_images=len(easy),
                  easy_windows=[{k: v for k, v in row.items() if k != "caps"} for row in limits],
                  focal_images=len(stimuli), new_native_paths=0, held_outcomes_read=False, raw_human_rows_read=False,
                  fit_accepted=False, actual_process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall)
    save_new(REPORT, result)
    return dict(report=bind(REPORT), comparisons=results, easy_rank_cap=cap)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    actions.add_parser("register")
    actions.add_parser("run").add_argument("--sha256", required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(save_new(PLAN, dict(**design(), recorded_at=now())) if args.action == "register" else run(args.sha256))
