"""Tighten the W0 short-pulse ceiling to arbitrary 0.1 ms start times."""

from argparse import ArgumentParser
from collections import deque
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from tools import audit_goal45_k4_fixed_total_pulse as prior
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


PLAN = prior.OUT / "K4_fixed_total_tick_pulse_registration_01.json"
RESULT = prior.OUT / "K4_fixed_total_tick_pulse_01.json"
PREVIOUS_SHA = "8b4110aebdc92e09182984d984a5242d36096bb4cee8182a664a44b3bfdef544"
SHORT = (50, 100)
TOL = 1e-9


def specification():
    old_ref = bind(prior.RESULT)
    require(old_ref["sha256"] == PREVIOUS_SHA, "Use the exact earlier bin and dose bound")
    return dict(
        schema="goal45_K4_fixed_total_tick_pulse_v1", source=bind(__file__), previous=old_ref,
        original_source=bind(prior.__file__), durations_ms=list(SHORT), rate_Hz=prior.RATES,
        hypothesis="Remove the complete-bin start and end restriction for the previously unresolved 50 and 100 ms "
                   "pulses. Every native 0.1ms start is allowed. Preserve the original per-tick total in every draw "
                   "and expected rate of each option at every tick.",
        verification="Dynamic-programming minimum weighted tick cover and separately implemented greedy feasible "
                     "fractional interval packing must agree. The result must lie between the prior bin-aligned "
                     "ceiling and the full-clock dose-only ceiling on every image and setting.",
        scope="Exact upper bounds on delivering a defined sensory pulse, not on neuronal choice. Compare both "
              "published ownTRAIN focal human response shares. Neither a deliverable pulse nor an optimistic "
              "non-exclusion proves that brief sensory drive can flip the full Wang response. No new fit.",
    )


def interval_segments(total, threshold, width):
    boundaries = np.flatnonzero(np.diff(np.r_[False, total >= threshold, False]))
    return [(a, b) for a, b in zip(boundaries[::2], boundaries[1::2], strict=True) if b-a >= width]


def cover_segment(capacity, width):
    # Cover every interval by selecting a first tick within width, successive gaps no
    # larger than width, and a last tick within width of the end of this segment.
    values = np.empty(len(capacity))
    queue = deque()
    for index, price in enumerate(capacity):
        while queue and queue[0] < index-width:
            queue.popleft()
        values[index] = price if index < width else price + values[queue[0]]
        while queue and values[queue[-1]] >= values[index]:
            queue.pop()
        queue.append(index)
    return float(values[-width:].min())


def pack_segment(capacity, width, allowance):
    residual = capacity.copy()
    used = 0.
    for first in range(len(residual)-width+1):
        window = residual[first:first+width]
        delta = min(float(window.min()), allowance-used)
        if delta > 0.:
            window -= delta
            used += delta
        if used >= allowance:
            break
    require(used <= allowance + TOL and (residual >= -TOL).all(), "Fractional pulse packing exceeds capacity")
    return used


def exact_bound(total, expected, threshold, width):
    capacity = expected / threshold
    segments = interval_segments(total, threshold, width)
    covered = min(1., sum(cover_segment(capacity[a:b], width) for a, b in segments))
    packed = 0.
    for a, b in segments:
        if packed >= 1.:
            break
        packed += pack_segment(capacity[a:b], width, 1.-packed)
    np.testing.assert_allclose(covered, packed, rtol=0., atol=TOL)
    return covered


def run(digest):
    cpu, wall = process_time(), perf_counter()
    registration = bind(PLAN)
    lock = read(checked(registration))
    require(registration["sha256"] == digest and not RESULT.exists() and
            {k: v for k, v in lock.items() if k != "recorded_at"} == specification(), "Use the frozen specification")
    original = read(checked(lock["previous"]))
    refs, stimuli, frozen, gain, ticks = prior.focal.inputs()
    require(refs == original["original_refs"] and int(ticks[-1]-ticks[0]) == 10000,
            "Exact W0 input and the native .1 ms time grid required")
    details, directions = [], {}
    indices = {row["index"]: row for row in original["per_image"]}
    require(set(stimuli) == set(indices), "Previous focal scope changed")
    for index, meta in stimuli.items():
        row = indices[index]
        rival = prior.focal.FOCAL[meta["label"]]
        program = np.repeat(frozen[index] * gain, np.diff(ticks), axis=0)
        total, expected = program.sum(1), program[:, rival]
        bounds = {}
        for label, threshold in prior.RATES.items():
            for duration in SHORT:
                key = f"{label}_{duration}ms"
                value = exact_bound(total, expected, threshold, duration*10)
                previous = row["bounds"][key]
                require(previous["aligned"] - TOL <= value <= previous["any_start_dose_only"] + TOL,
                        "Exact native-grid result must bracket the earlier coarse and loose bounds")
                bounds[key] = value
        details.append(dict(index=index, direction=row["direction"], bounds=bounds))
    for name, old in original["directions"].items():
        rows = [row["bounds"] for row in details if row["direction"] == name]
        require(len(rows) == old["images"], "Incomplete focal direction")
        pulse = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
        directions[name] = dict(images=len(rows), human_share=old["human_share"], pulse_ceiling=pulse,
                                ceiling_covers_human_share={key: value >= old["human_share"]-TOL
                                                            for key, value in pulse.items()})
    result = dict(schema="goal45_K4_fixed_total_tick_pulse_result_v1", registration=registration,
                  directions=directions, per_image=details, start_clock_ms=.1, solver_agreement=True,
                  any_pulse_family_covers_both=any(all(row["ceiling_covers_human_share"][key]
                      for row in directions.values()) for key in next(iter(directions.values()))["pulse_ceiling"]),
                  new_native_paths=0, fit_accepted=False, held_outcomes_read=False, raw_human_rows_read=False,
                  actual_process_seconds=process_time()-cpu, wall_seconds=perf_counter()-wall)
    save_new(RESULT, result)
    return dict(report=bind(RESULT), directions=directions)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="action", required=True)
    modes.add_parser("register")
    modes.add_parser("run").add_argument("--sha256", required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(save_new(PLAN, dict(**specification(), recorded_at=now())) if args.action == "register" else run(args.sha256))
