"""Independently verify the registered W0 routing bound at integration-tick resolution."""

from time import perf_counter, process_time

import numpy as np

from tools import audit_goal41_k4_focal_native_rivals as original
from tools import prepare_goal47_regional_rates as locked
from tools import probe_goal47_paired_noise_rivals as discovery
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now


REPORT = discovery.OUT / "k4_causal_rival_routing_01.json"
REVIEW = discovery.OUT / "k4_causal_rival_routing_independent_01.json"
CLOCKS = (5000, 6000)


def leader(physical):
    dose = physical.sum(axis=0)
    top = np.flatnonzero(dose >= dose.max() - 1e-9)
    return int(top[0]) if len(top) == 1 else -1


def replay(rates, ticks, rows, report):
    clock = np.repeat(np.arange(30), np.diff(ticks))
    locked.require(len(clock) == 10000, "Protected W0 sensory clock changed")
    data = []
    for arm, row in zip(rates, rows, strict=True):
        physical = arm[clock]
        early = physical[:1000].sum(axis=0)
        active = leader(physical[:1000]) in (2, 3)
        gap = abs(early[2] - early[3]) / early.sum() if active else -1.
        swapped = physical.copy()
        swapped[1000:6000, (2, 3)] = physical[1000:6000, (3, 2)]
        states = [(leader(physical[:end]), leader(swapped[:end])) for end in CLOCKS]
        data.append((row["label"], row["noise_level"], active, gap, states))

    eligible = sum(row[2] for row in data)
    locked.require(eligible == report["eligible_cues"], "Early cue eligibility differs")
    thresholds = [-1., *sorted({row[3] for row in data if row[2]})]
    labels = np.array([row[0] for row in data])
    noise = np.array([row[1] for row in data])
    outcomes = np.array([row[4] for row in data])
    changes = []
    improvements = []
    for threshold in thresholds:
        active = np.array([row[2] and row[3] <= threshold for row in data])
        reference = outcomes[..., 0]
        routed = np.where(active[:, None], outcomes[..., 1], reference)
        correct_delta = (routed == labels[:, None]).astype(int) - (reference == labels[:, None])
        easy = [correct_delta[noise == level, clock_id].sum()
                for clock_id in range(len(CLOCKS)) for level in (.68, .74)]
        focal = []
        for clock_id in range(len(CLOCKS)):
            for truth, rival in ((2, 3), (3, 2)):
                cell = (labels == truth) & (noise == .92)
                before = reference[cell, clock_id] == rival
                after = routed[cell, clock_id] == rival
                focal.append((after.sum() - before.sum()) / cell.sum())
        changes.append(easy)
        improvements.append(focal)

    easy = np.asarray(changes)
    focal = np.asarray(improvements)
    passes_easy = (easy >= 0).all(axis=1)
    positive = int((passes_easy & (focal > 0).all(axis=1)).sum())
    locked.require(int(passes_easy.sum()) == report["deterministic_with_easy_guard"]
                   and positive == report["deterministic_with_both_focal_gains_and_easy_guard"]
                   and focal.min(axis=1).max() == report["best_minimum_reciprocal_gain_without_easy_guard"],
                   "Deterministic routing envelope differs")
    # A mixture can preserve this easy cell only if it assigns all its mass to never swapping.
    locked.require(easy[0, 0] == 0 and (easy[1:, 0] < 0).all()
                   and report["stochastic_maximum_minimum_reciprocal_gain"] == 0,
                   "The exact easy-cell bound no longer certifies the zero stochastic gain")
    return dict(images=len(rows), eligible_cues=eligible, replayed_thresholds=len(thresholds),
                producer_thresholds=report["thresholds"], deterministic_eligible_positive=positive,
                first_easy_guard_strictly_worse_for_every_nontrivial_threshold=True,
                stochastic_minimum_reciprocal_gain_upper=0.)


def run():
    start, wall = process_time(), perf_counter()
    report_ref = locked.bind(REPORT)
    report = locked.read(locked.checked(report_ref))
    plan = locked.read(locked.checked(report["registration"]))
    locked.checked(plan["source"])
    refs, _, stored, gain, ticks = original.inputs()
    panel = locked.read(locked.checked(plan["panel"]))
    protocol = locked.read(locked.checked(refs["protocol"]))
    rows, _ = discovery.discovery_scope("4class", panel, protocol)
    rates = stored[[row["index"] for row in rows]] * gain
    result = replay(rates, ticks, rows, report)
    return save_new(REVIEW, dict(
        status="independent_tick_replay_passed", source=locked.bind(__file__), report=report_ref,
        reference_inputs=refs, **result, raw_human_rows_opened=False, held_outcomes_read=False,
        new_native_paths=0, fit_accepted=False, recorded_at=now(),
        process_seconds=process_time()-start, wall_seconds=perf_counter()-wall))


if __name__ == "__main__":
    print(run())
