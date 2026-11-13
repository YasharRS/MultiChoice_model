"""Audit one reference-gap gate on cached Goal47 source_0 rates before native simulation."""

from argparse import ArgumentParser
from time import perf_counter, process_time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from tools.audit_goal48_spatial_attenuation import leads, spatial_masks
from tools.compare_goal38_sensory_reporting import save_new
from tools.cpu_fit_slots import reserve
from tools.diagnose_goal47_focal_input import integrate
from tools.kaggle_parallel_vision import now
from tools.prepare_goal47_regional_rates import OUT, TICK_SECONDS, TICKS, WORK, bind, checked, evaluate, rates, read, require, task_inputs
from tools.score_goal47_direct_choices import FOCAL


AMBIGUITY_THRESHOLDS = (.04, .08, .12, .18, .25, .35, .50, .75, 1.)
MIXES = (.25, .5, .75, 1.)


def task_result(task):
    config = task_inputs(task, OUT / "panel_01.json")
    rate_ref = bind(OUT / f"rates_{task}.json")
    rate = read(checked(rate_ref))
    features = read(checked(rate["features_receipt"]))
    require(rate["status"] == "rate_package_verified" and features["status"] == "verified"
            and features["first_events_only"] and not features["held_outcomes_read"],
            "Expected independently verified regional counts and reference rates")
    with np.load(checked(features["features"]), allow_pickle=False) as data:
        screen = np.isin(data["index"], config["screen"])
        ids, counts = data["index"][screen], data["reference_coarse"][screen]
    require(len(ids) == len(set(ids)) == len(config["screen"]) and set(ids) == set(config["screen"]),
            "Unexpected screen IDs")
    with np.load(checked(rate["rates"]), allow_pickle=False) as data:
        selected = np.searchsorted(data["index"], ids)
        np.testing.assert_array_equal(data["index"][selected], ids)
        np.testing.assert_array_equal(data["tick_edges"], TICKS)
        reference = data["reference_hz"][selected]
    spatial = np.stack([rates(evaluate(config["model"], counts * mask), config["gain"], config["contrast"])
                        for mask in spatial_masks()])
    totals = np.cumsum(reference * np.diff(TICKS)[None, :, None] * TICK_SECONDS, axis=1)
    total = totals.sum(axis=-1)
    order = np.sort(totals, axis=-1)
    gap = np.divide(order[..., -1] - order[..., -2], total, out=np.zeros_like(total), where=total > 0.)

    timing = {row["index"]: row["reference_decision_tick"] for row in rate["per_image_timing"]}
    include = np.asarray([timing[index] is not None for index in ids])
    end = np.asarray([timing[index] if timing[index] is not None else TICKS[-1] for index in ids])
    labels = np.asarray([config["rows"][index]["label"] for index in ids])
    noise = np.asarray([config["rows"][index]["noise_level"] for index in ids])
    reference_dose = integrate(reference, TICKS, end)
    names = config["model"].classes
    focal = {f"{names[label]}_to_{names[rival]}": (include & (noise == .92) & (labels == label), rival)
             for label, rival in FOCAL[task]}
    easy = [include & (noise <= .74) & (labels == label) for label in range(int(task[0]))]
    records = []
    for tau in AMBIGUITY_THRESHOLDS:
        activation = np.where(total > 0., np.maximum(0., 1. - gap / tau), 0.)[..., None]
        for lam in MIXES:
            candidate = (1. - lam*activation) * reference + lam*activation * spatial
            dose = integrate(candidate, TICKS, end)
            new_rivals = {key: int((leads(dose[:, group], rival) & ~leads(reference_dose[group], rival)).sum())
                          for key, (group, rival) in focal.items()}
            easy_loss = sum(int((leads(reference_dose[group], label) & ~leads(dose[:, group], label)).sum())
                            for label, group in enumerate(easy))
            records.append(dict(tau=tau, mix=lam, new_strict_rival_leads=new_rivals,
                                easy_reference_lead_losses=easy_loss))
    all_directions = [row for row in records if all(row["new_strict_rival_leads"].values())]
    return dict(reference_rates=rate_ref, eligible_unique_reference_images=int(include.sum()),
                focal_sources={key: int(group.sum()) for key, (group, _) in focal.items()},
                scenarios_per_image=len(spatial), combinations=len(records),
                points_with_new_leads_in_all_focal_directions=len(all_directions),
                minimum_easy_lead_losses_among_those_points=min(
                    (r["easy_reference_lead_losses"] for r in all_directions), default=None),
                points_with_new_leads_and_no_easy_lead_loss=sum(r["easy_reference_lead_losses"] == 0
                                                               for r in all_directions), results=records)


def run(output):
    output = output.resolve()
    require(output.parent == OUT.resolve() and not output.exists(), "Use a new scoped report")
    start, cpu = perf_counter(), process_time()
    with reserve(WORK / "cpu_fit_slots", timeout=30), threadpool_limits(limits=1):
        result = {task: task_result(task) for task in ("3class", "4class")}
    return save_new(output, dict(schema="goal48_spatial_reference_gap_gate_physical_exploration_v1",
        source=bind(__file__), status="exploratory_mechanism_only", panel=bind(OUT / "panel_01.json"),
        source_screen="Original source_0 screen only, through each unique archived reference decision tick.",
        interpretation="Counts are deterministic sensory dose leads across image/mask combinations. A strict sensory "
                       "lead is neither necessary nor sufficient for a categorical Wang outcome. No claims outside "
                       "the tested gate, masks, panel or parameter points.",
        human_outcomes_read=False, held_outcomes_read=False, new_native_paths=0, tasks=result,
        process_seconds=process_time()-cpu, wall_seconds=perf_counter()-start, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
