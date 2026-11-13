"""Measure where the frozen regional S1 intervention changes Wang's physical input."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.prepare_goal47_regional_rates import OUT, TICK_SECONDS, TICKS, bind, checked, read, require
from tools.score_goal47_direct_choices import FOCAL


PREFIX_MS = (100, 250, 500, 1000)


def integrate(rates, edges, stop):
    ticks = np.clip(np.asarray(stop)[..., None] - edges[:-1], 0, np.diff(edges))
    return np.einsum("...tk,...t->...k", rates, ticks * TICK_SECONDS)


def distribution(values):
    return dict(minimum=float(np.min(values)), median=float(np.median(values)), maximum=float(np.max(values)))


def focal_prefix(arms, edges, stops, target, rival):
    doses = {name: integrate(rates, edges, stops) for name, rates in arms.items()}
    by_arm = {}
    for name, dose in doses.items():
        total = dose.sum(axis=-1)
        gap = dose[:, target] - dose[:, rival]
        active = total > 0.
        share = np.divide(gap, total, where=active, out=np.zeros_like(total))[active]
        unique_maximum = (dose == dose.max(axis=1, keepdims=True)).sum(axis=1) == 1
        rival_wins = np.sum(unique_maximum & (np.argmax(dose, axis=1) == rival))
        by_arm[name] = dict(total=distribution(total), target_minus_rival=distribution(gap),
                            relative_gap=distribution(share) if len(share) else None,
                            nonzero=int(np.sum(active)), rival_strict_max=int(rival_wins))
    a, b = doses["reference"], doses["candidate"]
    return dict(images=len(a), arms=by_arm,
                paired_total_change=distribution((b - a).sum(axis=1)),
                paired_target_minus_rival_change=distribution((b[:, target] - b[:, rival]) - (a[:, target] - a[:, rival])))


def task_report(task, rates_ref, panel_ref, part, classes):
    receipt = read(checked(rates_ref))
    require(receipt["task"] == task and receipt["status"] == "rate_package_verified" and receipt["panel"] == panel_ref
            and receipt["raw_human_records_included"] is False, "Verified physical rates for the locked panel required")
    screen = set(part["screen_indices"])
    fixture = [row for row in read(checked(part["fixture"]))["rows"] if row["index"] in screen]
    with np.load(checked(receipt["rates"]), allow_pickle=False) as payload:
        position = {int(image): j for j, image in enumerate(payload["index"])}
        indices = [position[row["index"]] for row in fixture]
        edges = payload["tick_edges"]
        arms = {name: payload[f"{name}_hz"][indices] for name in ("reference", "candidate", "regional")}
    require(np.array_equal(edges, TICKS) and len(fixture) == len(screen) == receipt["screen_count"]
            and np.array_equal(arms["candidate"], .5 * arms["reference"] + .5 * arms["regional"]),
            "Physical clock, stimulus coverage or mixture differs")
    by_noise = []
    for noise in sorted({row["noise_level"] for row in fixture}):
        rows = [i for i, row in enumerate(fixture) if row["noise_level"] == noise]
        dose = {name: integrate(rates[rows], edges, edges[0] + 2500).sum(axis=1) for name, rates in arms.items()}
        by_noise.append(dict(noise=noise, images=len(rows), first_250_ms_total={key: distribution(value) for key, value in dose.items()},
                             paired_candidate_minus_reference=distribution(dose["candidate"] - dose["reference"])))
    timing = {row["index"]: row["reference_decision_tick"] for row in receipt["per_image_timing"]}
    focal = []
    for target, rival in FOCAL[task]:
        indices = [i for i, row in enumerate(fixture) if row["label"] == target and row["noise_level"] == .92]
        require(len(indices) == part["sources_per_class_per_panel"], "Incomplete focal cell")
        fixed = [dict(prefix_ms=ms, **focal_prefix({name: x[indices] for name, x in arms.items()}, edges,
                                                  edges[0] + 10*ms, target, rival)) for ms in PREFIX_MS]
        at_choice = [(i, timing[fixture[i]["index"]]) for i in indices if timing[fixture[i]["index"]] is not None]
        matched = None
        if at_choice:
            use, ticks = map(list, zip(*at_choice, strict=True))
            matched = focal_prefix({name: x[use] for name, x in arms.items()}, edges, ticks, target, rival)
        focal.append(dict(stimulus=classes[target], rival=classes[rival], noise=.92, fixed_prefixes=fixed,
                          up_to_reference_commitment=matched, without_reference_commitment=len(indices) - len(at_choice)))
    return dict(images=len(screen), rate_receipt=rates_ref, by_noise=by_noise, focal=focal)


def run(execution_path, output):
    execution_ref = bind(execution_path)
    execution = read(checked(execution_ref))
    panel_ref = execution["panel"]
    panel = read(checked(panel_ref))
    protocol = read(checked(panel["protocol"]))
    require(execution["revision"] == 47 and panel["human_outcomes_opened"] is False
            and panel["context"] == "source_0", "Original Goal47 screen required")
    output = output.resolve()
    require(output.parent == OUT.resolve() and not output.exists(), "Use a fresh Goal47 input report")
    return save_new(output, dict(schema="goal47_focal_physical_input_review_v1", status="verified_physical_screen_inputs",
        source=bind(__file__), execution=execution_ref, panel=panel_ref,
        units="Rate integral in expected input events per selective Poisson neuron, summed across options for total",
        human_outcomes_read=False, confirmation_images_analyzed=False, new_native_paths=0,
        tasks={task: task_report(task, entry["rates"], panel_ref, panel["tasks"][task], protocol["tasks"][task]["classes"])
               for task, entry in execution["regional_extraction_corrected"]["verified"].items()}, recorded_at=now()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--execution", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.execution, args.output))
