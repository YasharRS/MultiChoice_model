"""Describe directional errors from a registered Goal 36 TRAIN choice screen."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.audit_goal36_reference_repeats import binding, checked, read

REGISTRATION = ROOT / "research/GOAL36_CHOICE_SCREEN_20261110_02.json"
NOISE_LEVELS = (.68, .74, .80, .86, .92)


def distributions(human, model, label, classes):
    """Retain every response column and separate wrong destinations from accuracy."""
    k = len(classes)
    names = [*classes, "tie", "timeout"]
    for row in (human, model):
        if (len(row) != len(names) or not all(math.isfinite(p) and 0 <= p <= 1 for p in row)
                or not math.isclose(sum(row), 1., rel_tol=0, abs_tol=1e-12)):
            raise ValueError("Invalid response distribution")
    wrong = [i for i in range(k) if i != label]
    h_total, m_total = (sum(row[i] for i in wrong) for row in (human, model))
    destination_tv = None
    if h_total > 0 and m_total > 0:
        destination_tv = .5 * sum(abs(model[i] / m_total - human[i] / h_total) for i in wrong)
    return dict(
        true_class=classes[label], human=dict(zip(names, human, strict=True)),
        model=dict(zip(names, model, strict=True)),
        model_minus_human={name: m - h for name, m, h in zip(names, model, human, strict=True)},
        wrong_unique_mass=dict(human=h_total, model=m_total),
        conditional_wrong_destination_total_variation=destination_tv,
    )


def report(screen_path):
    screen = read(screen_path)
    if (screen["registration"] != binding(REGISTRATION) or screen["context"] != "source_0"
            or screen["status"] != "verified_TRAIN_choice_screen"
            or screen["schema"] != "goal36_native_choice_screen_result_v1"
            or screen["held_human_outcomes_read"] is not False or set(screen["tasks"]) != {"3class", "4class"}):
        raise ValueError("Use the verified registered TRAIN choice screen")
    if screen["native_bank"] is not None:
        bank = read(checked(screen["native_bank"]))
        if (bank["status"] != "verified" or bank["held_human_outcomes_read"] is not False
                or bank["schema"] != "verified_precontrast_column_joint_ownTRAIN_R1_v1"):
            raise ValueError("Verified ownTRAIN native bank required")
    protocol = read(checked(read(REGISTRATION)["protocol"]))
    tasks = {}
    for task, result in screen["tasks"].items():
        classes = protocol["tasks"][task]["classes"]
        groups = result["groups"]
        if groups != [[noise, label] for noise in NOISE_LEVELS for label in range(len(classes))]:
            raise ValueError("Original class and noise order required")
        rows = [result["reference"], *result["candidates"]]
        views = []
        for i, entry in enumerate(rows):
            cells = []
            for (noise, label), human, model in zip(
                    groups, result["human_response_matrix"], entry["response_matrix"], strict=True):
                cell = distributions(human, model, label, classes)
                cells.append(dict(noise=noise, **cell))
            view = dict(role="paired_reference" if i == 0 else entry["candidate"],
                        evaluation_key=entry.get("evaluation_key"), reused_cache=entry.get("reused_cache", i == 0),
                        cells=cells)
            if i:
                for cell, reference in zip(cells, views[0]["cells"], strict=True):
                    cell["change_from_reference_in_absolute_error"] = {
                        name: abs(delta) - abs(reference["model_minus_human"][name])
                        for name, delta in cell["model_minus_human"].items()
                    }
            views.append(view)
        tasks[task] = dict(classes=classes, images=result["images"], native_repeats=result["native_repeats"],
                           models=views)
    return dict(schema="goal36_TRAIN_choice_directions_v1", screen=binding(screen_path),
                native_bank=screen["native_bank"], held_human_outcomes_read=False,
                inference="Descriptive R1 paired comparisons. No new eligibility rule or uncertainty estimate.",
                tasks=tasks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.screen)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
