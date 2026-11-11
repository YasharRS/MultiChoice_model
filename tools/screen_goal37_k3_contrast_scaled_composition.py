"""Test the same composition disturbance relative to the frozen K3 contrast."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from tools.screen_goal37_sensory_composition import (
    ROOT, load_k3, rank_summary, require, unique_winner, verified,
)
import numpy as np
from behavioral.research import paired_sensory_composition as composition
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.log_gain_native_api import bind, read, sha


def screen(plan):
    original = read(verified(plan["original_composition_plan"]))
    report = read(verified(plan["original_physical_preflight"]))
    verified(original["source"])
    require(original["transform"] == bind(composition.__file__), "The original rate transform changed")
    require(report["plan"] == plan["original_composition_plan"] and report["status"] == "complete",
            "The original common-strength report must be preserved")
    original_k3 = read(verified(original["K3_input_registration"]))
    archive = read(verified(original_k3["inputs"]["frozen_input_report"]))
    contrast = float(archive["contrast"])
    strength = original["strength"] * contrast
    require(contrast == plan["archived_contrast"] == .25 and strength == plan["strength"] == .1,
            "Only the contrast-proportional predeclared .10 test is authorized")
    task = read(verified(original["protocol"]))["tasks"]["3class"]
    rates, durations, rows, _ = load_k3(original, task)
    patterns = composition.sign_patterns(3)
    assigned = np.stack([composition.path_sign(3, row["source_id"], row["repeat"]) for row in rows])
    match = (patterns[:, None] == assigned).all(-1)
    changed = np.stack([composition.redistribute(rates, p, strength) for p in patterns])
    np.testing.assert_array_equal(changed == 0., np.broadcast_to(rates == 0., changed.shape))
    np.testing.assert_allclose(changed.mean(0), rates, rtol=0, atol=1e-9)
    np.testing.assert_allclose(changed.sum(-1), np.broadcast_to(rates.sum(-1), changed.shape[:-1]), rtol=0, atol=1e-9)
    windows = dict(full_window=durations, first_250ms=np.clip(.25 - np.r_[0., durations.cumsum()[:-1]], 0., durations))
    summaries = {}
    for name, widths in windows.items():
        baseline = unique_winner(np.einsum("itk,t->ik", rates, widths))
        candidates = [unique_winner(np.einsum("itk,t->ik", rates_i, widths)) for rates_i in changed]
        summaries[name] = rank_summary(baseline, np.asarray(candidates), match, rows, task["classes"])
    return dict(rank_windows=summaries, images=len(rows), strength=strength,
                peak_additional_rate_Hz=float(changed.max()), zero_support_preserved=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", required=True, type=Path)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    require(sha(args.plan) == args.sha256, "Prospective K3 scale registration changed")
    plan = read(args.plan)
    require(plan["schema"] == "goal37_k3_contrast_scaled_composition_plan_v1"
            and plan["source"] == bind(__file__), "Exact registered contrast-scaled diagnostic required")
    for key in ("goal", "prior_costs"):
        verified(plan[key])
    output = args.output.resolve()
    require(output.is_relative_to(ROOT.parent / "work") and output.parent.is_dir(), "Use new work output")
    with state_lock(output), reserve(ROOT.parent / "work/cpu_fit_slots", timeout=30):
        require(not output.exists(), "Keep the existing diagnostic")
        cpu = time.process_time()
        results = screen(plan)
        write_json(output, dict(schema="goal37_k3_contrast_scaled_composition_result_v1", status="complete",
            recorded_at=datetime.now(timezone.utc).isoformat(), plan=bind(args.plan), **results,
            actual_process_seconds=time.process_time()-cpu,
            outer_held_outcomes_scored=False, raw_human_trials_read=False, new_fits=0, new_native_paths=0,
            scope="Fixed .40 times pre-existing .25 physical contrast. Archived TRAIN sensory ranks only.",
            human_fit_accepted=False, goal_complete=False))
    print(json.dumps({name: values["images_with_alternate_winner"] for name, values in results["rank_windows"].items()}))


if __name__ == "__main__":
    main()
