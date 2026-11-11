"""Verify one fixed sensory perturbation on exact archived native input schedules."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from behavioral.research import paired_sensory_composition as composition
from tools.audit_goal37_k4_readout_reachability import load_inputs, open_artifact
from tools.cpu_fit_slots import reserve
from tools.kaggle_parallel_vision import state_lock, write_json
from tools.log_gain_native_api import bind, read, sha


ROOT = Path(__file__).resolve().parents[1]
NOISES = (.68, .74, .80, .86, .92)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified(spec):
    path = Path(spec["path"]).resolve(strict=True)
    require(bind(path) == spec, f"Archived input changed: {path.name}")
    return path


def load_k3(plan, task):
    old = read(verified(plan["K3_input_registration"]))
    context = task["folds"]["source"][0]
    refs = old["inputs"]
    require(old["fixed_TRAIN_signature"] == context["train_signature"]
            and context["fold"] == 0 and len(context["train_ids"]) == 84
            and old["fixed_head_sha256"] == plan["K3_frozen_head_sha256"],
            "K3 original t11 / 9506 input required")
    provenance = read(verified(refs["frozen_input_report"]))
    require(provenance["arrays"] == refs["frozen_inputs"] and provenance["mapping_sha256"] == old["fixed_head_sha256"]
            and provenance["ownTRAIN_signature"] == context["train_signature"],
            "K3 archived schedule provenance differs")
    with np.load(verified(refs["frozen_inputs"]), allow_pickle=False) as data:
        indices, sources, labels, noise = (data[name] for name in ("index", "source_ids", "labels", "noise"))
        rates = data["physical_additional_rates_Hz"]
        durations = data["bin_lengths_seconds"]
    require(rates.shape == (420, 30, 3) and set(sources.tolist()) == set(context["train_ids"])
            and len(set(zip(sources.tolist(), noise.tolist(), strict=True))) == 420,
            "All original K3 ownTRAIN sources and noises required")
    selected = set(indices.tolist())
    rows = {}
    with verified(refs["t11_endpoints"]).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["index"] not in selected or row["repeat"] != 0:
                continue
            require(row["index"] not in rows and row["task"] == "3class" and row["native_seed"] == 2026110201
                    and row["slot"] == row["expected_slot"] == row["physical_native_path"]["slot"]
                    and row["physical_native_path"]["version"] == 1, "Foreign K3 physical endpoint")
            rows[row["index"]] = row
    require(set(rows) == selected, "Incomplete K3 physical endpoint support")
    ordered = []
    for i, idx in enumerate(indices):
        row = rows[int(idx)]
        require((row["source_id"], row["label"], row["noise_level"]) ==
                (sources[i], labels[i], noise[i]), "K3 source/noise/label changed")
        np.testing.assert_allclose(durations @ rates[i], row["input_mean_hz"], atol=1e-8, rtol=0)
        ordered.append(row)
    return rates, durations, ordered, {}


def load_k4(plan):
    old = read(verified(plan["K4_input_registration"]))
    rows, inventories, _, _ = load_inputs(old)
    r0 = sorted([row for row in rows["a1p5"].values() if row["repeat"] == 0],
                key=lambda row: row["index"])
    require(len(r0) == 560, "All 560 exact K4 a1.5 R0 stimuli required")
    groups = defaultdict(list)
    for i, row in enumerate(r0):
        physical = row["physical_native_path"]
        groups[physical["ref"], physical["batch"]].append((i, row))
    rates = np.empty((len(r0), 30, 4), dtype=np.float64)
    used, durations = {}, None
    for (ref, batch), entries in sorted(groups.items()):
        meta = read(open_artifact(ref, batch, "batch.json", inventories, used))
        require(meta["circuit_parameters"]["sensory_event_scale"] == 1.5,
                "This schedule must already compensate the exact a1.5 event amplitude")
        current_durations = np.diff(np.asarray(meta["bin_boundaries_ms"])) / 1000.
        if durations is None:
            durations = current_durations
        np.testing.assert_array_equal(current_durations, durations)
        with np.load(open_artifact(ref, batch, "activity.npz", inventories, used), allow_pickle=False) as archive:
            raw, gain = archive["input_evidence"], float(archive["gain_hz"])
            require(raw.dtype == np.float64 and raw.shape[1:] == (30, 4) and gain > 0,
                    "K4 compensated raw schedule format changed")
            for i, row in entries:
                slot = row["slot"]
                item = meta["items"][slot]
                require(all(row[key] == item[key] for key in ("index", "source_id", "repeat")),
                        "K4 raw sensory slot differs from exact native pairing")
                rates[i] = raw[slot] * gain
                np.testing.assert_allclose(durations @ rates[i], row["input_mean_hz"], atol=1e-8, rtol=0)
    return rates, durations, r0, used


def unique_winner(integrals):
    peak = integrals.max(-1, keepdims=True)
    unique = (peak > 0).ravel() & ((integrals == peak).sum(-1) == 1)
    return np.where(unique, integrals.argmax(-1), -1)


def rank_summary(baseline, winner, match, rows, classes):
    changed = (winner != baseline) & (winner >= 0) & (baseline >= 0)
    labels = np.asarray([row["label"] for row in rows])
    noise = np.asarray([row["noise_level"] for row in rows])
    native_correct = np.asarray([row["choice"] == row["label"] for row in rows])
    cells = []
    for level in NOISES:
        for k, cls in enumerate(classes):
            keep = (noise == level) & (labels == k)
            require(np.count_nonzero(keep) == 28, "Every original class/noise cell must stay balanced")
            cells.append(dict(noise=level, class_name=cls, images=28,
                              baseline_integrated_correct=int((keep & (baseline == k)).sum()),
                              images_with_alternate_integrated_winner=int((keep & changed.any(0)).sum()),
                              original_native_correct_with_a_wrong_integrated_alternative=int(
                                  (keep & native_correct & ((winner >= 0) & (winner != k) & changed).any(0)).sum()),
                              sign_image_integrated_winner_changes=int(changed[:, keep].sum()),
                              fixed_seed_integrated_winner_changes=int((changed & match)[:, keep].sum())))
    return dict(cells=cells, images_with_alternate_winner=int(changed.any(0).sum()),
                sign_image_winner_changes=int(changed.sum()), fixed_seed_winner_changes=int((changed & match).sum()))


def assess(rates, durations, rows, classes):
    require(durations.shape == (30,) and np.all(durations > 0)
            and abs(durations.sum() - 1.) <= 1e-12, "Use the original 1s physical clock")
    choices = rates.shape[-1]
    patterns = composition.sign_patterns(choices)
    np.testing.assert_array_equal(patterns.sum(0), 0)
    starts = np.r_[0., durations.cumsum()[:-1]]
    windows = {"full_window": durations, "first_250ms": np.clip(.25 - starts, 0., durations)}
    baseline = {name: unique_winner(np.einsum("itk,t->ik", rates, widths))
                for name, widths in windows.items()}
    total, condition_mean = rates.sum(-1), np.zeros_like(rates)
    winners = {name: [] for name in windows}
    max_rate, conservation = 0., 0.
    for signs in patterns:
        candidate = composition.redistribute(rates, signs, composition.STRENGTH)
        require(np.array_equal(candidate == 0, rates == 0), "Zero support changed")
        conservation = max(conservation, float(np.max(abs(candidate.sum(-1) - total))))
        max_rate = max(max_rate, float(candidate.max()))
        condition_mean += candidate / len(patterns)
        for name, widths in windows.items():
            winners[name].append(unique_winner(np.einsum("itk,t->ik", candidate, widths)))
    mean_error = float(np.max(abs(condition_mean - rates)))
    require(conservation < 1e-8 and mean_error < 1e-8, "Rate total or conditional mean changed")
    assigned = np.asarray([composition.path_sign(choices, row["source_id"], row["repeat"]) for row in rows])
    match = (patterns[:, None] == assigned).all(-1)
    require(np.all(match.sum(0) == 1), "Every original source requires one registered latent vector")
    return dict(images=len(rows), deterministic_sign_pattern_count=len(patterns),
                sign_vectors=patterns.tolist(), peak_additional_rate_Hz=max_rate,
                max_bin_total_error_Hz=conservation, max_uniform_conditional_mean_error_Hz=mean_error,
                original_zero_support_preserved=True,
                rank_windows={name: rank_summary(baseline[name], np.asarray(values), match, rows, classes)
                              for name, values in winners.items()},
                probability_bound=max_rate * .0001)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", required=True, type=Path)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    require(sha(args.plan) == args.sha256, "Prospective plan hash differs")
    plan = read(args.plan)
    require(plan["schema"] == "goal37_sensory_composition_plan_v1" and plan["source"] == bind(__file__)
            and plan["transform"] == bind(composition.__file__) and plan["strength"] == composition.STRENGTH,
            "Use only the one preregistered label-free transformation")
    for key in ("goal", "prior_costs", "K3_bound", "K4_bound"):
        verified(plan[key])
    protocol = read(verified(plan["protocol"]))["tasks"]
    out = args.output.resolve()
    require(out.is_relative_to(ROOT.parent / "work") and out.parent.is_dir(), "Use an unused output under work")
    with state_lock(out), reserve(ROOT.parent / "work/cpu_fit_slots", timeout=30):
        require(not out.exists(), "Preserve the original preflight result")
        cpu, wall = time.process_time(), time.monotonic()
        results = {}
        for task in ("3class", "4class"):
            rates, durations, rows, files = load_k3(plan, protocol[task]) if task == "3class" else load_k4(plan)
            results[task] = dict(**assess(rates, durations, rows, protocol[task]["classes"]),
                                 raw_artifacts=list(files.values()))
        write_json(out, dict(schema="goal37_sensory_composition_physical_preflight_v1",
            status="complete", recorded_at=datetime.now(timezone.utc).isoformat(),
            plan=bind(args.plan), results=results, raw_human_trials_read=False,
            outer_held_outcomes_scored=False, new_fits=0, new_native_paths=0,
            actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-wall,
            scope="Integrated sensory rank sensitivity is a physical input diagnostic, not a prediction of Wang "
                  "choices, a human fit, or eligibility for native dispatch.",
            human_fit_accepted=False, goal_complete=False))
    print(json.dumps({task: {name: item["images_with_alternate_winner"]
                            for name, item in r["rank_windows"].items()} for task, r in results.items()}))


if __name__ == "__main__":
    main()
