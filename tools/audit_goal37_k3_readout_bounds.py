"""Bound K3 choice errors using archived t11 trajectories and TRAIN aggregates."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work" / "pooled_human_fit_20261111_v37"
CLASSES = ("cow", "dog", "horse")
NOISES = (.68, .74, .8, .86, .92)
GROUPS = {(noise, label) for noise in NOISES for label in range(3)}
POLICY = dict(rule="gated_sustained_same_winner", threshold_hz=20., margin_hz=0., dwell_ms=50., gate_fraction=.25)
MODES = {"dwell50_from_onset": 500, "no_dwell_from_onset": 0}
ONSET_TICK = 500
ORIGINAL_GATE_TICK = 3000
OMISSIONS = 2
TERMINAL_STATES = (*CLASSES, "timeout")


def need(test, message):
    if not test:
        raise ValueError(message)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def bind(path):
    path = Path(path).resolve(strict=True)
    with path.open("rb") as stream:
        return dict(path=str(path), sha256=hashlib.file_digest(stream, "sha256").hexdigest())


def checked(spec):
    path = Path(spec["path"])
    need(bind(path) == spec, "Immutable input changed: " + path.name)
    return path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_new(path, document):
    path = Path(path).resolve()
    need(path.is_relative_to(WORK.resolve()) and path.parent.is_dir(), "Use a fresh file under Goal37 work")
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    return bind(path)


def register(output):
    start = time.process_time()
    scientific = ROOT / "research" / "GOAL37_K3_RESIDUAL_INFORMATION_20261111.json"
    sources = read(scientific)
    original = read(checked(sources["inputs"]["t11_objective"]))
    protocol = read(checked(sources["inputs"]["protocol"]))["tasks"]["3class"]
    fold = protocol["folds"]["source"][0]
    seal_path = ROOT / "research" / "GOAL37_RECURRENCE_EFFECTS_REVIEW_20261111.json"
    seal = read(seal_path)
    effects = read(checked(seal["report"]))
    view, = (r for r in effects["results"] if r["task"] == "3class" and r["trial"] == 1)
    measured = read(checked(view["measurement"]))
    need(original["held_human_outcomes_read"] is measured["held_human_outcomes_read"]
         is effects["held_human_outcomes_read"] is False and seal["status"] == "independently_verified_TRAIN_diagnostic"
         and original["original_TRAIN_signature"] == measured["original_TRAIN_signature"] == fold["train_signature"]
         and original["original_TRAIN_margins"] == measured["original_TRAIN_margins"]
         and original["actual_output_head_sha256"] == measured["actual_output_head_sha256"] == sources["fixed_head_sha256"]
         and original["candidate_endpoint"] == measured["reference_endpoint"] == sources["inputs"]["t11_endpoints"]
         and measured["anchor_measurement"] == sources["inputs"]["t11_objective"], "Different target or native archive")
    need(tuple(protocol["classes"]) == CLASSES and len(set(fold["train_ids"])) == 84
         and original["human_TRAIN_rows"] == measured["human_TRAIN_rows"] == 8400, "Original TRAIN scope changed")
    targets = []
    for cell in view["cells"]:
        values = cell["human_choice_fractions"]
        integer = [round(560 * v) for v in values]
        need(len(integer) == 5 and integer[-2:] == [0, 0] and sum(integer) == 560
             and max(abs(v - k / 560) for v, k in zip(values, integer, strict=True)) < 1e-12
             and cell["paired_images"] == 28, "Original balanced TRAIN aggregate changed")
        targets.append(dict(noise=cell["noise"], label=CLASSES.index(cell["true_class"]), counts=integer[:3] + integer[-1:]))
    need(len(targets) == 15 and {(r["noise"], r["label"]) for r in targets} == GROUPS, "Require exactly 15 target cells")
    archive = read(checked(original["native_bank"]))
    job, = (j for j in archive["jobs"] if j["job"] == "wang-g33ax-3c-t11")
    need(archive["status"] == job["status"] == "verified", "Exact t11 bank must be verified")
    checked(job["inventory"])
    checked(sources["inputs"]["frozen_inputs"])
    checked(sources["inputs"]["t11_endpoints"])
    record = dict(schema="goal37_k3_t11_readout_bound_registration_v1", status="registered_before_aggregate_bound",
                  registered_at=utc_now(), source=bind(__file__), scope_source=bind(scientific), seal=bind(seal_path),
                  target_review=seal["report"], exact_t11_objective=sources["inputs"]["t11_objective"],
                  protocol=sources["inputs"]["protocol"], frozen_inputs=sources["inputs"]["frozen_inputs"],
                  native_endpoints=sources["inputs"]["t11_endpoints"], native_bank=original["native_bank"],
                  exact_job_inventory=job["inventory"], frozen_head_sha256=sources["fixed_head_sha256"],
                  context="source_0", ownTRAIN_signature=fold["train_signature"], image_count=420, source_count=84,
                  archived_human_TRAIN_rows_represented=8400, targets=targets, state_order=TERMINAL_STATES,
                  locked_original_margins=original["original_TRAIN_margins"], archived_policy=POLICY,
                  relaxed_start_tick=ONSET_TICK, dwell_ticks_by_mode=MODES, timeout_cap=OMISSIONS,
                  oracle_scope="Per-path arbitrary timing from sensory onset; strict >20Hz unique leaders only. "
                  "Fifty-ms dwell retains the original duration, with the original 250ms post-onset gate relaxed. "
                  "No-dwell mode relaxes the duration to a single tick. Both can voluntarily abstain within the "
                  "original two omissions globally, with zero ties and all paths in the denominator. "
                  "Separate JSD and accuracy optima may use different assignments and do not specify a readout.",
                  preliminary_focal_replay_process_seconds=1.953125,
                  raw_human_outcomes_read=False, held_human_outcomes_read=False, native_runs=0, behavioral_fits=0,
                  registration_process_seconds=time.process_time() - start)
    return write_new(output, record)


def first_crossings(counts, start, dwell):
    """For each class return the first legal completion tick or -1."""
    unique = (counts == counts.max(axis=0)).sum(axis=0) == 1
    result = []
    for state in range(3):
        eligible = unique[start:] & (counts[state, start:] == counts[:, start:].max(axis=0)) & (counts[state, start:] > 240)
        runs = np.flatnonzero(np.diff(np.r_[False, eligible, False])).reshape(-1, 2)
        starts = runs[runs[:, 1] - runs[:, 0] > dwell, 0]
        result.append(int(starts[0] + start + dwell) if len(starts) else -1)
    return result


def raw_reachability(plan):
    archive = read(checked(plan["native_bank"]))
    job, = (j for j in archive["jobs"] if j["job"] == "wang-g33ax-3c-t11")
    need(job["inventory"] == plan["exact_job_inventory"], "t11 inventory changed")
    inv = read(checked(job["inventory"]))
    need(inv["backup_complete"] and inv["version_number"] == 1, "Complete exact-v1 inventory required")
    files = {row["name"]: row for row in inv["files"] if row["backup_status"] == "verified"}
    folder = Path(inv["local_directory"]).resolve()
    used = {}

    def artifact(batch, name):
        ref = f"human_outputs/batches/batch_{batch:04d}/{name}"
        row = files[ref]
        local = Path(row["local_path"]).resolve(strict=True)
        proof = bind(local)
        need(local.is_relative_to(folder) and local.stat().st_size == row["size_bytes"]
             and proof["sha256"] == row["sha256"], "Archived file changed: " + ref)
        used[ref] = proof
        return local

    fold = read(checked(plan["protocol"]))["tasks"]["3class"]["folds"]["source"][0]
    with np.load(checked(plan["frozen_inputs"]), allow_pickle=False) as z:
        identity = {int(i): (source, int(label), float(noise), rate) for i, source, label, noise, rate in zip(
            z["index"], z["source_ids"], z["labels"], z["noise"], z["physical_additional_rates_Hz"], strict=True)}
    need(len(identity) == 420 and {item[0] for item in identity.values()} == set(fold["train_ids"])
         and plan["ownTRAIN_signature"] == fold["train_signature"], "Exact source_0 TRAIN scope changed")
    batches = defaultdict(list)
    with checked(plan["native_endpoints"]).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["index"] in identity and row["repeat"] == 0:
                batches[row["batch"]].append(row)
    need({r["index"] for rs in batches.values() for r in rs} == set(identity)
         and sum(map(len, batches.values())) == 420, "Incomplete or duplicated archived R0 support")

    out = []
    for batch, rows in sorted(batches.items()):
        metadata = read(artifact(batch, "batch.json"))
        need(metadata["native_seed"] == 2026110201 and metadata["model_sha256"] == plan["frozen_head_sha256"]
             and metadata["decision_readout_policy"] == POLICY, "Exact t11 circuit, head or readout changed")
        slots = [r["slot"] for r in rows]
        with np.load(artifact(batch, "activity.npz"), allow_pickle=False) as z:
            counts = z["pool_counts"][slots]
            clock = z["time_ms"]
            sensory = z["input_evidence"][slots] * float(z["gain_hz"])
        with np.load(artifact(batch, "selected_readout.npz"), allow_pickle=False) as z:
            saved = {key: z[key][slots] for key in ("choice", "tie", "timeout", "neural_latency_ms")}
        need(counts.shape == (len(rows), 3, 30000) and counts.dtype.kind in "iu"
             and np.min(counts) >= 0 and np.max(counts) <= 240
             and np.allclose(clock, np.arange(30000) * .1, rtol=0., atol=1e-8), "Invalid native geometry or clock")
        cumulative = counts.cumsum(axis=-1, dtype=np.int64)
        rolling = cumulative.copy()
        rolling[..., 500:] -= cumulative[..., :-500]
        for i, row in enumerate(rows):
            idx = row["index"]
            src, label, noise, hz = identity[idx]
            native = row["physical_native_path"]
            item = metadata["items"][slots[i]]
            need((row["source_id"], row["label"], row["noise_level"]) == (src, label, noise)
                 and (item["index"], item["source_id"], item["expected_slot"], item["repeat"]) == (idx, src, slots[i], 0)
                 and native == dict(ref=inv["ref"], version=1, batch=batch, slot=slots[i], seed=2026110201)
                 and row["native_seed"] == 2026110201 and row["slot"] == row["expected_slot"]
                 and np.allclose(sensory[i], hz, rtol=1e-15, atol=1e-13), "Archived path or input identity differs")
            original = first_crossings(rolling[i], ORIGINAL_GATE_TICK, 500)
            at, choice = min(((tick, k) for k, tick in enumerate(original) if tick >= 0), default=(-1, -1))
            need(choice == row["choice"] == saved["choice"][i] and (choice < 0) == row["timeout"] == saved["timeout"][i]
                 and not row["tie"] and not saved["tie"][i], "Native archived state did not replay")
            if choice >= 0:
                latency = (clock[at] - 50.) / 1000.
                need(abs(latency - row["L_s"]) <= 1e-12 and abs(latency - saved["neural_latency_ms"][i] / 1000.) <= 1e-12,
                     "Native archived latency did not replay")
            modes = {mode: first_crossings(rolling[i], ONSET_TICK, dwell) for mode, dwell in MODES.items()}
            need(choice < 0 or all(ticks[choice] >= 0 for ticks in modes.values()), "Relaxation removed an archived choice")
            out.append(dict(index=idx, label=label, noise=noise, physical_path=native, original_choice=choice,
                            original_decision_tick=at, original_gate_dwell_first_ticks=original,
                            earliest_attainable_ticks=modes))
    need(sum(row["original_choice"] < 0 for row in out) == OMISSIONS, "Original omission guard changed")
    return sorted(out, key=lambda row: row["index"]), used


def feasible_histograms(attainable, timeout_cap):
    """Enumerate exact integer histograms without selecting path-level responses."""
    histograms = {(0, 0, 0, 0)}
    for allowed in attainable:
        states = [*allowed, 3]
        histograms = {tuple(count + (index == state) for index, count in enumerate(histogram))
                      for histogram in histograms for state in states
                      if state < 3 or histogram[3] < timeout_cap}
    return histograms


def jsd(counts, human):
    p = [v / sum(counts) for v in counts]
    q = [v / sum(human) for v in human]
    return math.fsum(x * math.log2(2 * x / (x + y)) / 2 for a, b in zip(p, q, strict=True)
                     for x, y in ((a, b), (b, a)) if x > 0.)


def class_error(counts, human, label):
    return abs(Fraction(counts[label], sum(counts)) - Fraction(human[label], sum(human)))


def merge_cell_minima(cells, key):
    totals = {0: 0}
    for cell in cells:
        new = defaultdict(list)
        for used, score in totals.items():
            for n, value in cell.items():
                if used + n <= OMISSIONS:
                    new[used + n].append(score + value[key])
        totals = {n: min(values) for n, values in new.items()}
    need(bool(totals), "The original omission cap cannot be maintained")
    return {n: score / len(cells) for n, score in totals.items()}


def score_bounds(paths, plan):
    grouped = defaultdict(list)
    for path in paths:
        grouped[path["noise"], path["label"]].append(path)
    targets = {(r["noise"], r["label"]): r["counts"] for r in plan["targets"]}
    need(set(grouped) == set(targets) == GROUPS and all(len(rows) == 28 for rows in grouped.values()), "Target coverage differs")
    archived_jsd, archived_accuracy = [], []
    modes = {name: [] for name in MODES}
    all_minima = {name: [] for name in MODES}
    for group, rows in sorted(grouped.items()):
        noise, label = group
        human = targets[group]
        observed = Counter(r["original_choice"] for r in rows)
        baseline = [observed[0], observed[1], observed[2], observed[-1]]
        archived_jsd.append(jsd(baseline, human))
        archived_accuracy.append(class_error(baseline, human, label))
        for mode in MODES:
            allowed = [tuple(k for k, at in enumerate(r["earliest_attainable_ticks"][mode]) if at >= 0) for r in rows]
            histograms = feasible_histograms(allowed, OMISSIONS)
            need(tuple(baseline) in histograms, "Baseline histogram excluded by relaxation")
            per_timeout = {}
            for count in range(OMISSIONS + 1):
                hist = [h for h in histograms if h[3] == count]
                if hist:
                    per_timeout[count] = dict(choice_jsd=min(jsd(h, human) for h in hist),
                                              accuracy_mae=min(class_error(h, human, label) for h in hist))
            all_minima[mode].append(per_timeout)
            modes[mode].append(dict(noise=noise, label=label, class_name=CLASSES[label], human_counts=human,
                archived_counts=baseline, feasible_histograms=len(histograms),
                maximum_reachable_choice_counts=[sum(k in state for state in allowed) for k in range(3)],
                minimum_timeouts=sum(not state for state in allowed),
                by_exact_cell_timeouts={str(n): dict(choice_jsd=v["choice_jsd"], accuracy_mae_exact=str(v["accuracy_mae"]))
                                        for n, v in per_timeout.items()}))
    result = {}
    archived = dict(choice_jsd=math.fsum(archived_jsd) / 15, accuracy_mae=float(sum(archived_accuracy) / 15))
    for mode, cells in modes.items():
        jsd_by_omissions = merge_cell_minima(all_minima[mode], "choice_jsd")
        mae_by_omissions = merge_cell_minima(all_minima[mode], "accuracy_mae")
        best_jsd = min(jsd_by_omissions.values())
        best_mae = min(mae_by_omissions.values())
        result[mode] = dict(cells=cells, min_choice_jsd=best_jsd, min_accuracy_mae=float(best_mae),
            min_accuracy_mae_exact=str(best_mae), choice_jsd_by_exact_omissions=jsd_by_omissions,
            accuracy_mae_by_exact_omissions={n: str(v) for n, v in mae_by_omissions.items()},
            could_reach_original_JSD_margin=best_jsd <= plan["locked_original_margins"]["choice_jsd"],
            could_reach_original_accuracy_margin=float(best_mae) <= plan["locked_original_margins"]["accuracy"])
    return archived, result


def audit(path, digest, output):
    start = time.process_time()
    binding = bind(path)
    need(binding["sha256"] == digest, "Registered plan hash differs")
    plan = read(path)
    need(plan["schema"] == "goal37_k3_t11_readout_bound_registration_v1" and plan["source"] == bind(__file__)
         and plan["dwell_ticks_by_mode"] == MODES and plan["archived_policy"] == POLICY
         and plan["relaxed_start_tick"] == ONSET_TICK and plan["timeout_cap"] == OMISSIONS,
         "Do not alter the preregistered scope")
    for key in ("scope_source", "seal", "target_review"):
        checked(plan[key])
    baseline = read(checked(plan["exact_t11_objective"]))
    need(baseline["original_TRAIN_margins"] == plan["locked_original_margins"], "Original TRAIN margins changed")
    paths, files = raw_reachability(plan)
    archived, bounds = score_bounds(paths, plan)
    need(all(abs(archived[k] - baseline["choice_metrics"]["candidate"][k]) < 1e-12 for k in archived),
         "Archived metrics disagree with original ownTRAIN scoring")
    return write_new(output, dict(schema="goal37_k3_t11_readout_oracle_bound_v1", status="complete",
        recorded_at=utc_now(), plan=binding, source=bind(__file__), original_margins=plan["locked_original_margins"],
        exact_archived_images=len(paths), exact_archived_files=len(files), archived_baseline=archived,
        optimistic_bounds=bounds, per_path_attainable_ticks=paths, exact_input_artifacts=files,
        interpretation=plan["oracle_scope"], raw_human_outcomes_read=False, held_human_outcomes_read=False,
        new_native_paths=0, new_fits=0, readout_selected=False, human_fit_accepted=False, goal_complete=False,
        actual_process_seconds=time.process_time() - start))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--register", type=Path)
    cli.add_argument("--plan", type=Path)
    cli.add_argument("--plan-sha256")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.register and not any((args.plan, args.plan_sha256, args.output)):
        result = register(args.register)
    elif args.plan and args.plan_sha256 and args.output and not args.register:
        result = audit(args.plan, args.plan_sha256, args.output)
    else:
        cli.error("Use --register alone or supply --plan, --plan-sha256 and --output")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
