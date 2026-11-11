"""Test one fixed causal leader-history gate on the saved K3 t11 trajectories."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import time

import numpy as np

from behavioral.research import control_eligibility
from tools import audit_goal37_k3_readout_bounds as archive


WORK = archive.WORK
RULE = dict(threshold_hz=20., original_dwell_ticks=500, history_ticks=1500,
            required_lead_ticks=1000, gate_tick=3000, onset_tick=500, stop_exclusive_tick=30000,
            dt_ms=.1)
CONTROL_BATCHES = {"background": 3, "rotating": 4}
STATE_NAMES = (*archive.CLASSES, "tie", "timeout")
GUARDS = ("choice_jsd", "accuracy_mae", "max_response_bias", "tie_fraction", "timeout_fraction")
TOLERANCE = 1e-12


def register(output):
    started = time.process_time()
    reach = WORK / "K3_t11_readout_bound_01.json"
    bound = archive.read(reach)
    frozen = archive.read(archive.checked(bound["plan"]))
    bank = archive.read(archive.checked(frozen["native_bank"]))
    manifest = archive.read(archive.checked(bank["jobs_manifest"]))
    job, = (j for j in manifest["jobs"] if j["job"] == "wang-g33ax-3c-t11")
    candidate, = (j for j in bank["candidates"] if j["job"] == job["job"])
    inventory = archive.read(archive.checked(frozen["exact_job_inventory"]))
    archive.need(bound["status"] == "complete" and bound["exact_archived_images"] == 420
                 and not bound["held_human_outcomes_read"] and frozen["archived_policy"] == job["decision_readout"]
                 and inventory["ref"] == job["kernel_slug"] and inventory["version_number"] == 1
                 and job["native_plan"]["candidates"] == [candidate["candidate"]]
                 and candidate["endpoint_sha256"] == frozen["native_endpoints"]["sha256"], "Frozen t11 identity differs")
    control_files = {}
    by_name = {row["name"]: row for row in inventory["files"] if row["backup_status"] == "verified"}
    for control, batch_index in CONTROL_BATCHES.items():
        batch = job["native_plan"]["batches"][batch_index]
        archive.need(batch["index"] == batch_index and batch["phase"] == control + "_control"
                     and batch["setting"] == candidate["candidate"], "Nominal control uses a different physical setting")
        files = {}
        for name in ("batch.json", "activity.npz", "selected_readout.npz"):
            record = by_name[f"human_outputs/batches/batch_{batch_index:04d}/{name}"]
            binding = archive.bind(record["local_path"])
            archive.need(binding["sha256"] == record["sha256"]
                         and Path(binding["path"]).is_relative_to(Path(inventory["local_directory"]).resolve()),
                         "Nominal artifact differs from exact archive")
            files[name] = binding
        control_files[control] = files
    return archive.write_new(output, dict(schema="goal37_k3_causal_competition_history_registration_v1",
        status="registered_before_diagnostic_scoring", recorded_at=archive.utc_now(), source=archive.bind(__file__),
        dependencies=[archive.bind(archive.__file__), archive.bind(control_eligibility.__file__)],
        archived_oracle=archive.bind(reach), exact_ownTRAIN_registration=bound["plan"], native_manifest=bank["jobs_manifest"],
        native_archive=frozen["native_bank"], native_endpoint_reference=frozen["native_endpoints"],
        untouched_reference_choice_metrics=frozen["exact_t11_objective"], archived_policy=archive.POLICY,
        control_files=control_files, candidate_count=1, diagnostic_rule=RULE, choice_guards=GUARDS,
        choice_guard_nonworse_tolerance=TOLERANCE,
        rule_description="At the end of the original strict 20Hz, 50ms same-unique-winner dwell, the current "
        "leader must have been the unique leader on at least 1000 of the preceding 1500 ticks, including "
        "the current tick. All history is after onset. This check is in addition to original eligibility "
        "at that endpoint. It does not restart the original dwell or require 20Hz during history. No future "
        "ticks, stimulus labels, noise condition or human outcomes enter the readout.",
        same_native_paths=420, nominal_paths=40, original_ownTRAIN_cells=15,
        prior_costs=bound["plan"], registration_process_seconds=time.process_time() - started,
        new_native_paths=0, new_fits=0, held_human_outcomes_read=False, raw_human_outcomes_read=False))


def rolling_spikes(counts):
    cumulative = np.cumsum(counts, axis=-1, dtype=np.int64)
    rolling = cumulative.copy()
    rolling[..., 500:] -= cumulative[..., :-500]
    return rolling


def readout(counts):
    """Return the first causal qualifying endpoint, its class, and history count."""
    max_count = counts.max(axis=0)
    unique = (counts == max_count).sum(axis=0) == 1
    leaders = unique & (counts == max_count)
    threshold = int(RULE["threshold_hz"] * 12)
    window = RULE["history_ticks"]
    gate = RULE["gate_tick"]
    onset = RULE["onset_tick"]
    now = np.arange(len(max_count))
    choices = []
    for label, lead in enumerate(leaders):
        above = lead[gate:] & (counts[label, gate:] > threshold)
        runs = np.flatnonzero(np.diff(np.r_[False, above, False])).reshape(-1, 2)
        eligible = np.zeros_like(lead)
        for start, stop in runs[runs[:, 1] - runs[:, 0] > RULE["original_dwell_ticks"]]:
            eligible[gate + start + RULE["original_dwell_ticks"]:gate + stop] = True
        history = lead.astype(np.int64)
        history[:onset] = 0
        np.cumsum(history, out=history)
        history[window:] -= history[:-window].copy()
        passed = np.flatnonzero(eligible & (now >= onset + window - 1) & (history >= RULE["required_lead_ticks"]))
        if len(passed):
            tick = int(passed[0])
            choices.append((tick, label, int(history[tick])))
    return min(choices, default=(-1, -1, None))


def original_readout(counts):
    crossings = archive.first_crossings(counts, RULE["gate_tick"], RULE["original_dwell_ticks"])
    return min(((tick, label) for label, tick in enumerate(crossings) if tick >= 0), default=(-1, -1))


def analyze_batch(files, indices, ref, setting, head):
    metadata = archive.read(archive.checked(files["batch.json"]))
    archive.need(metadata["native_seed"] == 2026110201 and metadata["setting"] == setting
                 and metadata["model_sha256"] == head and metadata["decision_readout_policy"] == archive.POLICY,
                 "Archive native source, setting, head or readout differs")
    with np.load(archive.checked(files["activity.npz"]), allow_pickle=False) as bank:
        raw = bank["pool_counts"][indices]
        clock = bank["time_ms"]
    with np.load(archive.checked(files["selected_readout.npz"]), allow_pickle=False) as bank:
        saved = {key: bank[key][indices] for key in ("choice", "tie", "timeout", "neural_latency_ms")}
    length = RULE["stop_exclusive_tick"]
    archive.need(raw.shape == (len(indices), 3, length) and raw.dtype.kind in "iu" and np.min(raw) >= 0
                 and np.max(raw) <= 240 and np.allclose(clock, np.arange(length) * RULE["dt_ms"], atol=1e-8, rtol=0.),
                 "Archive geometry or physical time differs")
    output = []
    for i, (slot, counts) in enumerate(zip(indices, rolling_spikes(raw), strict=True)):
        original_tick, original = original_readout(counts)
        tick, choice, history = readout(counts)
        archive.need(original == saved["choice"][i] and not saved["tie"][i]
                     and bool(saved["timeout"][i]) == (original < 0), "Original readout choice states did not replay")
        if original >= 0:
            archive.need(abs(clock[original_tick] - 50. - saved["neural_latency_ms"][i]) < 1e-9
                         and (tick < 0 or tick >= original_tick), "Original latency failed replay or new gate advanced it")
        else:
            archive.need(tick < 0 and math.isnan(saved["neural_latency_ms"][i]), "A gate cannot manufacture a decision")
        output.append(dict(slot=slot, ref=ref, original_choice=original, candidate_choice=choice,
                           original_decision_tick=original_tick, candidate_decision_tick=tick,
                           leader_history_ticks=history,
                           original_neural_latency_ms=None if original < 0 else float(clock[original_tick] - 50.),
                           candidate_neural_latency_ms=None if choice < 0 else float(clock[tick] - 50.)))
    return metadata, output


def latency(rows):
    paired = [row for row in rows if row["original_neural_latency_ms"] is not None
              and row["candidate_neural_latency_ms"] is not None]
    delays = [row["candidate_neural_latency_ms"] - row["original_neural_latency_ms"] for row in paired]
    return dict(reference_decisions=sum(row["original_choice"] >= 0 for row in rows),
                candidate_decisions=sum(row["candidate_choice"] >= 0 for row in rows),
                paired_decisions=len(paired), delayed=sum(d > 1e-9 for d in delays),
                mean_paired_delay_ms=None if not delays else math.fsum(delays) / len(delays),
                paired_delay_quantiles_10_50_90_max_ms=None if not delays else np.quantile(delays, [.1,.5,.9,1.]).tolist(),
                changed_states=sum(row["original_choice"] != row["candidate_choice"] for row in rows))


def metrics(rows, targets):
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["noise"], row["label"]].append(row)
    target = {(row["noise"], row["label"]): row["counts"] for row in targets}
    archive.need(set(by_group) == set(target) == archive.GROUPS, "Original 15 ownTRAIN cells required")
    scores, table = {}, []
    for name, key in (("reference", "original_choice"), ("candidate", "candidate_choice")):
        sums, human_sums = [0] * 4, [0] * 4
        divergences, errors = [], []
        for group, paths in sorted(by_group.items()):
            human = target[group]
            archive.need(len(paths) == 28 and sum(human) == 560, "Balanced source_0 cell support changed")
            counts = Counter(row[key] for row in paths)
            histogram = [counts[k] for k in (0,1,2,-1)]
            d = archive.jsd(histogram, human)
            a = archive.class_error(histogram, human, group[1])
            divergences.append(d)
            errors.append(a)
            sums = [x+y for x,y in zip(sums,histogram,strict=True)]
            human_sums = [x+y for x,y in zip(human_sums,human,strict=True)]
            table.append(dict(arm=name, noise=group[0], class_name=archive.CLASSES[group[1]],
                              human_counts=human, readout_counts=histogram, choice_jsd=d, accuracy_mae=float(a)))
        scores[name] = dict(choice_jsd=math.fsum(divergences)/15, accuracy_mae=float(sum(errors)/15),
                            max_response_bias=max(abs(sums[k]/420 - human_sums[k]/8400) for k in range(3)),
                            tie_fraction=0., timeout_fraction=sums[-1]/420)
    return scores, table


def run(plan_path, sha256, output):
    started = time.process_time()
    plan_binding = archive.bind(plan_path)
    archive.need(plan_binding["sha256"] == sha256 and not Path(output).exists(), "Use exact registration and a fresh output")
    plan = archive.read(plan_path)
    archive.need(plan["schema"] == "goal37_k3_causal_competition_history_registration_v1"
                 and plan["source"] == archive.bind(__file__) and plan["diagnostic_rule"] == RULE
                 and plan["candidate_count"] == 1 and tuple(plan["choice_guards"]) == GUARDS
                 and plan["choice_guard_nonworse_tolerance"] == TOLERANCE, "Prospective rule or choice policy changed")
    for ref in plan["dependencies"]:
        archive.checked(ref)
    old = archive.read(archive.checked(plan["archived_oracle"]))
    frozen = archive.read(archive.checked(plan["exact_ownTRAIN_registration"]))
    reference = archive.read(archive.checked(plan["untouched_reference_choice_metrics"]))
    bank = archive.read(archive.checked(plan["native_archive"]))
    archive.checked(plan["native_manifest"])
    archive.checked(plan["native_endpoint_reference"])
    candidate, = (r for r in bank["candidates"] if r["job"] == "wang-g33ax-3c-t11")
    setting = candidate["candidate"]
    head = frozen["frozen_head_sha256"]
    by_batch = defaultdict(list)
    for path in old["per_path_attainable_ticks"]:
        by_batch[path["physical_path"]["batch"]].append(path)
    ref = old["per_path_attainable_ticks"][0]["physical_path"]["ref"]
    paths = []
    for batch, rows in sorted(by_batch.items()):
        files = {name: old["exact_input_artifacts"][f"human_outputs/batches/batch_{batch:04d}/{name}"]
                 for name in ("batch.json", "activity.npz", "selected_readout.npz")}
        slots = [row["physical_path"]["slot"] for row in rows]
        meta, decoded = analyze_batch(files, slots, ref, setting, head)
        for row, actual in zip(rows, decoded, strict=True):
            item = meta["items"][actual["slot"]]
            archive.need(actual["original_choice"] == row["original_choice"]
                         and actual["original_decision_tick"] == row["original_decision_tick"]
                         and row["physical_path"] == dict(ref=ref, version=1, batch=batch, slot=actual["slot"], seed=2026110201)
                         and (row["index"], row["label"], row["noise"]) == (item["index"], item["label"], item["noise_level"]),
                         "Pair escaped the verified archived image path")
            paths.append(dict(actual, index=row["index"], label=row["label"], noise=row["noise"],
                              physical_path=row["physical_path"]))
    archive.need(len(paths) == len({row["index"] for row in paths}) == 420, "Complete frozen TRAIN paths required")
    scores, table = metrics(paths, frozen["targets"])
    archive.need(all(abs(v - reference["choice_metrics"]["candidate"][k]) <= 1e-12
                     for k, v in scores["reference"].items()), "Original five choice metrics did not replay")
    deltas = {key: scores["candidate"][key] - scores["reference"][key] for key in GUARDS}
    guards = {key: value <= TOLERANCE for key, value in deltas.items()}
    controls = {}
    for name, batch in CONTROL_BATCHES.items():
        metadata, decoded = analyze_batch(plan["control_files"][name], list(range(20)), ref, setting, head)
        archive.need(metadata["index"] == batch and metadata["phase"] == name + "_control", "Nominal batch identity differs")
        original = [r["original_choice"] for r in decoded]
        new = [r["candidate_choice"] for r in decoded]
        if name == "background":
            controls[name] = dict(reference_crossings=sum(v >= 0 for v in original), candidate_crossings=sum(v >= 0 for v in new))
        else:
            equal = [i for i, item in enumerate(metadata["items"]) if item.get("control") == "equal"]
            controls[name] = dict(reference_preferred=control_eligibility.preferred_response(metadata["items"], original, 3),
                                  candidate_preferred=control_eligibility.preferred_response(metadata["items"], new, 3),
                                  equal_control_state_counts={"reference": dict(Counter(original[i] for i in equal)),
                                                              "candidate": dict(Counter(new[i] for i in equal))})
        controls[name]["neural_timing"] = latency(decoded)
        controls[name]["readouts"] = decoded
    archive.need(controls["background"]["reference_crossings"] == candidate["background_crossings"]
                 and controls["rotating"]["reference_preferred"] == candidate["preferred_control"], "Nominal baseline did not replay")
    controls_eligible = (controls["background"]["candidate_crossings"] <= 1
                         and controls["rotating"]["candidate_preferred"]["eligible"])
    focus = {"cow_92": latency([row for row in paths if row["label"] == 0 and row["noise"] == .92]),
             "easy_68_74": latency([row for row in paths if row["noise"] <= .74])}
    return archive.write_new(output, dict(schema="goal37_k3_causal_competition_history_diagnostic_v1", status="complete",
        recorded_at=archive.utc_now(), registration=plan_binding, source=archive.bind(__file__), rule=RULE,
        original_margins=frozen["locked_original_margins"], choice_scores=scores, raw_guard_deltas=deltas, choice_guards=guards,
        nominal_control_eligible=controls_eligible, nominal_controls=controls, scored_images=len(paths),
        native_neural_latency=latency(paths), focus_neural_latency=focus, choice_cells=table, paired_readouts=paths,
        scoped_pass_all_guards=all(guards.values()) and controls_eligible,
        scope="Archived source_0 ownTRAIN R0 diagnostic, one fixed causal rule; neural latency is not human DT or RT.",
        new_native_paths=0, new_fits=0, held_human_outcomes_read=False, raw_human_outcomes_read=False,
        readout_promoted=False, human_fit_accepted=False, goal_complete=False, actual_process_seconds=time.process_time()-started))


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
        result = run(args.plan, args.plan_sha256, args.output)
    else:
        cli.error("Use --register alone or supply --plan, --plan-sha256 and --output")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
