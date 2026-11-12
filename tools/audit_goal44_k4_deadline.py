"""Audit a common deadline fallback on archived K4 t6 and W0 spike counts."""

from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from behavioral.research import case_locked_readout
from decision.readout import causal_rates
from tools.audit_goal37_k4_omission_bound import GROUPS, TIE, TIMEOUT, jsd
from tools.compare_goal38_sensory_reporting import save_new
from tools.goal39_k4_archive import (
    CLASSES, ENDPOINTS_SHA256, SEED, TRAIN_SIGNATURE, WORK, bound, read, reference, require,
)
from tools.vision_artifacts import _io_path


ROOT = Path(__file__).resolve().parents[1]
PLAN = WORK / "pooled_human_fit_20261112_v44/K4_t6_deadline_registration_02.json"
RESULT = PLAN.with_name("K4_t6_deadline_report_01.json")
SEAL = ROOT / "research/GOAL34_ADAPTIVE_RESULTS_AND_ALLCLASS_DIAGNOSIS_20261105.json"
GOAL = ROOT / "research/HUMAN_FIT_GOAL_20261112_v44.json"
OLD_REPORTING = WORK / "pooled_human_fit_20261111_v38/reporting_original_folds_registration_01.json"
PRIMARY = dict(rule="gated_sustained_same_winner", threshold_hz=20., dwell_ms=50.,
               margin_hz=0., gate_fraction=0.)
FALLBACK = dict(PRIMARY, threshold_hz=10., gate_fraction=1.)
CHOICE_FIELDS = ("choice", "tie", "timeout")
PHYSICAL_FIELDS = ("source_id", "label", "noise_level", "slot", "expected_slot", "native_seed")
COUNTS_PER_CELL = 28
CONTROL_BATCHES = ((0, 4), (1, 5))
TOLERANCE = 1.e-12


def registered_inputs():
    goal = read(GOAL)
    seal = read(SEAL)
    candidate_bank = read(bound(seal["native_bank"]))
    native_review = read(bound(seal["actual_native_review"]))
    item, = (r for r in native_review["records"] if r["task"] == "4class" and r["trial_index"] == 6)
    score = read(bound(item["result"]))
    require(item["failed_choice_guards"] == ["timeout_fraction"] and
            item["ownTRAIN_images"] == score["ownTRAIN_native_paths"] == 560 and
            not score["held_human_outcomes_read"] and score["native_bank"] == seal["native_bank"],
            "Sealed t6 ownTRAIN score and sole failed guard required")
    candidate, = (r for r in candidate_bank["candidates"] if r["parameter_key"] == item["parameter_key"])
    reference_bank = read(bound(score["reference_bank"]))
    center, = (r for r in reference_bank["candidates"] if r["endpoint_path"] == score["reference_endpoint"]["path"])
    require(candidate["endpoint_sha256"] == score["candidate_endpoint"]["sha256"] and
            center["endpoint_sha256"] == score["reference_endpoint"]["sha256"], "Endpoint proof differs")
    t6, = (r["inventory"] for r in candidate_bank["jobs"] if r["job"] == candidate["job"])
    w0, = (r["inventory"] for r in reference_bank["jobs"] if r["job"] == center["job"])
    protected = read(OLD_REPORTING)["tasks"]["4class"]["endpoints"]
    bound(protected, ENDPOINTS_SHA256)
    aggregates = reference(Path(item["result"]["path"]).with_name("ownTRAIN_choices.json"))
    require(aggregates["sha256"] == "c7088e059a17ddf16ca6808dc82f19c32fff249c53806f03b39d631d69b16316",
            "OwnTRAIN aggregates changed")
    return dict(goal=reference(GOAL), source=reference(Path(__file__)), archive_seal=reference(SEAL),
                native_review=seal["actual_native_review"], native_bank=seal["native_bank"],
                reference_bank=score["reference_bank"], prior_score=item["result"], aggregates=aggregates,
                protocol=goal["original_protocol"], protected=protected,
                inventories={"W0": w0, "t6": t6},
                endpoints={"W0": score["reference_endpoint"], "t6": score["candidate_endpoint"]})


def register():
    inputs = registered_inputs()
    require(not RESULT.exists(), "Use a fresh report path")
    return save_new(PLAN, dict(schema="goal44_k4_t6_deadline_v1", inputs=inputs,
        primary=PRIMARY, fallback=FALLBACK, deadline_ms=3000., status="locked_before_replay",
        rule="At the original 3000 ms deadline, only replace primary timeouts with a unique 50 ms "
             "sustained winner measured after the 1050 ms sensory offset. Use the previously registered "
             "10 Hz lower threshold. Preserve all earlier decisions and ties. If any blank/equal path "
             "acquires a response or preferred-control accuracy falls, stop before scoring omissions.",
        bound_rule="Independently assign every original timeout any choice or keep it missing; "
                   "this is an optimistic finite bound, never a prediction. No fitting or held human access."))


def load_endpoints(ref, source_train):
    rows = {}
    with bound(ref).open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            if row["source_id"] not in source_train or row["repeat"] != 0:
                continue
            case_locked_readout.require_row_policy(row, PRIMARY)
            physical = row["physical_native_path"]
            require(row["index"] not in rows and row["task"] == "4class"
                    and row["native_seed"] == physical["seed"] == SEED
                    and row["slot"] == row["expected_slot"] == physical["slot"]
                    and row["batch"] == physical["batch"] and physical["version"] == 1,
                    "Original repeat-zero path binding changed")
            rows[row["index"]] = row
    require(len(rows) == 560 and set(r["source_id"] for r in rows.values()) == source_train,
            "All 560 original ownTRAIN stimuli required")
    return rows


def artifact(inventory, number, name):
    entry = inventory["files_by_name"][f"human_outputs/batches/batch_{number:04d}/{name}"]
    path = Path(entry["local_path"])
    require(path.resolve().is_relative_to(Path(inventory["local_directory"]).resolve())
            and entry["currently_published"] and entry["backup_status"] in ("downloaded", "verified"),
            "Exact published archive required")
    path = _io_path(path)
    ref = reference(path)
    require(ref["sha256"] == entry["sha256"] and path.stat().st_size == entry["downloaded_bytes"],
            "Archived file bytes changed")
    return path, ref


def load_batch(inventory, number):
    data, data_ref = artifact(inventory, number, "activity.npz")
    meta, meta_ref = artifact(inventory, number, "batch.json")
    meta = read(meta)
    require(meta["index"] == number and meta["native_seed"] == SEED and
            meta["input_window_ms"] == [50., 1050.] and meta["decision_readout_policy"] == PRIMARY,
            "Physical clock or policy changed")
    with np.load(data, allow_pickle=False) as raw:
        counts, clock, evidence, gain = (raw[k] for k in
                                        ("pool_counts", "time_ms", "input_evidence", "gain_hz"))
    require(counts.shape == (20, 4, 30000) and counts.dtype.kind in "iu" and
            clock.shape == (30000,) and np.allclose(clock, np.arange(30000)*.1, rtol=0, atol=1.e-8),
            "Expected four populations on the complete 0.1 ms clock")
    return meta, (counts, clock, evidence, gain), [data_ref, meta_ref]


def policies(data):
    counts, clock = data[:2]
    rates = causal_rates(counts, window_ms=50.)
    return tuple(case_locked_readout.apply_policy(rates, clock, policy, window_ms=1000.)
                 for policy in (PRIMARY, FALLBACK))


def nominal(inventory):
    records = []
    for reference_batch, candidate_batch in CONTROL_BATCHES:
        meta, data, files = load_batch(inventory, reference_batch)
        paired_meta, paired_data, paired_files = load_batch(inventory, candidate_batch)
        require(all(meta[k] == paired_meta[k] for k in ("items", "phase", "circuit_parameters")),
                "Nominal cases lost their physical pairing")
        for a, b in zip(data, paired_data, strict=True):
            np.testing.assert_array_equal(a, b)
        primary, secondary = policies(data)
        for slot, item in enumerate(meta["items"]):
            before = int(primary["choice"][slot])
            after = int(secondary["choice"][slot]) if primary["timeout"][slot] else before
            records.append(dict(control=item["control"], preferred=item.get("preferred"), before=before, after=after,
                                files=files + paired_files))
    controls = {name: [r for r in records if r["control"] == name] for name in ("background", "equal", "preferred")}
    require([len(v) for v in controls.values()] == [20, 4, 16], "Nominal coverage changed")
    return dict(background_choices=sum(r["after"] >= 0 for r in controls["background"]),
                equal_choices=sum(r["after"] >= 0 for r in controls["equal"]),
                preferred_correct_before=sum(r["before"] == r["preferred"] for r in controls["preferred"]),
                preferred_correct_after=sum(r["after"] == r["preferred"] for r in controls["preferred"]),
                support={k: len(v) for k, v in controls.items()},
                raw_files=[ref for row in records[::20] for ref in row["files"]])


def omission_replay(rows, inventory):
    changed = {}
    details = []
    for row in rows.values():
        if not row["timeout"]:
            continue
        physical = row["physical_native_path"]
        require(physical["ref"] == inventory["ref"], "Omission archive belongs to a different exact notebook")
        meta, data, files = load_batch(inventory, row["batch"])
        slot = row["slot"]
        require(all(meta["items"][slot][k] == row[k] for k in ("index", "source_id", "label", "noise_level")),
                "Omission batch slot changed")
        primary, secondary = policies(data)
        require(all(primary[k][slot] == row[k] for k in CHOICE_FIELDS), "Primary omission replay changed")
        choice = int(secondary["choice"][slot])
        when = float(secondary["crossing_time_ms"][slot]) if choice >= 0 else None
        if choice >= 0:
            require(1100. - 1.e-8 <= when < 3000., "Invalid causal dwell completion")
            changed[row["index"]] = choice
        details.append(dict(index=row["index"], noise=row["noise_level"], true_class=CLASSES[row["label"]],
                            fallback_choice=CLASSES[choice] if choice >= 0 else None,
                            observed_dwell_completion_ms=when,
                            response_emitted_ms=3000. if choice >= 0 else None, raw_files=files))
    return changed, details


def choice_matrix(rows, replacements):
    counts = {cell: [0] * 6 for cell in GROUPS}
    for row in rows.values():
        if row["timeout"]:
            state = replacements.get(row["index"], TIMEOUT)
        else:
            state = TIE if row["tie"] else row["choice"]
        counts[row["noise_level"], row["label"]][state] += 1
    require(all(sum(values) == COUNTS_PER_CELL for values in counts.values()), "Unbalanced paired support")
    return np.array(list(counts.values()), dtype=np.int64) / COUNTS_PER_CELL


def metrics(human, model):
    indices = np.array([cell[1] for cell in GROUPS])
    return dict(choice_jsd=float(np.mean([jsd(a, b) for a, b in zip(human, model, strict=True)])),
                accuracy_mae=float(np.mean(np.abs((model - human)[np.arange(len(GROUPS)), indices]))),
                max_response_bias=float(np.max(np.abs(np.mean(model[:, :4] - human[:, :4], axis=0)))),
                tie_fraction=float(model[:, TIE].mean()), timeout_fraction=float(model[:, TIMEOUT].mean()))


def audit(expected):
    start, cpu = perf_counter(), process_time()
    require(reference(PLAN)["sha256"] == expected, "Registration hash changed")
    plan = read(PLAN)
    inputs = registered_inputs()
    require(plan["inputs"] == inputs and plan["primary"] == PRIMARY and plan["fallback"] == FALLBACK,
            "Registered inputs or policy changed")
    inventories = {}
    for arm, ref in inputs["inventories"].items():
        inv = read(bound(ref))
        require(inv["backup_complete"] and inv["version_number"] == 1 and inv["session_status"] == "COMPLETE",
                "Complete exact v1 backup required")
        inv["files_by_name"] = {r["name"]: r for r in inv["files"]}
        inventories[arm] = inv
    controls = nominal(inventories["t6"])
    require(controls["background_choices"] == controls["equal_choices"] == 0
            and controls["preferred_correct_after"] >= controls["preferred_correct_before"],
            "Predefined nominal control failed")

    task = read(bound(inputs["protocol"]))["tasks"]["4class"]
    fold = task["folds"]["source"][0]
    require(tuple(task["classes"]) == CLASSES and fold["train_signature"] == TRAIN_SIGNATURE
            and fold["train_rows"] == 11200 and len(fold["train_ids"]) == 112, "Wrong behavioral scope")
    train = set(fold["train_ids"])
    rows = {arm: load_endpoints(ref, train) for arm, ref in inputs["endpoints"].items()}
    protected = load_endpoints(inputs["protected"], train)
    require(rows["W0"].keys() == rows["t6"].keys() == protected.keys(), "Pairwise support changed")
    for index, center in rows["W0"].items():
        require(all(center[k] == rows["t6"][index][k] for k in PHYSICAL_FIELDS) and
                all(center[k] == protected[index][k] for k in (*PHYSICAL_FIELDS, *CHOICE_FIELDS, "L_s", "gap_hz")),
                "Center or physical pairing does not reproduce exact protected W0")
    targets = read(bound(inputs["aggregates"]))
    human = np.array(targets["human_response_matrix"], dtype=float)
    require(targets["original_TRAIN_signature"] == TRAIN_SIGNATURE and targets["held_outcomes_read"] is False
            and human.shape == (20, 6) and np.allclose(human.sum(axis=1), 1, rtol=0, atol=TOLERANCE)
            and np.allclose(human * 560, np.round(human * 560), rtol=0, atol=1.e-8),
            "Verified ownTRAIN aggregate required")
    history = read(bound(inputs["prior_score"]))
    margins = fold["human_human_margins"]
    require(margins == history["original_TRAIN_margins"], "Original margins changed")
    observed = {}
    for arm, original in (("W0", "reference"), ("t6", "candidate")):
        before = metrics(human, choice_matrix(rows[arm], {}))
        require(all(abs(v - history["choice_metrics"][original][k]) < TOLERANCE for k, v in before.items()),
                "Exact count arithmetic did not reproduce prior metrics")
        replacements, replay = omission_replay(rows[arm], inventories[arm])
        observed[arm] = dict(original=before, with_fallback=metrics(human, choice_matrix(rows[arm], replacements)),
                             omissions=len(replay), recovered=len(replacements), replay=replay)

    omitted = [row["index"] for row in rows["t6"].values() if row["timeout"]]
    require(len(omitted) == 3, "Expected the three measured candidate omissions")
    possibilities = [metrics(human, choice_matrix(rows["t6"], dict(zip(omitted, assignment, strict=True))))
                     for assignment in product((0, 1, 2, 3, TIMEOUT), repeat=len(omitted))]
    minima = {k: min(p[k] for p in possibilities) for k in ("choice_jsd", "accuracy_mae")}
    reference_choice = observed["W0"]["with_fallback"]
    candidate_choice = observed["t6"]["with_fallback"]
    guards = {k: candidate_choice[k] <= reference_choice[k] + TOLERANCE for k in reference_choice}
    result = dict(schema="goal44_k4_t6_deadline_result_v1", status="verified_archived_ownTRAIN_diagnostic",
                  registration=reference(PLAN), nominal=controls, matched_original_paths_per_arm=560,
                  conditions_order=[list(cell) for cell in GROUPS], original_margins=margins, arms=observed,
                  recovered_relative_choice_guards=guards,
                  optimistic_omission_bound=dict(assignments=len(possibilities), independent_minima=minima,
                      both_margins_possible=any(p["choice_jsd"] <= margins["choice_jsd"] and
                                                p["accuracy_mae"] <= margins["accuracy"] for p in possibilities)),
                  historical_joint_error={"W0": history["matched_reference_objective"]["total"],
                                          "t6": history["objective"]},
                  fallback_time_confidence_refit=False, held_human_outcomes_read=False,
                  new_native_paths=0, new_remote_jobs=0, human_fit_accepted=False, goal_complete=False,
                  actual_process_seconds=process_time() - cpu, wall_seconds=perf_counter() - start)
    save_new(RESULT, result)
    return dict(report=reference(RESULT), recovered={a: v["recovered"] for a, v in observed.items()},
                guards=guards, omission_bound=minima, t6_choice=candidate_choice)


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("register")
    replay = sub.add_parser("audit")
    replay.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(register() if args.action == "register" else audit(args.sha256))


if __name__ == "__main__":
    main()

