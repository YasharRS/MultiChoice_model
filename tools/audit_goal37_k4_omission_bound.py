"""Audit how far omission-only changes could move the archived K4 paired R3 fits."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import file_digest
from itertools import product
import json
from math import ceil, isclose, log2
from pathlib import Path
from statistics import mean
import time

from tools.kaggle_parallel_vision import state_lock, write_json


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
CLASSES = ("car", "cow", "cup", "pear")
NOISE = (.68, .74, .80, .86, .92)
GROUPS = tuple(product(NOISE, range(4)))
CHOICES = range(4)
TIE, TIMEOUT = 4, 5
PER_CELL = 84
TOTAL = len(GROUPS) * PER_CELL
ARMS = ("a1", "a1p5", "reference")
TOLERANCE = 1e-12
SCHEMA = "goal37_K4_paired_R3_omission_bound_plan_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def binding(path):
    path = Path(path).resolve(strict=True)
    with path.open("rb") as stream:
        return dict(path=str(path), sha256=file_digest(stream, "sha256").hexdigest())


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def checked(ref):
    require(binding(ref["path"]) == ref, f"Changed archive {Path(ref['path']).name}")
    return Path(ref["path"])


def inputs(paired_seal, wave2_seal):
    paired = read(paired_seal)
    wave2 = read(wave2_seal)
    require(paired["schema"] == "goal35_K4_confirmatory_review_and_failure_localization_v1"
            and paired["status"] == "negative_choice_gate_preserved"
            and paired["actual_repetitions_per_image"] == 3
            and paired["held_human_outcomes_read"] is False
            and wave2["schema"] == "goal37_recurrence_two_wave_scientific_review_v1",
            "Original reviewed K4 archive and independent Wave 2 choice diagnostic required")
    physical = read(checked(paired["independent_trace_review"]))
    require(physical["status"] == "verified_native_TRAIN_localization"
            and physical["source0_TRAIN_only"] is True and physical["all_omissions_never_reach_20Hz"] is True,
            "Verified ownTRAIN omission traces required")
    review = read(checked(paired["paired_R3_review"]))
    require(review["schema"] == "independent_K4t5_paired_a1_a1p5_R3_choice_confirmation_v34"
            and review["status"] == "verified" and review["union"]["paired_case_streams"] is True
            and review["union"]["actual_native_paths"] == 4320
            and review["original_human_TRAIN_rows"] == 11200 and review["held_human_outcomes_read"] is False,
            "Complete independently verified paired R3 bank required")
    goal = read(checked(wave2["goal"]))
    protocol_ref = goal["invariants"]["original_protocol"]
    protocol = read(checked(protocol_ref))
    task = protocol["tasks"]["4class"]
    fold = task["folds"]["source"][0]
    require(tuple(task["classes"]) == CLASSES and fold["fold"] == 0
            and fold["train_rows"] == 11200 and len(fold["train_ids"]) == 112
            and fold["train_signature"] == review["original_TRAIN_signature"]
            and fold["human_human_margins"] == review["original_HH_margins_unchanged"],
            "Original ownTRAIN labels, fold and human-human margins required")
    reference = read(checked(review["reference_R10_bank"]))
    ref, = (row for row in reference["jobs"] if row["task"] == "4class")
    require(ref["readout_eligible"] is True, "Reference controls did not qualify")
    endpoints = dict(review["union_endpoints"],
                     reference=dict(path=ref["endpoint_path"], sha256=ref["endpoint_sha256"]))
    require(set(endpoints) == set(ARMS), "All archived arms required")
    for endpoint in endpoints.values():
        checked(endpoint)
    return dict(paired_seal=binding(paired_seal), wave2_seal=binding(wave2_seal),
                paired_review=paired["paired_R3_review"], physical_trace_review=paired["independent_trace_review"],
                protocol=protocol_ref, source0_train_signature=fold["train_signature"],
                wave2_choice_aggregates=wave2["wave2_paired_choice_diagnostic"],
                protected_best=wave2["protected_best"], reference_bank=review["reference_R10_bank"],
                endpoints=endpoints, prior_K4_costs=review["costs"]), review, fold


def human_counts(ref):
    """Read independently replayed aggregates only, then recover integer counts."""
    wave = read(checked(ref))
    require(wave["status"] == "verified_ownTRAIN_diagnostic" and not wave["held_human_outcomes_read"],
            "Verified TRAIN aggregate proof required")
    arm = next(row for row in wave["results"] if row["task"] == "4class" and row["cells"])
    require(tuple(arm["response_states"]) == (*CLASSES, "tie", "timeout"), "Choice order changed")
    result = {}
    for cell in arm["cells"]:
        key = cell["noise"], CLASSES.index(cell["true_class"])
        fractions = cell["human_choice_fractions"]
        counts = tuple(round(f * 560) for f in fractions)
        require(key not in result and cell["paired_images"] == 28 and len(counts) == 6
                and min(counts) >= 0 and sum(counts) == 560 and not any(counts[TIE:])
                and all(isclose(f, n / 560, rel_tol=0, abs_tol=TOLERANCE) for f, n in zip(fractions, counts)),
                "Incomplete, noninteger or inconsistent archived human aggregate")
        result[key] = counts
    require(set(result) == set(GROUPS), "All original choice cells required")
    return result


def endpoint_rows(ref, own):
    rows = {}
    with checked(ref).open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            if row["source_id"] not in own or row["repeat"] not in (0, 1, 2):
                continue
            key = row["index"], row["repeat"]
            physical = row["physical_native_path"]
            require(key not in rows and row["task"] == "4class" and physical["version"] == 1
                    and physical["seed"] == row["native_seed"]
                    and physical["slot"] == row["slot"] == row["expected_slot"]
                    and physical["batch"] == row["batch"]
                    and row["threshold_hz"] == 20. and row["readout_dwell_ms"] == 50.
                    and row["readout_gate_fraction"] == row["readout_margin_hz"] == 0.
                    and row["readout_rule"] == "gated_sustained_same_winner",
                    "Paired physical path or readout binding changed")
            rows[key] = row
    physical = {(row["physical_native_path"]["ref"], row["batch"], row["slot"], row["native_seed"])
                for row in rows.values()}
    require(len(rows) == len(physical) == TOTAL, "Exactly 1680 unique measured ownTRAIN paths required")
    return rows


def paired_rows(endpoints, fold):
    own = set(fold["train_ids"])
    arms = {arm: endpoint_rows(endpoints[arm], own) for arm in ARMS}
    reference = arms["reference"]
    for arm in ("a1", "a1p5"):
        rows = arms[arm]
        require(rows.keys() == reference.keys(), "Compared arms lost paired support")
        for key, row in rows.items():
            prior = reference[key]
            require(all(row[field] == prior[field] for field in
                        ("source_id", "label", "noise_level", "slot", "native_seed")),
                    "Paired stimulus or random stream changed")
    return arms


def outcome(row):
    if row["timeout"] or row["tie"]:
        require(row["timeout"] != row["tie"] and row["choice"] == -1, "Invalid unmade decision")
        return TIMEOUT if row["timeout"] else TIE
    require(row["choice"] in CHOICES, "Invalid measured response")
    return row["choice"]


def arm_counts(rows):
    counts = {key: [0] * 6 for key in GROUPS}
    by_image = defaultdict(list)
    omitted_cells = []
    for (index, _), row in rows.items():
        cell = row["noise_level"], row["label"]
        state = outcome(row)
        counts[cell][state] += 1
        by_image[cell, index].append(state)
        if state == TIMEOUT:
            omitted_cells.append(cell)
    require(len(by_image) == 560 and all(len(states) == 3 for states in by_image.values())
            and all(sum(counts[key]) == PER_CELL for key in GROUPS), "Paired R3 cell support changed")
    consensus = Counter(cell for (cell, _), states in by_image.items() if len(set(states)) == 1)
    unanimous_correct = Counter(cell for (cell, _), states in by_image.items() if states == [cell[1]] * 3)
    return counts, omitted_cells, consensus, unanimous_correct


def jsd(p, q):
    return .5 * sum(x * log2(2 * x / (a + b)) for a, b in zip(p, q) for x in (a, b) if x > 0)


def fractions(counts, denominator):
    return [value / denominator for value in counts]


def accuracy_residual(human, native, cell):
    label = cell[1]
    return Fraction(native[cell][label], PER_CELL) - Fraction(human[cell][label], 560)


def metrics(human, native):
    target = {cell: fractions(human[cell], 560) for cell in GROUPS}
    model = {cell: fractions(native[cell], PER_CELL) for cell in GROUPS}
    return dict(choice_jsd=mean(jsd(target[cell], model[cell]) for cell in GROUPS),
                accuracy_mae=float(mean(abs(accuracy_residual(human, native, cell)) for cell in GROUPS)),
                max_response_bias=max(abs(mean(model[cell][label] - target[cell][label] for cell in GROUPS))
                                      for label in CHOICES),
                tie_fraction=mean(model[cell][TIE] for cell in GROUPS),
                timeout_fraction=mean(model[cell][TIMEOUT] for cell in GROUPS))


def minimum_changes(error, margin):
    # One path changes the aggregate accuracy component by at most 1/TOTAL.
    gap = error - Fraction(str(margin)) - Fraction(str(TOLERANCE))
    return max(0, ceil(TOTAL * gap))


def omission_bound(human, counts, omissions, reference, margins):
    require(len(omissions) <= 5, "Unexpected omission count outside this finite exact audit")
    extrema = {name: float("inf") for name in reference}
    minimum_mae = minimum_over = Fraction(1)
    feasibility = Counter()
    # TIMEOUT means keep the actual omission. No ordinary response is changed.
    for assignments in product((*CHOICES, TIMEOUT), repeat=len(omissions)):
        counterfactual = {cell: values.copy() for cell, values in counts.items()}
        for cell, response in zip(omissions, assignments):
            counterfactual[cell][TIMEOUT] -= 1
            counterfactual[cell][response] += 1
        score = metrics(human, counterfactual)
        residual = [accuracy_residual(human, counterfactual, cell) for cell in GROUPS]
        minimum_mae = min(minimum_mae, mean(abs(r) for r in residual))
        minimum_over = min(minimum_over, mean(max(Fraction(0), r) for r in residual))
        for key, value in score.items():
            extrema[key] = min(extrema[key], value)
        guards = all(value <= reference[key] + TOLERANCE for key, value in score.items())
        within = (score["choice_jsd"] <= margins["choice_jsd"] + TOLERANCE
                  and score["accuracy_mae"] <= margins["accuracy"] + TOLERANCE)
        feasibility["all_reference_guards"] += guards
        feasibility["both_original_choice_margins"] += within
        feasibility["both_margins_and_all_guards"] += within and guards
        if TIMEOUT not in assignments:
            feasibility["full_rescue_all_reference_guards"] += guards
    return dict(counterfactual_assignments=5 ** len(omissions), complete_rescue_assignments=4 ** len(omissions),
                independent_endpoint_minima=extrema, feasible_assignment_counts=dict(feasibility),
                minimum_accuracy_mae=float(minimum_mae), minimum_mean_overaccuracy=float(minimum_over),
                ordinary_correctness_changes_at_least=minimum_changes(minimum_mae, margins["accuracy"]),
                existing_correct_decisions_changed_at_least=minimum_changes(minimum_over, margins["accuracy"]))


def prepare(plan_path, output):
    require(not plan_path.exists() and not output.exists() and output.is_relative_to(WORK.resolve()),
            "Use a fresh plan and output under project work")
    refs, _, _ = inputs(ROOT / "research/GOAL35_K4_REPEAT_AND_OMISSION_REVIEW_20261105.json",
                        ROOT / "research/GOAL37_RECURRENCE_WAVE2_REVIEW_20261111.json")
    plan = dict(schema=SCHEMA, status="registered_no_oracle_run",
                recorded_at=datetime.now(timezone.utc).isoformat(), source=binding(__file__), inputs=refs,
                output=str(output), task="4class", context="source_0", real_new_fits=0, new_native_paths=0,
                rule="Enumerate unchanged or one of four responses for each measured timeout only. "
                     "These hypothetical assignments are never measured or deployed. Bound ordinary correctness "
                     "changes via per-path accuracy error and bound existing correct-to-incorrect changes "
                     "using the positive overaccuracy portion alone.")
    write_json(plan_path, plan)
    return plan


def audit(plan_path):
    cpu, tick = time.process_time(), time.monotonic()
    plan = read(plan_path)
    require(plan["schema"] == SCHEMA and plan["status"] == "registered_no_oracle_run"
            and plan["source"] == binding(__file__), "Exact registered audit source required")
    declared = plan["inputs"]
    refs, review, fold = inputs(checked(declared["paired_seal"]), checked(declared["wave2_seal"]))
    require(refs == declared, "A registered input binding changed")
    checked(refs["protected_best"])
    human = human_counts(refs["wave2_choice_aggregates"])
    arms = {arm: arm_counts(rows) for arm, rows in paired_rows(refs["endpoints"], fold).items()}
    ref = metrics(human, arms["reference"][0])
    margins = fold["human_human_margins"]
    for arm, original in (("reference", review["reference_R3_metrics"]),
                          *((a, review["conditions"][a]["choice_metrics"]) for a in ("a1", "a1p5"))):
        require(all(isclose(value, original[key], rel_tol=0, abs_tol=TOLERANCE)
                    for key, value in metrics(human, arms[arm][0]).items()),
                "Independent measured choice arithmetic disagrees with original score")
    records = {}
    for arm, (counts, omissions, consensus, correct) in arms.items():
        entry = dict(actual_choice_metrics=metrics(human, counts), actual_omissions=len(omissions),
                     cells=[dict(noise=cell[0], true_class=CLASSES[cell[1]], human_counts=human[cell],
                                 actual_native_counts=counts[cell], actual_omissions=counts[cell][TIMEOUT],
                                 all_three_same_response=consensus[cell], all_three_correct=correct[cell],
                                 accuracy_residual=float(accuracy_residual(human, counts, cell))) for cell in GROUPS])
        if arm != "reference":
            entry["hypothetical_omission_only_bound"] = omission_bound(human, counts, omissions, ref, margins)
        records[arm] = entry
    return dict(schema="goal37_K4_paired_R3_omission_bound_result_v1", status="verified_cached_diagnostic",
                plan=binding(plan_path), original_margins=margins, actual_paths_per_arm=TOTAL,
                original_ownTRAIN_images=560, original_human_TRAIN_observations=11200,
                response_states=[*CLASSES, "tie", "timeout"], records=records,
                bound_scope="Independent minima may require different hypothetical assignments. "
                            "Lower bounds concern changing archived ordinary correctness, not sample size or "
                            "the number of images required for a new native run.",
                no_human_trial_files_read=True, held_human_outcomes_read=False,
                new_fits=0, new_native_paths=0, native_promotion=False,
                human_fit_accepted=False, goal_complete=False,
                actual_process_seconds=time.process_time() - cpu, wall_seconds=time.monotonic() - tick)


def main():
    cli = ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="action", required=True)
    inspect = subs.add_parser("prepare")
    inspect.add_argument("--plan", type=Path, required=True)
    inspect.add_argument("--output", type=Path, required=True)
    run = subs.add_parser("audit")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--sha256", required=True)
    args = cli.parse_args()
    if args.action == "prepare":
        prepare(args.plan, args.output.resolve())
        print(json.dumps(binding(args.plan)))
        return
    require(binding(args.plan)["sha256"] == args.sha256, "Prospective plan hash changed")
    output = Path(read(args.plan)["output"]).resolve()
    require(output.is_relative_to(WORK.resolve()), "Audit output escaped work")
    with state_lock(output):
        require(not output.exists(), "Preserve the original audit result")
        result = audit(args.plan)
        write_json(output, result)
    print(json.dumps(dict(status=result["status"], result=binding(output))))


if __name__ == "__main__":
    main()
