"""Recount original TRAIN choices and independently bound gain-mixture benefit."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "research/LOG_GAIN_CONFIRMATION_RESULT_20261104_v30.json"
GAINS = {"reference": 16, "low": 8, "constant_mean": 20, "high": 32}
HEAD = "80dac5c591ea3201765031cd3f090da826952cc6c764b9999ab938924a483405"
PAIRED = ("source_id", "label", "noise_level", "expected_slot", "native_seed",
          "readout_rule", "readout_gate_fraction", "readout_dwell_ms",
          "threshold_hz", "readout_margin_hz")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bind(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha(path)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def checked(ref):
    require(bind(ref["path"]) == ref, "Bound archive file changed")
    return Path(ref["path"])


def archive_inputs():
    independent = read(checked(read(ARCHIVE)["independent_choice_review"]))
    union = read(checked(independent["native_union"]))
    policy = read(checked(independent["policy"]))
    design = read(checked(union["design"]))
    require(independent["status"] == union["status"] == "verified"
            and independent["selected_by_ownTRAIN"] == "reference"
            and independent["held_human_outcomes_read"] is False
            and policy["source0_TRAIN_only"] and policy["scopes"] == ["full_420", "complement_270"]
            and policy["nonworse_tolerance"] == 1e-12
            and policy["required_choice_loss_improvement"] == .05
            and "max_response_bias" in policy["choice_guards"], "Original review or gate changed")
    protocol = read(checked(policy["protocol"]))
    fold = next(fold for fold in protocol["tasks"]["3class"]["folds"]["source"] if fold["fold"] == 0)
    allowed = set(fold["train_ids"])
    require(len(allowed) == 84 and fold["train_rows"] == 8400, "Original TRAIN support changed")
    arms = {}
    for name, gain in GAINS.items():
        selected = {}
        with checked(union["endpoints"][name]).open(encoding="utf-8-sig") as stream:
            for line in stream:
                row = json.loads(line)
                key = row["index"], row["repeat"]
                setting = row["setting"]
                require(row["task"] == "3class" and row["source_id"] in allowed and key not in selected
                        and setting["gain"] == gain and setting["mapping_sha256"] == HEAD,
                        "Wrong arm identity, duplicate endpoint or out-of-TRAIN stimulus")
                selected[key] = row
        require(len(selected) == 1260, "Archived arm lost paths")
        arms[name] = selected
    reference = arms["reference"]
    for arm in arms.values():
        require(arm.keys() == reference.keys() and all(
            all(row[field] == reference[key][field] for field in PAIRED) for key, row in arm.items()
        ), "Unpaired native stream")
    new = set(design["new_component_image_indices"])
    complement = {row["source_id"] for row in reference.values() if row["index"] in new}
    require(len(complement) == 54 and len(new) == 270 and all(
        (row["index"] in new) == (row["source_id"] in complement) for row in reference.values()
    ), "Complement must contain whole original sources")
    raw = Path(protocol["dataset"]["trials_path"])
    require(sha(raw) == protocol["dataset"]["trials_sha256"], "Original dataset changed")
    with raw.open(encoding="utf-8-sig", newline="") as stream:
        own_train = []
        for row in csv.DictReader(stream):
            if row["task"] != "3class" or row["source_id"] not in allowed:
                continue
            require(row["valid_choice"] == "True", "Original human TRAIN choice support changed")
            own_train.append((row["source_id"], float(row["noise_level"]),
                              int(row["true_label_vision"]), int(row["choice_vision"])))
    return arms, own_train, allowed, complement, fold["human_human_margins"], independent["native_union"]


def counts_and_probabilities(rows, expected_total):
    rows = list(rows)
    counts = Counter((noise, label, choice) for noise, label, choice in rows)
    groups = Counter((noise, label) for noise, label, _ in rows)
    require(len(rows) == expected_total and len(groups) == 15
            and set(groups.values()) == {expected_total // 15}, "Original balanced cell sizes changed")
    totals = [sum(counts[noise, label, choice] for noise, label in groups) for choice in range(5)]
    probabilities = {g: tuple(counts[*g, choice] / n for choice in range(5)) for g, n in groups.items()}
    return totals, probabilities


def entropy(probabilities):
    return -sum(p * math.log2(p) for p in probabilities if p)


def choice_loss(human, native, margins):
    require(set(human) == set(native), "Human and model cell membership differ")
    jsd = accuracy = 0.
    for group, h in human.items():
        p = native[group]
        jsd += entropy([(a + b) / 2 for a, b in zip(h, p, strict=True)]) - (entropy(h) + entropy(p)) / 2
        accuracy += abs(h[group[1]] - p[group[1]])
    return (jsd / margins["choice_jsd"] + accuracy / margins["accuracy"]) / (2 * len(human))


def recount(saved):
    arms, own_train, allowed, complement, margins, union = archive_inputs()
    scopes = {}
    for name, support, n in (("full_420", allowed, 1260), ("complement_270", complement, 810)):
        m = n // 3 * 20
        hcount, human = counts_and_probabilities(
            ((noise, label, choice) for source, noise, label, choice in own_train if source in support), m)
        cells = sorted(human)
        target = saved[name]
        require(len(target["human"]) == 15 and all(
            math.isclose(actual, expected, rel_tol=0., abs_tol=1e-12)
            for group, reported in zip(cells, target["human"], strict=True)
            for actual, expected in zip(human[group], reported, strict=True)
        ), "Archived human marginals differ from independent recount")
        counts = {}
        for arm, paths, reported in zip(arms, arms.values(), target["components"], strict=True):
            native_count, probabilities = counts_and_probabilities(
                ((row["noise_level"], row["label"], 4 if row["timeout"] else 3 if row["tie"] else row["choice"])
                 for row in paths.values() if row["source_id"] in support), n)
            require(len(reported) == 15 and all(
                math.isclose(actual, expected, rel_tol=0., abs_tol=1e-12)
                for group, cell in zip(cells, reported, strict=True)
                for actual, expected in zip(probabilities[group], cell, strict=True)
            ), "Archived native marginals differ from independent recount")
            counts[arm] = native_count
            if arm == "reference":
                baseline_loss = choice_loss(human, probabilities, margins)
        reference = counts["reference"]
        signed = [Fraction(reference[i], n) - Fraction(hcount[i], m) for i in range(3)]
        column, direction = (2, 1) if name == "full_420" else (1, -1)
        require(direction * signed[column] == max(map(abs, signed)), "Limiting bias class changed")
        coefficients = [direction * (counts[arm][column] - reference[column])
                        for arm in ("low", "constant_mean", "high")]
        scopes[name] = {"limiting_choice_column": column, "signed_bias": str(signed[column]),
                        "native_paths_per_arm": n, "human_rows": m, "coefficients": coefficients,
                        "reference_choice_loss": baseline_loss}
    return scopes, margins, union


def bound_improvement(scopes, margins):
    full, comp = scopes["full_420"], scopes["complement_270"]
    a, b, c = full["coefficients"]
    d, e, f = comp["coefficients"]
    require(c > 0 and f == -1 and b > 0 and a < 0, "Cannot apply archived elimination")
    # Eliminate the high-arm mass from full + c * complement.
    low, constant = a + c * d, b + c * e
    require(low > 0 and constant > 0 and b >= c, "No valid positive bias certificate")
    eps = Fraction(1, 10**12)
    low_limit = (full["native_paths_per_arm"] + c * comp["native_paths_per_arm"]) * eps / low
    mass_limit = (1 - Fraction(a, c)) * low_limit + Fraction(full["native_paths_per_arm"], c) * eps
    # Continuity of entropy on 5 categories: |H(p)-H(q)| <= h2(TV) + 2 TV.
    # Apply to both the model distribution and its midpoint with the human distribution.
    mass = math.nextafter(float(mass_limit), math.inf)
    def continuity(tv):
        return -tv * math.log2(tv) - (1 - tv) * math.log1p(-tv) / math.log(2) + 2 * tv
    jsd_bound = continuity(mass / 2) + continuity(mass) / 2
    absolute = (jsd_bound / margins["choice_jsd"] + mass / margins["accuracy"]) / 2
    relative = {key: absolute / row["reference_choice_loss"] for key, row in scopes.items()}
    require(max(relative.values()) < .05, "The continuity bound does not rule out the gain gate")
    return {"eliminated_integer_coefficients": [low, constant], "nonreference_mass_bound": float(mass_limit),
            "nonreference_mass_bound_exact": str(mass_limit), "JSD_improvement_bound_bits": jsd_bound,
            "absolute_choice_loss_improvement_bound": absolute, "relative_choice_loss_improvement_bounds": relative}


def replay_saved_dual(certificate, plan):
    a, b = certificate["A"], certificate["b"]
    y, nu = certificate["inequality_dual"], certificate["equality_dual"]
    objective, equality = certificate["objective"], certificate["equality"]
    allowance = plan["certificate_numerical_allowance"]
    require(len(a) == len(b) == len(y) and len(objective) == len(equality)
            and all(len(row) == len(objective) for row in a) and all(x <= 0 for x in y)
            and certificate["variable_bounds"] == [0., 1.]
            and certificate["numerical_allowance"] == allowance,
            "Stored LP certificate dimensions or dual signs differ")
    residuals = [math.fsum((obj, -eq * nu, *(-row[col] * value for row, value in zip(a, y, strict=True))))
                 for col, (obj, eq) in enumerate(zip(objective, equality, strict=True))]
    return math.fsum((nu, -allowance, *(rhs * value for rhs, value in zip(b, y, strict=True)),
                      *(min(r, 0.) for r in residuals)))


def review(report_path, plan_sha):
    start = time.process_time()
    report = read(report_path)
    plan_path = checked(report["plan"])
    require(sha(plan_path) == plan_sha, "Wrong prospective plan")
    plan = read(plan_path)
    require(report["schema"] == "goal37_k3_archived_gain_hull_result_v1"
            and plan["schema"] == "goal37_k3_archived_gain_hull_v1"
            and plan["status"] == "registered_before_new_hull_score"
            and plan["original_guard_tolerance"] == 1e-12 and plan["original_gain_threshold"] == .05
            and checked(plan["historical_result"]) == ARCHIVE
            and plan["arms"] == report["arms"] == list(GAINS)
            and report["scopes"] == ["full_420", "complement_270"]
            and not report["outer_held_outcomes_scored"] and report["new_native_paths"] == 0
            and not report["human_fit_accepted"] and not report["goal_complete"], "Unexpected hull or decision scope")
    checked(plan["source"])
    history = read(ARCHIVE)
    require(history["independent_choice_review"] == plan["historical_review"],
            "Plan bound a different historical review")
    scopes, margins, union = recount(report["target_and_native_marginals"])
    require(plan["union"] == union and report["protocol"] == read(
        checked(read(checked(plan["historical_review"]))["policy"]))["protocol"],
        "Plan, report and archived trial protocol differ")
    require(scopes["full_420"]["coefficients"] == [-7, 13, 9]
            and scopes["complement_270"]["coefficients"] == [40, 2, -1],
            "Independent exact choice-count coefficients differ")
    algebra = bound_improvement(scopes, margins)
    dual = replay_saved_dual(report["last_LP_certificate"], plan)
    require(math.isclose(dual, report["certified_lower_ratio"], rel_tol=0., abs_tol=1e-12)
            and dual > .95 and report["excludes_original_gain_threshold"]
            and not report["observed_feasible_marginal_at_threshold"]
            and report["best_feasible_ratio"] == 1.
            and report["best_feasible_weights"] == {name: float(name == "reference") for name in GAINS},
            "Stored and independent exclusion or unchanged reference disagree")
    return dict(schema="goal37_k3_archived_gain_hull_independent_review_v1", status="verified",
                recorded_at=datetime.now(timezone.utc).isoformat(), report=bind(report_path), plan=bind(plan_path),
                reviewer=bind(__file__), historical_head_sha256=HEAD, scopes=scopes,
                matched_component_marginals=8, human_marginals=2, checked_full_native_paths=5040,
                reference_replay_scopes=2, independent_bias_and_continuity_bound=algebra,
                recomputed_stored_dual_ratio=dual, original_gain_threshold_excluded=True,
                prior_independent_raw_count_replay_CPU_seconds=.5625,
                independent_terminal_CPU_seconds=time.process_time() - start,
                outer_held_outcomes_scored=False, numerical_fits=0, new_native_paths=0,
                human_fit_accepted=False, goal_complete=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve the previous independent proof")
    result = review(args.report, args.plan_sha256)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: result[key] for key in ("status", "original_gain_threshold_excluded",
                                                  "recomputed_stored_dual_ratio")}))


if __name__ == "__main__":
    main()
