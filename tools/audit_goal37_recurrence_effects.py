"""Describe paired native choice changes by class and noise on original source_0 TRAIN."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timezone
import math
from pathlib import Path
from statistics import median
import time

from behavioral.research.recurrence_interaction_objective import (
    REVIEW_SCHEMA,
    RESULT_SCHEMA,
    bind,
    bound,
    prepare,
    read,
    require,
)
from tools.kaggle_parallel_vision import write_json


def choice_index(row, choices):
    if row["choice"] >= 0:
        return row["choice"]
    return choices if row["tie"] else choices + 1


def jsd_bits(left, right):
    return sum(
        p * math.log2(2 * p / (p + q)) / 2
        for a, b in zip(left, right)
        for p, q in ((a, b), (b, a))
        if p > 0
    )


def summarize_pairs(data, class_names):
    choices = len(class_names)
    reference = {row["index"]: row for row in data["reference"]}
    candidate = {row["index"]: row for row in data["rows"]}
    require(reference.keys() == candidate.keys() and len(candidate) == len(data["rows"])
            and len(reference) == len(data["reference"]), "Paired TRAIN coverage differs")
    groups = defaultdict(list)
    for index, new in candidate.items():
        old = reference[index]
        require(all(old[key] == new[key] for key in ("source_id", "label", "noise_level", "repeat", "slot", "native_seed")),
                "Original paired stimulus or physical stream differs")
        groups[(float(new["noise_level"]), int(new["label"]))].append((old, new))
    target = data["target"]
    require(sorted(groups) == target.groups, "Original class and noise cells differ")

    cells = []
    for group, human in zip(target.groups, target.matrix.tolist()):
        pairs = groups[group]
        require(len({new["source_id"] for _, new in pairs}) == len(pairs),
                "One source contribution per cell and actual repeat required")
        transitions = Counter((choice_index(old, choices), choice_index(new, choices)) for old, new in pairs)
        n = len(pairs)
        label = group[1]
        old_counts = [sum(v for (i, _), v in transitions.items() if i == c) for c in range(choices + 2)]
        new_counts = [sum(v for (_, j), v in transitions.items() if j == c) for c in range(choices + 2)]
        old_prob, new_prob = ([v / n for v in counts] for counts in (old_counts, new_counts))
        both_decided = [(old, new) for old, new in pairs if old["choice"] >= 0 and new["choice"] >= 0]
        same_choice = [(old, new) for old, new in both_decided if old["choice"] == new["choice"]]
        delta_time = [1000 * (new["L_s"] - old["L_s"]) for old, new in same_choice]
        cells.append(dict(noise=group[0], true_class=class_names[label], paired_images=n,
            human_choice_fractions=human, reference_choice_fractions=old_prob, candidate_choice_fractions=new_prob,
            reference_jsd=jsd_bits(human, old_prob), candidate_jsd=jsd_bits(human, new_prob),
            reference_accuracy_error=abs(old_prob[label] - human[label]),
            candidate_accuracy_error=abs(new_prob[label] - human[label]),
            choice_state_changes=sum(v for (i, j), v in transitions.items() if i != j),
            both_unique_decisions=len(both_decided), same_unique_choice=len(same_choice),
            same_choice_median_neural_latency_delta_ms=median(delta_time) if delta_time else None,
            transitions=[dict(reference=i, candidate=j, count=v) for (i, j), v in sorted(transitions.items())]))

    for arm in ("reference", "candidate"):
        for cell_field, original_field in (("jsd", "choice_jsd"), ("accuracy_error", "accuracy_mae")):
            replay = sum(cell[f"{arm}_{cell_field}"] for cell in cells) / len(cells)
            require(math.isclose(replay, data["models"][arm][original_field], rel_tol=0, abs_tol=1e-12),
                    "Independent class/noise arithmetic disagrees with the original choice objective")
    return cells


def audit(handoff, output):
    started = time.process_time()
    handoff = Path(handoff).resolve()
    output = Path(output).resolve()
    require(not output.exists(), "Preserve prior recurrence audits")
    listing = read(handoff)
    require(listing["status"] == "verified" and listing["held_human_outcomes_read"] is False,
            "Verified ownTRAIN measurements required")
    registration = bound(listing["registration"])
    protocol = bound(registration["protocol"])
    bound(listing["native_bank"])
    results = []
    for item in listing["measurements"]:
        score = bound(item["measurement"])
        review = bound(item["independent_review"])
        require(score["schema"] == RESULT_SCHEMA and review["schema"] == REVIEW_SCHEMA
                and review["status"] == "verified" and review["measurement"] == item["measurement"]
                and score["registration"] == review["registration"] == listing["registration"]
                and score["native_bank"] == review["native_bank"] == listing["native_bank"]
                and score["held_human_outcomes_read"] is review["held_human_outcomes_read"] is False,
                "Measurement, native bank and independent review must agree")
        task = score["task"]
        class_names = protocol["tasks"][task]["classes"]
        record = dict(task=task, trial=score["trial_index"], measurement=item["measurement"],
            independent_review=item["independent_review"], status=score["status"], J=score["objective"],
            response_states=[*class_names, "tie", "timeout"], cells=[])
        if score["ownTRAIN_native_paths"]:
            data = prepare(listing["registration"]["path"], listing["native_bank"]["path"], task, score["candidate"])
            record["cells"] = summarize_pairs(data, class_names)
        results.append(record)
    report = dict(schema="goal37_recurrence_paired_choice_effects_v1", status="verified_ownTRAIN_diagnostic",
        recorded_at=datetime.now(timezone.utc).isoformat(), source=bind(__file__), handoff=bind(handoff),
        prior_costs=registration["prior_costs"], results=results, held_human_outcomes_read=False,
        new_fits=0, new_native_paths=0, actual_process_seconds=time.process_time() - started)
    write_json(output, report)
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.handoff, args.output)
    for point in report["results"]:
        print(point["task"], point["trial"], point["status"],
              "paired images", sum(c["paired_images"] for c in point["cells"]),
              "changed choice states", sum(c["choice_state_changes"] for c in point["cells"]))
