"""Descriptive fixed-policy choice audit; no fitting, policy search or simulation.

The trained modal locks are compared to historical repeat 0 and all ten repeats
on exactly the same noisy stimulus identities and the same twenty people.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(row):
    return str(row["source_id"]), float(row["noise_level"])


def jsd_bits(p, q):
    if len(p) != len(q) or any(x < 0 for x in (*p, *q)):
        raise ValueError("Incompatible response probabilities")
    if not math.isclose(sum(p), 1.0) or not math.isclose(sum(q), 1.0):
        raise ValueError("Response probabilities must sum to one")
    return sum(.5 * x * math.log2(x / ((x + y) / 2)) if x else 0
               for x, y in zip(p, q)) + sum(
        .5 * y * math.log2(y / ((x + y) / 2)) if y else 0
        for x, y in zip(p, q))


def summarize(rows, k, *, human=False):
    """Balance conditions, subjects, source images and within-image repetitions."""
    from behavioral.pilot.observation import balanced_weights, choice_matrix
    weights = balanced_weights(rows, human)
    groups, matrix = choice_matrix(rows, k, human, weights)
    byclass, bynoise, cells = {}, {}, []
    choice_field, label_field = ("choice_vision", "true_label_vision") if human else ("choice", "label")
    matrix = matrix.tolist()
    for (noise, label), frequencies in zip(groups, matrix):
        cells.append(dict(noise_level=noise, true_class=label,
                          response_frequencies=frequencies, accuracy=frequencies[label]))
    for label in range(k):
        selected = [cell for cell in cells if cell["true_class"] == label]
        frequency = [sum(cell["response_frequencies"][j] for cell in selected) / len(selected)
                     for j in range(k + 2)]
        byclass[str(label)] = dict(accuracy=frequency[label], response_frequencies=frequency)
    for noise in sorted({cell["noise_level"] for cell in cells}):
        selected = [cell for cell in cells if cell["noise_level"] == noise]
        bynoise[str(noise)] = dict(
            accuracy=sum(cell["accuracy"] for cell in selected) / len(selected),
            response_frequencies=[sum(cell["response_frequencies"][j] for cell in selected) / len(selected)
                                  for j in range(k + 2)])
    response = [sum(cell["response_frequencies"][j] for cell in cells) / len(cells)
                for j in range(k + 2)]
    accuracy = sum(float(w) for row, w in zip(rows, weights)
                   if int(row[choice_field]) == int(row[label_field]))
    return dict(rows=len(rows), distinct_stimuli=len({key(row) for row in rows}),
                accuracy=accuracy, response_frequencies=response,
                unique_fraction=sum(response[:k]), tie_fraction=response[k], timeout_fraction=response[k + 1],
                confusion_row_normalized=[byclass[str(label)]["response_frequencies"] for label in range(k)],
                by_class=byclass, by_noise=bynoise, class_noise=cells,
                condition_order=[[noise, label] for noise, label in groups])


def compare(human, model, k):
    if human["condition_order"] != model["condition_order"]:
        raise ValueError("Class/noise cells differ")
    losses = [jsd_bits(h["response_frequencies"], m["response_frequencies"])
              for h, m in zip(human["class_noise"], model["class_noise"])]
    residual = [m - h for h, m in zip(human["response_frequencies"], model["response_frequencies"])]
    return dict(raw_choice_jsd_bits=sum(losses) / len(losses),
                choice_jsd_by_class_noise=losses,
                pooled_accuracy_difference=model["accuracy"] - human["accuracy"],
                accuracy_mae_class_noise=sum(abs(m["accuracy"] - h["accuracy"])
                                            for h, m in zip(human["class_noise"], model["class_noise"])) / len(losses),
                response_frequency_residual_model_minus_human=residual,
                total_variation_pooled_response=.5 * sum(abs(x) for x in residual),
                excessive_class_response={str(i): residual[i] for i in range(k)})


def require_alignment(human, native, k, repeats):
    expected = {key(row) for row in native}
    if len(expected) != 50 * k or any(noise <= 0 for _, noise in expected):
        raise ValueError("Locked native coverage must be exactly ten sources/class times five noises")
    subjects = {r["subject_id"] for r in human}
    actual = [(r["subject_id"], *key(r)) for r in human]
    if len(subjects) != 20 or len(actual) != 20 * len(expected) or len(set(actual)) != len(actual):
        raise ValueError("Exactly the same twenty people need one valid outcome per stimulus")
    if set(actual) != {(s, *stim) for s in subjects for stim in expected}:
        raise ValueError("Human and native stimuli differ")
    labels = {key(r): int(r["true_label_vision"]) for r in human}
    if any(labels[key(r)] != int(r["label"]) for r in native):
        raise ValueError("Vision/human class ordering differs")
    from collections import Counter
    if set(Counter(key(r) for r in native).values()) != {repeats}:
        raise ValueError("Unequal native repetition counts")


def load_locked(lock_path, human_root):
    lock = read(lock_path)
    bank = read(lock["bank"])
    if sha(lock["bank"]) != lock["bank_sha256"]:
        raise ValueError("Locked bank hash changed")
    if bank["views"][lock["view"]] != lock["view_spec"]:
        raise ValueError("Locked view specification changed")
    if lock["snn_case"] != "trained" or lock["view_spec"]["snn_case"] != "trained":
        raise ValueError("Expected the fixed current trained modal control")
    if bank["schema"] == "control_qualified_intrinsic_image_human_bank_v1":
        from tools.control_image_human_bank_data import load_bank
    elif bank["schema"] == "matched_frozen_SNN_Wang_human_bank_v1":
        from tools.frozen_case_human_bank_data import load_bank
    else:
        raise ValueError("Unsupported bank schema; no unvalidated fallback")
    _, _, natives, _, coverage = load_bank(lock["bank"], human_root)
    rows = natives[lock["view"]]
    # Drop unrelated views immediately; they are never scored or selected here.
    del natives
    gc.collect()
    return lock, rows, coverage


def audit_task(task, audit, human_root, trials):
    start = time.monotonic()
    k = int(task[0])
    bound = audit["current_trained_controls"][task]["control"]
    if sha(bound["path"]) != bound["sha256"]:
        raise ValueError("Audit-bound modal lock changed")
    print(f"AUDIT {task}: validating fixed locked native bank", flush=True)
    lock, trained, coverage = load_locked(bound["path"], human_root)
    identities = {key(row) for row in trained}
    human = [r for r in trials if r["task"] == task and key(r) in identities
             and str(r["valid_choice"]).lower() == "true"]
    for row in human:
        row["noise_level"] = float(row["noise_level"])
        row["choice_vision"] = int(row["choice_vision"])
        row["true_label_vision"] = int(row["true_label_vision"])
    historical_binding = audit["historical_full_R10"][task]["endpoint"]
    if sha(historical_binding["path"]) != historical_binding["sha256"]:
        raise ValueError("Historical R10 endpoint hash changed")
    with Path(historical_binding["path"]).open(encoding="utf-8") as stream:
        historical = [row for line in stream if (row := json.loads(line)) and key(row) in identities
                      and row["split"] == "test_noisy"]
    repeat0 = [row for row in historical if int(row["repeat"]) == 0]
    for rows, repeats in ((trained, 1), (repeat0, 1), (historical, 10)):
        require_alignment(human, rows, k, repeats)
    if set(int(r["repeat"]) for r in historical) != set(range(10)):
        raise ValueError("Historical repeats0..9 required")
    h = summarize(human, k, human=True)
    summaries = {name: summarize(rows, k) for name, rows in (
        ("current_locked_trained_R1", trained), ("historical_repeat0_R1", repeat0),
        ("historical_full_R10_on_same_images", historical))}
    comparisons = {name: compare(h, summary, k) for name, summary in summaries.items()}
    scores = {name: val["raw_choice_jsd_bits"] for name, val in comparisons.items()}
    trained_jsd = scores["current_locked_trained_R1"]
    old0 = scores["historical_repeat0_R1"]
    old10 = scores["historical_full_R10_on_same_images"]
    print(f"AUDIT {task}: fixedtrained JSD={trained_jsd:.6f}; oldR1={old0:.6f}; oldR10={old10:.6f}", flush=True)
    return dict(status="verified_descriptive_not_fit", task=task, elapsed_seconds=time.monotonic()-start,
                classes=lock["snn_case_identity"]["classes"], response_columns=lock["snn_case_identity"]["classes"]+["tie", "no_decision"],
                lock=bound, locked_view_index=lock["view"], locked_view=lock["view_spec"],
                selected_id=lock["selected_id"], bank=dict(path=lock["bank"], sha256=lock["bank_sha256"]),
                current_snn_case_identity=lock["snn_case_identity"],
                historical_endpoint=historical_binding,
                source_ids=sorted({s for s, _ in identities}),
                subject_ids=sorted({r["subject_id"] for r in human}),
                historical_first_repeat_id=0, historical_repeat_ids=list(range(10)),
                human=h, model_summaries=summaries, versus_same_humans=comparisons,
                trained_minus_historical_R1_jsd=trained_jsd-old0,
                trained_minus_historical_R10_jsd=trained_jsd-old10,
                limitations=["Adaptive previously used subset; not full540/720 current-trained validation.",
                    "Locked trained R1 has noisier probabilities than historicalR10. Repeat0 comparison equalizes counts, not random seeds or policies.",
                    "Different SNN, mapping, gain and readout identities; this is a whole locked-model comparison, not an isolated SNN training effect.",
                    "No observation-layer fitting, confidence calibration, time fitting, policy search, new neural simulation or GPU use."],
                loader_coverage=coverage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--human-root", type=Path, required=True)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    audit = read(args.audit)
    with args.trials.open(encoding="utf-8", newline="") as stream:
        trials = list(csv.DictReader(stream))
    result = dict(schema="fixed_locked_same_stimulus_choice_audit_v1", operations="Read-only diagnostic; no fit/search/GPU",
                  definition="RawJSD in bits (not square-root distance), mean across class×noise; equal subject/source/repeat weights.",
                  audit=dict(path=str(args.audit.resolve()), sha256=sha(args.audit)),
                  trials=dict(path=str(args.trials.resolve()), sha256=sha(args.trials)),
                  code_sha256=sha(__file__), tasks={})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for task in ("3class", "4class"):
        try:
            result["tasks"][task] = audit_task(task, audit, args.human_root, trials)
        except Exception as exc:
            result["tasks"][task] = dict(status="failed_validation_no_unchecked_fallback", error=repr(exc))
        result["elapsed_seconds"] = time.monotonic()-start
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(str(args.output), flush=True)


if __name__ == "__main__":
    main()
