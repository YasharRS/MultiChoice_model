"""Describe neural repeat variability on the two registered Goal 36 TRAIN supports."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

REFERENCES = {"3class": "K3 neutral center", "4class": "K4 unchanged visual reference"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def binding(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        return {"path": str(path), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def checked(spec):
    if binding(spec["path"]) != spec:
        raise ValueError("The registered artifact changed")
    return Path(spec["path"])


def row_key(row):
    return float(row["noise_level"]), row["label"]


def repeated_choices(path, task, samples, repeats):
    choices = {repeat: {} for repeat in repeats}
    physical_paths = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            index = row["index"]
            if index not in samples:
                continue
            repeat = row["repeat"]
            physical = row["physical_native_path"]
            identity = tuple(physical[key] for key in ("ref", "version", "batch", "slot", "seed"))
            if (repeat not in choices or index in choices[repeat] or identity in physical_paths
                    or row["task"] != task or row["source_id"] != samples[index]["source_id"]
                    or row_key(row) != row_key(samples[index])
                    or row["slot"] != physical["slot"] or row["native_seed"] != physical["seed"]
                    or physical["version"] != 1 or row["expected_slot"] != row["slot"]):
                raise ValueError("Archive contains a foreign or duplicate neural repeat")
            k = int(task[0])
            response = row["choice"]
            if response == -1 and row["tie"] != row["timeout"]:
                response = k if row["tie"] else k + 1
            elif not (0 <= response < k and not row["tie"] and not row["timeout"]):
                raise ValueError("Each path needs its actual choice, tie or omission")
            choices[repeat][index] = (response, row["slot"], row["native_seed"])
            physical_paths.add(identity)
    for repeat, values in choices.items():
        if set(values) != set(samples):
            raise ValueError("A repeated reference is missing pilot stimuli")
        for index, (_, slot, seed) in values.items():
            _, original_slot, original_seed = choices[0][index]
            if slot != (original_slot + repeat) % 20 or seed != original_seed:
                raise ValueError("Repeated reference lost original rotated random streams")
    return choices


def matrix(choices, samples, groups, k):
    counts = {group: Counter() for group in groups}
    for index, (response, _, _) in choices.items():
        counts[row_key(samples[index])][response] += 1
    if {sum(count.values()) for count in counts.values()} != {10}:
        raise ValueError("Expected exactly ten distinct stimuli per noise and class cell")
    return [[counts[group][label] / 10 for label in range(k + 2)] for group in groups]


def metrics(human, native, groups, k):
    def js(p, q):
        midpoint = [(a + b) / 2 for a, b in zip(p, q)]
        return .5 * sum(x * math.log2(x / m) for side in (p, q)
                        for x, m in zip(side, midpoint) if x > 0)

    return dict(
        choice_jsd=mean(js(p, q) for p, q in zip(human, native)),
        accuracy_mae=mean(abs(p[label] - q[label])
                          for (_, label), p, q in zip(groups, human, native)),
        max_response_bias=max(abs(mean(q[label] - p[label] for p, q in zip(human, native)))
                              for label in range(k)),
        tie_fraction=mean(row[k] for row in native),
        timeout_fraction=mean(row[k + 1] for row in native),
    )


def summarize(series):
    return dict(mean=mean(series), min=min(series), max=max(series), repeat_sd=stdev(series))


def audit(execution, output):
    registration = read(execution)["cached_choice_screen"]
    parity = read(checked(registration["outcome_free_parity"]))
    baseline = read(checked(registration["report"]))
    if (parity["human_data_files_read"] or baseline["held_human_outcomes_read"]
            or baseline["context"] != "source_0" or baseline["native_bank"] is not None):
        raise ValueError("Original archived TRAIN control evidence required")
    jobs = read(checked(parity["joint_jobs_manifest"]))["jobs"]
    controls = {control["role"]: control for control in parity["controls"]}
    result = dict(schema="goal36_archived_reference_repeat_variability_v1",
                  execution=binding(execution), parity=registration["outcome_free_parity"],
                  baseline=registration["report"], analysis_source=binding(__file__),
                  scope="original source_0 TRAIN pilot images and saved human class/noise aggregates",
                  no_human_trial_files_read=True, new_neural_paths=0, new_observer_fits=0,
                  changes_registered_candidate_gate=False, estimates_candidate_sem=False, tasks={})
    for task, role in REFERENCES.items():
        k = int(task[0])
        control, screen = controls[role], baseline["tasks"][task]
        job = next(job for job in jobs if job["tasks"] == [task])
        samples = {row["index"]: row for row in job["column_joint_spec"]["pilot_selection"]["rows"]}
        repeats = control["repeats"]
        groups = [tuple(group) for group in screen["groups"]]
        human = screen["human_response_matrix"]
        choices = repeated_choices(checked(control["archived_endpoint"]), task, samples, repeats)
        matrices = [matrix(choices[repeat], samples, groups, k) for repeat in repeats]
        measured = [metrics(human, values, groups, k) for values in matrices]
        if any(not math.isclose(measured[0][key], value, rel_tol=0, abs_tol=1e-12)
               for key, value in screen["reference"]["metrics"].items()):
            raise ValueError("Independent repeat-zero choice metrics differ")
        highest_noise = max(noise for noise, _ in groups)
        result["tasks"][task] = dict(
            images=len(samples), observed_native_repeats=len(repeats), archived_paths=len(samples) * len(repeats),
            original_repeat_zero_replayed=True, metrics_by_repeat=measured,
            repeat_summary={key: summarize([row[key] for row in measured]) for key in measured[0]},
            highest_noise_cells=[
                dict(noise=noise, true_class=label, human=human[i], repeat_zero=matrices[0][i],
                     response_distribution=[summarize([values[i][c] for values in matrices])
                                            for c in range(k + 2)])
                for i, (noise, label) in enumerate(groups) if noise == highest_noise
            ],
        )
    with Path(output).open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.execution, args.output)
    print(json.dumps({task: {"paths": row["archived_paths"], "repeat_summary": row["repeat_summary"]}
                      for task, row in report["tasks"].items()}))
