"""Reproduce the four-choice display timing sensitivity analysis.

Reads private inputs locally and prints aggregate JSON only.
The onset-to-blank interval measures software timing.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_logged_trials(data, sidecar):
    path = data / "behavioral_4class_DT3_C1.csv"
    # The file hash binds the timing arrays to the exact CSV order.
    with np.load(sidecar, allow_pickle=False) as archive:
        if archive["screened_sha256"].item() != digest(path):
            raise ValueError("The timing sidecar and screened table do not match.")
        durations = archive["duration_ms"]
        expected = archive["expected_ms"]
        flags = archive["missed"]
    assert durations.shape == expected.shape == flags.shape == (60, 240)
    assert flags.dtype == np.bool_
    valid = np.isfinite(durations)
    assert np.array_equal(valid, np.isfinite(expected))
    assert np.all(np.isnan(durations[~valid])) and np.all(np.isnan(expected[~valid]))
    assert not flags[~valid].any()
    assert np.all((expected[valid] > 13.3) & (expected[valid] < 13.4))
    assert np.all(durations[valid] > 0)
    assert sorted(valid.sum(axis=1)) == [0] * 6 + [240] * 54
    all_ms = durations[valid]
    original_flags = int(flags.sum())
    assert len(all_ms) == 12960 and original_flags == 908

    # Blocks occur in first-appearance order in the original screened CSV.
    # Within each block retain the original one-based trial indices.
    blocks = defaultdict(list)
    for row in read_csv(path):
        blocks[row["source_file"]].append(row)
    assert len(blocks) == 60
    block_counts = Counter()
    rows = []
    for i, trials in enumerate(blocks.values()):
        indices = [int(x["trial_in_block"]) - 1 for x in trials]
        assert len(set(indices)) == len(trials) and 0 <= min(indices) <= max(indices) < 240
        subjects = {x["subject_id"] for x in trials}
        assert len(subjects) == 1
        subject = subjects.pop()
        logged = valid[i, 0]
        block_counts[subject] += int(logged)
        for x, ix in zip(trials, indices):
            assert x["valid_DT"] == x["valid_choice"] == "True"
            rows.append(dict(
                person=subject,
                cell=(x["class_name"], round(100 * float(x["noise_level"]))),
                accuracy=100 * int(x["correct"] == "True"),
                D=1000 * float(x["decision_time_s"]),
                C=float(x["confidence_0_100"]) if x["valid_C"] == "True" else None,
                ratio=float(durations[i, ix] / expected[i, ix]) if logged else None,
                missed=bool(flags[i, ix]) if logged else None,
            ))
    assert sorted(block_counts.values()) == [0] * 2 + [3] * 18 and len(rows) == 14324
    return rows, dict(original_logged=len(all_ms), original_flags=original_flags,
                      blocks_with_logs=54, blocks_total=60, original_min_ms=float(all_ms.min()),
                      original_median_ms=float(np.median(all_ms)), original_max_ms=float(all_ms.max()))


def summarize(rows, confidence_support=None, reference_weights=None):
    # Accuracy and D pool trials. C first averages within participant and cell.
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["cell"]].append(r)
    out = {}
    valid = 0
    for key, records in grouped.items():
        people = defaultdict(list)
        for x in records:
            if x["C"] is None:
                continue
            if confidence_support is None or (x["person"], key) in confidence_support:
                people[x["person"]].append(x["C"])
                valid += 1
        assert people
        if reference_weights is None:
            ac, dt = mean(r["accuracy"] for r in records), mean(r["D"] for r in records)
        else:
            # Retain the same within-cell participant shares as in the logged cohort.
            # This requires each person to have data left in each condition.
            counts = Counter(r["person"] for r in records)
            assert set(counts) == {person for person, cell in reference_weights if cell == key}
            weight = [reference_weights[r["person"], key] / counts[r["person"]] for r in records]
            ac, dt = np.average([[r["accuracy"], r["D"]] for r in records], axis=0, weights=weight)
        out[key] = np.array([ac, dt, mean(mean(v) for v in people.values())])
    assert len(out) == 20
    return out, valid


def report(data, paper_data, sidecar):
    rows, metadata = read_logged_trials(data, sidecar)
    paper = read_csv(paper_data / "by_condition.csv")

    def series(who):
        return {(r["category"], int(r["noise_pct"])): np.array([float(r[k]) for k in ("accuracy_pct", "D_ms", "C")])
                for r in paper if r["k"] == "4" and r["model"] == who}

    human, wang = series("Human"), series("Wang")
    initial, n_c = summarize(rows)
    assert n_c == 11117 and set(initial) == set(human) == set(wang)
    for key in human:
        np.testing.assert_allclose(initial[key], human[key], atol=1e-9, rtol=0)

    def scores(group, support, weights=None):
        observed, nc = summarize(group, support, weights)
        values = np.stack([observed[k] for k in sorted(wang)])
        w = np.stack([wang[k] for k in sorted(wang)])
        return dict(n_DT3=len(group), n_C1=nc, participants=len({r["person"] for r in group}),
                    human_mean=values.mean(0).tolist(), fixed_Wang_MAE=np.abs(w-values).mean(0).tolist())

    logged = [r for r in rows if r["ratio"] is not None]
    assert len(logged) == 12896

    def pairs(group):
        return {(r["person"], r["cell"]) for r in group if r["C"] is not None}

    assert len(pairs(logged)) == 360
    weights = Counter((r["person"], r["cell"]) for r in logged)
    assert len(weights) == 360
    np.testing.assert_allclose(scores(logged, None, weights)["fixed_Wang_MAE"],
                               scores(logged, None)["fixed_Wang_MAE"], atol=1e-9, rtol=0)
    checks = {}
    for label, keep in [
        ("0.50_to_1.50_frames", lambda r: 0.50 <= r["ratio"] <= 1.50),
        ("0.75_to_1.25_frames", lambda r: 0.75 <= r["ratio"] <= 1.25),
        ("no_positive_image_flip_flag", lambda r: not r["missed"]),
    ]:
        restricted = [r for r in logged if keep(r)]
        common = pairs(logged) & pairs(restricted)
        before, after = scores(logged, common), scores(restricted, common)
        adjusted = scores(restricted, common, weights)
        checks[label] = dict(removed=len(logged)-len(restricted), common_C_person_cells=len(common),
                             reference=before, restricted=after,
                             restricted_with_original_person_shares_AD=adjusted,
                             MAE_change_holding_person_shares=(np.array(adjusted["fixed_Wang_MAE"])-before["fixed_Wang_MAE"]).tolist(),
                             MAE_change=(np.array(after["fixed_Wang_MAE"])-before["fixed_Wang_MAE"]).tolist())
    metadata.update(screened_with_timing=len(logged), screened_missing_timing=len(rows)-len(logged),
                    screened_flip_flags=sum(r["missed"] for r in logged),
                    screened_below_075=sum(r["ratio"] < .75 for r in logged),
                    screened_above_125=sum(r["ratio"] > 1.25 for r in logged))
    return dict(scope="Exploratory 4AFC timing sensitivity, fixed Wang cell predictions and original DT3/C1",
                units=["accuracy percentage points", "cursor departure ms", "confidence points"],
                duration="Logged image onset to blank onset, divided by each block's expected one-frame duration",
                analysis="Same 18 people with logs. For confidence, use participant-cell pairs present on both sides. "
                         "The additional standardized analysis weights retained person-level accuracy and D means "
                         "by each person's pre-exclusion number of responses in the same condition. "
                         "The missed-flip analysis is a separate check. Thresholds were chosen post hoc.",
                records=metadata, full_cohort=scores(rows, None), logged_cohort=scores(logged, None), checks=checks)


def main():
    if not __debug__:
        raise SystemExit("Enable assertions for the integrity checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Restricted DT3+C1 CSV directory")
    parser.add_argument("--paper-data", type=Path, required=True, help="Directory with by_condition.csv")
    parser.add_argument("--timing", type=Path, required=True, help="Restricted display timing NPZ")
    args = parser.parse_args()
    result = report(args.data, args.paper_data, args.timing)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
