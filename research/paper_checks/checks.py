"""Reproduce descriptive fit, timing and confidence checks from archived outputs.

Reads restricted human records locally and prints aggregate JSON only.
No parameters are fitted or simulated.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.stats import spearmanr


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def error(left, right):
    return np.mean(np.abs(np.array(left) - np.array(right)), axis=0).tolist()


def confidence(rows, use_c1):
    # Human confidence targets give equal weight to participant means.
    people = defaultdict(list)
    for row in rows:
        if not use_c1 or row["valid_C"] == "True":
            people[row["subject_id"]].append(float(row["confidence_0_100"]))
    return mean(mean(a) for a in people.values())


def targets(rows):
    return [100 * mean(int(r["correct"] == "True") for r in rows),
            1000 * mean(float(r["decision_time_s"]) for r in rows),
            confidence(rows, True)]


def review(k, data, paper_data, r10):
    rows = read_csv(data / f"behavioral_{k}class_DT3_C1.csv")
    assert len(rows) == {3: 10785, 4: 14324}[k]
    cells = defaultdict(list)
    for r in rows:
        assert r["valid_DT"] == r["valid_choice"] == r["raw_valid_C"] == "True"
        cells[(r["class_name"], round(float(r["noise_level"]) * 100))].append(r)
    assert len(cells) == 5 * k
    paper = read_csv(paper_data / "by_condition.csv")

    def published(who):
        table = {(r["category"], int(r["noise_pct"])): r for r in paper
                 if int(r["k"]) == k and r["model"] == who}
        return [[float(table[key][m]) for m in ("accuracy_pct", "D_ms", "C")] for key in cells]

    y = [targets(v) for v in cells.values()]
    np.testing.assert_allclose(y, published("Human"), atol=1e-9, rtol=0)
    wang = published("Wang")
    out = {"n": len(rows), "Wang_MAE_pp_ms_points": error(wang, y),
           "accumulator_MAE_pp_ms_points": error(published("Accumulator"), y)}
    # The same masks, images, Wang means and offsets are held fixed throughout.
    if k == 3:
        flagged = [v for v in rows if v["metadata_source_conflict"] == "True"]
        assert len(flagged) == 540 and len({v["subject_id"] for v in flagged}) == 1
        alt = [targets([v for v in group if v["metadata_source_conflict"] == "False"])
               for group in cells.values()]
        out["Wang_MAE_if_flagged_human_rows_omitted_fixed_C1"] = error(wang, alt)

    # Per-task median of the 15 or 20 human cell means, on the same fitted data.
    centers = [a[1] for a in y]
    constant = median(centers)
    out["constant_D_ms"] = constant
    out["constant_D_MAE_ms"] = mean(abs(v - constant) for v in centers)
    # Appendix B.4 and Table S1. Gate + dwell is a necessary lower bound.
    gate, dwell, last, offset = {3: (114.7, 0, 566.7, 598.1405161),
                                 4: (50, 12, 2999.9, 404.844099)}[k]
    lo, hi = gate + dwell - 50 + offset, last - 50 + offset
    d = np.array([float(r["decision_time_s"]) * 1000 for r in rows])
    out["D_bounds_ms"] = [lo, hi]
    out["human_D_below_above"] = [int((d < lo).sum()), int((d > hi).sum())]
    out["human_D_outside_pct"] = 100 * sum(out["human_D_below_above"]) / len(d)
    out["human_cell_means_outside"] = sum(not lo <= v <= hi for v in centers)
    for level in (68, 92):
        subset = [r for (cat, l), rs in cells.items() if level == l for r in rs]
        out[f"human_C1_reports_and_DT3_reports_{level}"] = [
            sum(r["valid_C"] == "True" for r in subset), len(subset)]

    with np.load(r10 / f"{k}class/expected.npz", allow_pickle=False) as a:
        img, c = a["image_indices_0"], a["confidence_fixed50"]
        raw_d = offset + a["neural_latency_ms"]
        assert np.nanmin(raw_d) >= lo - 1e-6 and np.nanmax(raw_d) <= hi + 1e-6
        assert img.shape == c.shape == a["confidence_valid_C1"].shape
        assert c.size == {3: 5400, 4: 7200}[k]
        for keep in (True, False):
            # Remove C1 only in the exploratory sensitivity calculation. DT3 and
            # the requirement that Wang define a report remain unchanged.
            mask = a["confidence_valid_C1"] if keep else np.isfinite(c)
            differences, residuals = [], []
            for i, group in enumerate(cells.values()):
                human = defaultdict(list)
                for r in group:
                    if not keep or r["valid_C"] == "True":
                        human[int(r["vision_sample_index"])].append(float(r["confidence_0_100"]))
                selected = mask & np.isin(img, list(human))
                model_mean = float(c[selected].mean())
                if keep:
                    assert abs(wang[i][2] - model_mean) < 1e-9
                differences.append(abs(model_mean - confidence(group, keep)))
                matched = np.array([(mean(v), c[(img == j) & mask].mean())
                                    for j, v in human.items() if np.any((img == j) & mask)])
                residuals.extend(matched - matched.mean(axis=0))
            rho = spearmanr(*np.array(residuals).T).statistic
            if keep:
                assert round(rho, 3) == {3: 0.019, 4: 0.200}[k]
            assert len(residuals) == {(3, True): 415, (3, False): 534,
                                      (4, True): 556, (4, False): 710}[k, keep]
            out["C1" if keep else "without_C1"] = dict(
                confidence_MAE=mean(differences), matched_images=len(residuals),
                centered_image_confidence_spearman=float(rho))
    return out


def main():
    if not __debug__:
        raise SystemExit("Enable assertions for the integrity checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Restricted DT3+C1 CSV directory")
    parser.add_argument("--paper-data", type=Path, required=True, help="Directory with by_condition.csv")
    parser.add_argument("--r10", type=Path, required=True, help="Directory with 3class/ and 4class/ references")
    args = parser.parse_args()
    results = {k: review(k, args.data, args.paper_data, args.r10) for k in (3, 4)}
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
