"""Independently verify human A22 and A13 results from the screened R10 cohort.

Run with --data-dir DIR containing the two behavioral_<task>_DT3_C1.csv
tables and --out DIR for aggregate summaries. No participant records are saved.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import stats


CATALOG = Path(__file__).resolve().parents[2]
REFERENCE = CATALOG.parent / "publication/r10/reference/aggregate_reference.npz"
ARCHIVE = CATALOG / "04_statistics"
LEVELS = (68, 74, 80, 86, 92)
TASKS = {"3class": (10785, 8350), "4class": (14324, 11117)}
RTOL = 1e-10


def human_means(data_dir, task):
    """Recover complete participant cells and trial-weighted correctness strata."""
    k = int(task[0])
    with np.load(REFERENCE, allow_pickle=False) as ref:
        classes, labels, noise, mask = [
            ref[f"{task}__{name}"]
            for name in ("classes", "labels", "noise", "confidence_C1_mask")
        ]
    people, seen = {}, set()
    # Last dimension holds accuracy (%), cursor departure (ms), confidence.
    totals = np.zeros((20, k, len(LEVELS), 3))
    counts = np.zeros_like(totals)
    by_correct = np.zeros((20, 2, 2))
    by_correct_n = np.zeros_like(by_correct)
    with (data_dir / f"behavioral_{task}_DT3_C1.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            person = people.setdefault(row["subject_id"], len(people))
            image = int(row["vision_sample_index"])
            choice = int(row["choice_vision"])
            if (not row["subject_id"] or person >= 20 or not 0 <= image < len(labels)
                    or (person, image) in seen or not 0 <= choice < k):
                raise ValueError(f"{task} has an invalid or repeated observation")
            seen.add((person, image))
            category = int(labels[image])
            level = LEVELS.index(int(noise[image]))
            correct = int(choice == category)
            eligible = bool(mask[image])
            if not (
                row["task"] == task and row["class_name"] == classes[category]
                and int(row["true_label_vision"]) == category
                and round(float(row["noise_level"]) * 100, 8) == LEVELS[level]
                and row["valid_DT"] == row["valid_choice"] == "True"
                and row["correct"] == str(bool(correct))
                and row["valid_C"] == str(eligible)
            ):
                raise ValueError(f"{task} disagrees with the screened reference")
            time = 1000 * float(row["decision_time_s"])
            confidence = float(row["confidence_0_100"]) if eligible else 0.0
            if not np.isfinite(time) or time <= 0 or not 0 <= confidence <= 100:
                raise ValueError(f"{task} has an invalid outcome")
            totals[person, category, level] += (100 * correct, time, confidence)
            counts[person, category, level] += (1, 1, eligible)
            by_correct[person, correct] += (time, confidence)
            by_correct_n[person, correct] += (1, eligible)
    if (len(seen), counts[..., 2].sum()) != TASKS[task]:
        raise ValueError(f"Incorrect {task} denominator")
    if len(people) != 20 or (counts == 0).any() or (by_correct_n == 0).any():
        raise ValueError(f"Incomplete {task} participant cells or outcome strata")
    return totals / counts, by_correct / by_correct_n


def anova(task, endpoint, cells):
    """Project the cell array by marginal centering, independently of A22's Helmert basis."""
    n, k, levels = cells.shape
    grand = cells.mean(axis=(1, 2), keepdims=True)
    category = cells.mean(axis=2, keepdims=True) - grand
    noise = cells.mean(axis=1, keepdims=True) - grand
    interaction = cells - grand - category - noise
    for effect, projected, df1 in (
        ("category", category, k - 1),
        ("noise", noise, levels - 1),
        ("noise_by_category", interaction, (k - 1) * (levels - 1)),
    ):
        # A common scale factor for marginal effects cancels from all ratios.
        values = projected.reshape(n, -1)
        mean = values.mean(axis=0)
        residuals = values - mean
        ss = n * np.sum(mean**2)
        error = np.sum(residuals**2)
        df2 = (n - 1) * df1
        f = (ss / df1) / (error / df2)
        # Squared singular values are proportional to covariance eigenvalues.
        # Use the contrast rank, excluding redundant marginal dimensions.
        eigen = np.linalg.svd(residuals, compute_uv=False)**2
        epsilon = np.clip(eigen.sum()**2 / (df1 * (eigen @ eigen)), 1 / df1, 1)
        yield dict(
            task=task, endpoint=endpoint, effect=effect, F=f, df1=df1, df2=df2,
            epsilon_GG=epsilon, corrected_df1=epsilon * df1, corrected_df2=epsilon * df2,
            p_GG=stats.f.sf(f, epsilon * df1, epsilon * df2),
            partial_eta_squared=ss / (ss + error), n=n,
        )


def paired_tests(task, cells, strata):
    """Preserve A13's different weighting rules and signed contrasts."""
    changes = (cells[:, :, -1] - cells[:, :, 0]).mean(axis=1)
    for name, unit, differences in (
        ("92% minus68% departure", "ms", changes[:, 1]),
        ("92% minus68% confidence", "confidence points", changes[:, 2]),
        ("error minus correct departure", "ms", strata[:, 0, 0] - strata[:, 1, 0]),
        ("correct minus error confidence", "confidence points", strata[:, 1, 1] - strata[:, 0, 1]),
    ):
        n = len(differences)
        dz = differences.mean() / differences.std(ddof=1)
        t = dz * np.sqrt(n)
        yield dict(
            task=task, contrast=name, unit=unit, n=n, difference=differences.mean(),
            t=t, df=n - 1, p_raw=2 * stats.t.sf(abs(t), n - 1),
            p_Holm=None, Cohen_dz=dz,
        )


def holm(tests):
    """Correct all eight paired tests together across the two tasks."""
    adjusted = 0.0
    for rank, row in enumerate(sorted(tests, key=lambda x: x["p_raw"])):
        adjusted = max(adjusted, (len(tests) - rank) * row["p_raw"])
        row["p_Holm"] = min(1.0, adjusted)


def validate(source, rows, keys):
    """Compare every archived field by row key before publishing any summaries."""
    with (ARCHIVE / source).open(encoding="utf-8-sig", newline="") as stream:
        reference = list(csv.DictReader(stream))
    key = lambda row: tuple(row[column] for column in keys)
    lookup = {key(row): row for row in rows}
    if (len(reference) != len(rows) or len(lookup) != len(rows)
            or set(lookup) != {key(row) for row in reference}):
        raise ValueError(f"Row mismatch for {source}")
    for column in reference[0].keys() - set(keys):
        target = np.array([float(row[column]) for row in reference])
        actual = np.array([lookup[key(row)][column] for row in reference])
        if not np.allclose(actual, target, rtol=RTOL, atol=0):
            raise ValueError(f"Failed {source} match for {column}")
        yield dict(
            record=source[:3], field=column, rows=len(rows),
            max_abs_difference=np.max(np.abs(actual - target)),
            relative_tolerance=RTOL, passed=True,
        )


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(omnibus, paired, accuracy_changes):
    lines = [
        "# Human responses across categories and replacement levels",
        "",
        "All 20 participants per task had complete category-by-replacement means "
        "for accuracy, cursor departure and confidence. Choice and departure used "
        "the DT3 screen. Confidence additionally required C1. The three-choice "
        "analysis retained 10,785 trials for choice and departure and 8,350 for "
        "confidence. The four-choice counts were 14,324 and 11,117.",
        "",
        "## Repeated-measures ANOVA (A22)",
        "",
        "The factors were category and foreground replacement (68%, 74%, 80%, "
        "86%, 92%). Each participant and cell had equal weight. Accuracy used "
        "percent correct and departure used untransformed time to the first cursor "
        "exit after masking. The table gives Greenhouse–Geisser corrected p values "
        "and partial eta squared (η²p). The correction adjusts the degrees of "
        "freedom for departures from sphericity. A22 was a secondary analysis "
        "without a further multiple-testing adjustment.",
        "",
        "| Choices | Outcome | Category p | η²p | Replacement p | η²p | Interaction p | η²p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    names = {"D": "Departure", "C": "Confidence", "accuracy": "Accuracy"}
    for task in TASKS:
        for endpoint, title in names.items():
            pairs = [
                f"{x['p_GG']:.3g} | {x['partial_eta_squared']:.3f}"
                for x in omnibus if x["task"] == task and x["endpoint"] == endpoint
            ]
            lines.append(f"| {task[0]} | {title} | " + " | ".join(pairs) + " |")
    lines += [
        "",
        "Both main effects met the nominal 0.05 criterion for every outcome in "
        "each task. Confidence varied with replacement differently across "
        "categories in both tasks. For accuracy, evidence of this interaction "
        "was limited to three choices. Neither departure interaction reached "
        "that criterion. These tests do not identify specific category pairs "
        "or establish that the tasks differ.",
        "",
        "## Paired comparisons (A13)",
        "",
        "At 92% versus 68% replacement, participants took longer to leave the "
        "central region and reported lower confidence in both tasks. These "
        "contrasts average the category means equally within each participant. "
        "Participant weighting can yield slightly different accuracy and departure "
        "changes from pooled trial estimates when eligible counts differ. "
        "The accuracy change on the same basis was "
        f"{accuracy_changes['3class']:+.2f} percentage points with three choices and "
        f"{accuracy_changes['4class']:+.2f} with four. These two accuracy differences "
        "are descriptive because A13 included no paired accuracy test.",
        "",
        "| Choices | Contrast | Mean difference | Unit | t(19) | Holm p | Cohen’s dz |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for row in paired:
        name = row["contrast"].replace("minus68", "minus 68")
        lines.append(
            f"| {row['task'][0]} | {name} | {row['difference']:+.2f} | "
            f"{row['unit']} | {row['t']:.3f} | {row['p_Holm']:.3g} | {row['Cohen_dz']:+.3f} |"
        )
    lines += [
        "",
        "The correctness contrasts pool eligible trials by outcome within each "
        "participant. Errors were associated with longer departures and lower "
        "confidence. These unadjusted differences can reflect differences in "
        "difficulty. All eight two-sided paired tests passed Holm correction "
        "as one family. Cohen’s dz divides the mean paired difference by its "
        "sample standard deviation.",
        "",
        "The paired replacement contrasts give a direction for the omnibus "
        "departure and confidence effects. They do not test category, interaction "
        "or monotonicity. Correctness was absent from the ANOVA design. Both "
        "analyses concern the same screened human cohort and stimuli, so their "
        "agreement is an internal consistency check.",
        "",
        "## Verification",
        "",
        "Marginal centering and singular values independently reproduced all "
        "18 ANOVA results. Direct calculations from paired differences reproduced "
        "all eight A13 tests. All archived numeric fields agreed within a relative "
        "tolerance of 1e-10. The aggregate tables include the original and "
        "corrected ANOVA degrees of freedom, effect sizes and validation errors.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    omnibus, paired, accuracy_changes = [], [], {}
    for task in TASKS:
        cells, strata = human_means(args.data_dir, task)
        for endpoint, index in (("D", 1), ("C", 2), ("accuracy", 0)):
            omnibus.extend(anova(task, endpoint, cells[..., index]))
        paired.extend(paired_tests(task, cells, strata))
        accuracy_changes[task] = np.mean(cells[:, :, -1, 0] - cells[:, :, 0, 0])
    holm(paired)
    checks = list(validate("A22_anova/files/secondary_RMANOVA.csv", omnibus,
                           ("task", "endpoint", "effect")))
    checks.extend(validate("A13_tests/files/behavior_paired_tests.csv", paired,
                           ("task", "contrast", "unit")))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "anova.csv", omnibus)
    write_csv(args.out / "paired.csv", paired)
    write_csv(args.out / "validation.csv", sorted(checks, key=lambda x: (x["record"], x["field"])))
    (args.out / "stats.md").write_text(report(omnibus, paired, accuracy_changes), encoding="utf-8")
    print(f"Validated {len(omnibus)} human ANOVA effects and {len(paired)} paired contrasts.")


if __name__ == "__main__":
    main()
