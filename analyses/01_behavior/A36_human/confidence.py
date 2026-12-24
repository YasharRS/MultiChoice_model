"""Summarize screened human confidence for both tasks. Write aggregate CSVs only.

Run with --data-dir INPUT --out OUTPUT. The two screened DT3/C1 files require
authorized access. The original A09 analysis parsed scores with pandas 3.0.1.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ANALYSES = Path(__file__).resolve().parents[2]
REFERENCE = ANALYSES.parent / "publication/r10/reference/aggregate_reference.npz"
A09 = ANALYSES / "03_confidence/A09_auroc/files"
A13 = ANALYSES / "04_statistics/A13_tests/files"
LEVELS = (68, 74, 80, 86, 92)
DRAWS = 4_000
SEED = 2026112702


def load_task(folder, k):
    """Check the DT3 rows and C1 flags against the locked image reference."""
    task = f"{k}class"
    columns = [
        "subject_id", "vision_sample_index", "true_label_vision", "choice_vision",
        "noise_level", "correct", "valid_choice", "valid_DT", "valid_RT",
        "valid_C", "confidence_0_100",
    ]
    data = pd.read_csv(
        folder / f"behavioral_{task}_DT3_C1.csv", usecols=columns,
        dtype={"subject_id": str, "confidence_0_100": str}, encoding="utf-8-sig",
    )
    expected_rows, expected_c1 = {3: (10_785, 8_350), 4: (14_324, 11_117)}[k]
    if (len(data) != expected_rows or data.subject_id.nunique() != 20
            or data.isna().to_numpy().any()
            or data.duplicated(["subject_id", "vision_sample_index"]).any()
            or not data[["valid_choice", "valid_DT", "valid_RT"]].eq(True).all().all()):
        raise ValueError(f"{task} requires the complete screened DT3 file")
    idx = data.vision_sample_index.to_numpy()
    with np.load(REFERENCE, allow_pickle=False) as ref:
        labels = ref[f"{task}__labels"]
        np.testing.assert_array_equal(np.unique(idx), np.arange(len(labels)))
        label = labels[idx]
        category = ref[f"{task}__classes"][label]
        level = ref[f"{task}__noise"][idx]
        eligible = ref[f"{task}__confidence_C1_mask"][idx]
        confidence_target = ref[f"{task}__human_confidence"]
    np.testing.assert_array_equal(data.true_label_vision, label)
    np.testing.assert_allclose(100 * data.noise_level, level, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(data.valid_C, eligible)
    correct = data.choice_vision.to_numpy() == label
    np.testing.assert_array_equal(data.correct, correct)
    # Round-trip float parsing breaks some ties present in the original A09 analysis.
    score = pd.to_numeric(data.confidence_0_100, errors="raise")
    if (not score.between(0, 100).all() or not data.choice_vision.isin(range(k)).all()
            or eligible.sum() != expected_c1):
        raise ValueError(f"Invalid responses or C1 support in {task}")
    frame = pd.DataFrame(dict(person=data.subject_id, category=category, level=level,
                              correct=correct, score=score, c1=eligible))
    means = frame[frame.c1].groupby(["category", "level", "person"]).score.mean()
    np.testing.assert_allclose(means.groupby(level=[0, 1]).mean(), confidence_target,
                               rtol=0, atol=1e-10)
    return frame


def auroc2(group):
    """Midrank probability of higher confidence on a correct response, ties half."""
    correct = group.correct.to_numpy()
    hits = int(correct.sum())
    errors = len(group) - hits
    if not hits or not errors:
        return np.nan
    ranks = group.score.rank(method="average").to_numpy()
    value = (ranks[correct].sum() - hits * (hits + 1) / 2) / (hits * errors)
    # Independently count wins and ties against sorted errors.
    pos = group.score.to_numpy()[correct]
    neg = np.sort(group.score.to_numpy()[~correct])
    counts = np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")
    np.testing.assert_allclose(value, counts.sum() / (2 * hits * errors), rtol=0, atol=1e-12)
    return value


def summarize(values, rng):
    """Resample complete participant statistics, keeping paired differences intact."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2 or not np.isfinite(values).all():
        raise ValueError("Expected estimable participant summaries")
    sample = rng.integers(n, size=(DRAWS, n))
    lo, hi = np.quantile(values[sample].mean(axis=1), [0.025, 0.975])
    return values.mean(), values.std(ddof=1) / np.sqrt(n), lo, hi


def discrimination(task, frame, primary, rng, tables):
    cells = primary.groupby(["person", "category", "level"])[["correct", "score"]].apply(auroc2)
    measures = {
        "AUROC2_overall": primary.groupby("person")[["correct", "score"]].apply(auroc2),
        "AUROC2_condition_balanced": cells.groupby(level="person").mean(),
        "AUROC2_before_C1": frame.groupby("person")[["correct", "score"]].apply(auroc2),
    }
    for name, scores in measures.items():
        mean, sem, lo, hi = summarize(scores, rng)
        tables["auroc2"].append(dict(task=task, analysis=name, n_people=len(scores),
                                     mean=mean, sem=sem, lower95=lo, upper95=hi))

    # Preserve the A09/A13 stream. The original analysis ran two timing
    # bootstraps, five ten-unit bootstraps and three paired tests before the
    # confidence gap. Only their index draws are needed to reproduce the stream.
    for size in [20] * 2 + [10] * 5 + [20] * 3:
        rng.integers(size, size=(DRAWS, size))

    defined = cells.groupby(level=["category", "level"]).count()
    for (category, level), q in frame.groupby(["category", "level"]):
        valid = q[q.c1]
        hits = valid[valid.correct]
        errors = valid[~valid.correct]
        both = len(set(hits.person) & set(errors.person))
        if both != defined.loc[category, level]:
            raise ValueError("Mismatch between outcome support and defined AUROC2")
        tables["cell_support"].append(dict(
            task=task, category=category, replacement_pct=level, n_screened=len(q),
            n_c1=len(valid), n_correct=len(hits), n_error=len(errors),
            n_people_c1=valid.person.nunique(), n_people_correct=hits.person.nunique(),
            n_people_error=errors.person.nunique(), n_people_both=both,
        ))


def confidence_by_outcome(task, primary, rng, extra_rng, tables):
    for level in ("all", *LEVELS):
        q = primary if level == "all" else primary[primary.level == level]
        paired = q.groupby(["person", "correct"]).score.mean().unstack().dropna()
        valid = q[q.person.isin(paired.index)]
        gap = paired[True] - paired[False]
        mean, sem, lo, hi = summarize(gap, rng if level == "all" else extra_rng)
        tables["confidence_gap"].append(dict(
            task=task, replacement_pct=level, n_people_paired=len(paired),
            n_correct=valid.correct.sum(), n_error=(~valid.correct).sum(),
            confidence_correct=paired[True].mean(), confidence_error=paired[False].mean(),
            gap_points=mean, sem_points=sem, lower95=lo, upper95=hi,
        ))


def accuracy_by_confidence(task, primary, rng, tables):
    # Quintiles use each participant's entire C1 distribution. Ties stay together.
    by_person = primary.groupby("person").score
    midrank = by_person.rank(method="average") - 0.5
    quintile = 1 + np.floor(5 * midrank / by_person.transform("size")).astype(int)
    for rank, q in primary.groupby(quintile):
        person = q.groupby("person")[["correct", "score"]].mean()
        mean, sem, lo, hi = summarize(100 * person.correct, rng)
        tables["accuracy_by_confidence"].append(dict(
            task=task, quintile=rank, n_people=len(person), n_trials=len(q),
            mean_confidence=person.score.mean(), accuracy_pct=mean, sem_pp=sem,
            lower95=lo, upper95=hi,
        ))


def verify(tables):
    """Stop before writing if any archived estimate differs."""
    reference = pd.read_csv(A09 / "confidence_AUROC2_summary.csv")
    reference = reference[reference.population == "human"].set_index(["task", "analysis"])
    auc = tables["auroc2"].set_index(["task", "analysis"]).rename(columns={"n_people": "n"})
    columns = ["mean", "lower95", "upper95", "n"]
    np.testing.assert_allclose(auc.loc[reference.index, columns], reference[columns],
                               rtol=0, atol=1e-12)
    reference = pd.read_csv(A13 / "behavior_paired_tests.csv")
    reference = reference[reference.contrast == "correct minus error confidence"].set_index("task")
    gap = tables["confidence_gap"].set_index("task")
    overall = gap[gap.replacement_pct == "all"].loc[reference.index]
    np.testing.assert_allclose(overall.gap_points, reference.difference, rtol=0, atol=1e-12)
    np.testing.assert_allclose(overall.gap_points / overall.sem_points, reference.t,
                               rtol=0, atol=1e-12)
    np.testing.assert_array_equal(
        tables["accuracy_by_confidence"].groupby("task").n_trials.sum(),
        tables["cell_support"].groupby("task").n_c1.sum(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    rows = {key: [] for key in ("auroc2", "cell_support", "confidence_gap", "accuracy_by_confidence")}
    for k in (3, 4):
        task = f"{k}class"
        frame = load_task(args.data_dir, k)
        primary = frame[frame.c1]
        extra_rng = np.random.default_rng([SEED, k])
        discrimination(task, frame, primary, rng, rows)
        confidence_by_outcome(task, primary, rng, extra_rng, rows)
        accuracy_by_confidence(task, primary, extra_rng, rows)
    tables = {key: pd.DataFrame.from_records(records) for key, records in rows.items()}
    verify(tables)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv", index=False, lineterminator="\n")
    print("Human confidence checks passed for both tasks. Wrote four aggregate tables.")


if __name__ == "__main__":
    main()
