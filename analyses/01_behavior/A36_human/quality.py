"""Reconstruct frozen human masks and report aggregate screening and order diagnostics.

Use --data-dir for the two screened exports. Supply the canonical selected,
unscreened CSV via --trials when the original mask receipt is unavailable.
Only the original two-task cohort is supported. NumPy and Python 3.10+ suffice.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

SOURCE_SHA = "590c2c6d5cca779476997af94557e560766297ae6a45e1f734850b3336c6ef45"
AUDIT = Path(__file__).resolve().parents[2] / "06_audits/A24_order/files"
TASKS = {"3class": ("cow", "dog", "horse"), "4class": ("car", "cow", "cup", "pear")}
LEVELS = (68, 74, 80, 86, 92)
DRAWS = 20_000
SEED = 20261224


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def task_rows(rows, task):
    return [r for r in rows if r["task"] == task]


def read_cohort(data_dir, trials):
    if trials is None:
        receipt = data_dir.parent / "mask_receipt.json"
        if receipt.is_file():
            trials = Path(json.loads(receipt.read_bytes())["source"]["path"])
    require(trials and trials.is_file(), "Supply --trials for the pre-screen cohort.")
    require(hashlib.sha256(trials.read_bytes()).hexdigest() == SOURCE_SHA,
            "The pre-screen CSV differs from the audited selected cohort.")
    rows = read_csv(trials)
    require(len(rows) == len({r["trial_id"] for r in rows}) == 25_200,
            "Unexpected pre-screen support.")
    return rows


def read_task(raw, saved, task):
    """Align views for variance ranking, retaining block and presentation positions."""
    m = 180 * len(TASKS[task])
    rows = sorted(raw, key=lambda r: (r["subject_id"], int(r["vision_sample_index"])))
    require(len(rows) == 20*m and len({r["subject_id"] for r in rows}) == 20,
            "Unexpected participant or trial count.")

    def array(field, dtype=float):
        return np.array([r[field] for r in rows], dtype=dtype).reshape(20, m)

    def flag(field):
        values = array(field, str)
        require(np.isin(values, ["True", "False"]).all(), "Invalid flag.")
        return values == "True"

    require((array("subject_id", str) == array("subject_id", str)[:, :1]).all()
            and (array("vision_sample_index", int) == np.arange(m)).all(),
            "Incomplete participant-by-image grid.")
    images = array("source_image_name", str)
    cat = array("class_name", str)
    level = np.rint(array("noise_level") * 100).astype(int)
    require(np.unique(images[0]).size == m and all((x == x[0]).all() for x in (images, cat, level)),
            "Image labels or replacement levels differ between participants.")
    block = array("block", int)
    pos = array("trial_in_block", int)
    length = m // 3
    seq = (block - 1) * length + pos
    require(np.isin(block, [1, 2, 3]).all() and ((pos >= 1) & (pos <= length)).all()
            and (np.sort(seq, axis=1) == np.arange(1, m+1)).all(),
            "Block positions are incomplete or duplicated.")
    choice = array("choice_class", str)
    accuracy = cat == choice
    departure = array("decision_time_s")
    click = array("reaction_time_s")
    confidence = array("confidence_0_100")
    missing = dict(missing_choice=int((~np.isin(choice, TASKS[task])).sum()),
                   missing_departure=int((~np.isfinite(departure)).sum()),
                   missing_click=int((~np.isfinite(click)).sum()),
                   missing_confidence=int((~np.isfinite(confidence)).sum()))
    require(not any(missing.values()) and all(flag(k).all() for k in
            ["valid_choice", "valid_DT", "valid_RT", "valid_C"]), "Missing or invalid raw value.")
    require((accuracy == flag("correct")).all() and (departure > 0).all()
            and (click >= departure).all() and ((confidence >= 0) & (confidence <= 100)).all(),
            "Unexpected choice coding or measurement range.")

    # The DT3 fence is one-sided and is applied once to each person's full task.
    log_d = np.log(departure)
    q1, q3 = np.quantile(log_d, [.25, .75], axis=1, method="linear")
    ad = log_d <= (q3 + 3 * (q3-q1))[:, None]
    # Rank original image variances before applying DT3. Image index breaks ties.
    n = int(.225*m + .5)
    c1 = np.ones(m, bool)
    c1[np.argsort(-confidence.var(axis=0, ddof=1), kind="stable")[:n]] = False
    good = ad & c1
    kept = array("trial_id", str)
    require(len(saved) == ad.sum() and set(kept[ad]) == {r["trial_id"] for r in saved},
            "DT3 retained rows disagree with the frozen export.")
    require(set(kept[good]) == {r["trial_id"] for r in saved if r["valid_C"] == "True"},
            "C1 retained rows disagree with the frozen export.")
    # Confirm that both eligible and masked measurements were preserved.
    by_trial = {r["trial_id"]: r for r in raw}
    fields = ("subject_id", "vision_sample_index", "source_image_name", "class_name",
              "noise_level", "block", "trial_in_block", "choice_class", "correct",
              "decision_time_s", "reaction_time_s", "confidence_0_100")
    for row in saved:
        original = by_trial[row["trial_id"]]
        eligible = bool(c1[int(original["vision_sample_index"])])
        require(all(row[key] == original[key] for key in fields)
                and row["task"] == task and row["valid_C"] == str(eligible)
                and row["C_screen_Roshan_image"] == str(not eligible)
                and row["valid_choice"] == row["valid_DT"] == row["valid_RT"] == "True",
                "Measurement or validity flag changed in the screened export.")
    grid = {(c, v): (cat[0] == c) & (level[0] == v) for c in TASKS[task] for v in LEVELS}
    require(all(g.sum() == 36 for g in grid.values()), "Unexpected category-by-level coverage.")
    verify_cells(task, grid, ad, good, c1, accuracy, departure, confidence)
    flow = dict(task=task, participants=20, raw_trials=ad.size, images=m, **missing,
                dt3_excluded=int((~ad).sum()), dt3_retained=int(ad.sum()),
                c1_images_removed=n, c1_images_retained=int(c1.sum()),
                overlap_dt3_c1_excluded=int((~ad & ~c1).sum()),
                confidence_masked_after_dt3=int((ad & ~c1).sum()), confidence_retained=int(good.sum()),
                departures_lt100ms_raw=int((departure < .1).sum()),
                departures_lt100ms_dt3=int(((departure < .1) & ad).sum()),
                departures_lt100ms_dt3_pct=100*((departure < .1) & ad).sum()/ad.sum(),
                confidence_reports_lt100ms=int(((departure < .1) & good).sum()),
                dt3_row_set_verified=True, c1_row_set_verified=True, checked_cells=len(grid))
    # Sequence identities are used in memory only.
    indices = np.argsort(seq, axis=1)

    def schedules(values):
        return list(map(tuple, np.take_along_axis(values, indices, axis=1)))

    orders = schedules(images)
    counts = Counter(orders)
    order = dict(task=task, participants=20, distinct_image_orders=len(counts),
                 largest_order_group=max(counts.values()), repeated_order_people=sum(
                     u for u in counts.values() if u > 1),
                 matching_order_pairs=sum(u*(u-1)//2 for u in counts.values()), possible_pairs=190,
                 distinct_category_orders=len(set(schedules(cat))),
                 distinct_choice_orders=len(set(schedules(choice))),
                 distinct_departure_series=len(set(schedules(departure))),
                 worksheet_rows=sum(r["metadata_file"].lower().endswith(".xlsx") for r in raw),
                 matlab_schedule_rows=sum(r["metadata_file"].lower().endswith(".mat") for r in raw),
                 conflicting_metadata_rows=int(flag("metadata_source_conflict").sum()))
    expected = {"3class": (10, 6, 24), "4class": (12, 7, 23)}
    require((len(counts), max(counts.values()), order["matching_order_pairs"]) == expected[task],
            "Schedule counts disagree with the A24 audit.")
    outcomes = {"A_pp": 100.*accuracy, "D_ms": 1000*departure, "C_points": confidence}
    rates = {"dt3_retained_pct": 100.*ad.mean(axis=1),
             "confidence_retained_pct_of_raw": 100.*good.mean(axis=1),
             "departure_lt100ms_pct_of_dt3": 100.*((departure < .1) & ad).sum(1)/ad.sum(1)}
    for k, vals in outcomes.items():
        rates[k] = participant_mean(vals, good if k == "C_points" else ad)
    people = []
    for variable, value in rates.items():
        quantiles = np.quantile(value, [.10, .25, .50, .75, .90], method="linear")
        people.append(dict(task=task, measure=variable, participants=value.size, mean=value.mean(),
                           sd=value.std(ddof=1), **dict(zip(["p10", "p25", "p50", "p75", "p90"], quantiles))))
    blocks, contrasts = compare_segments(task, list(grid.values()), outcomes, ad, good, orders,
                                        block, pos, length)
    sensitivity = compare_confidence_masks(task, grid, ad, good, c1, accuracy, confidence)
    return dict(quality_flow=[flow], quality_orders=[order], quality_participants=people,
                confidence_sensitivity=sensitivity,
                quality_blocks=blocks, quality_contrasts=contrasts)


def participant_mean(values, mask):
    n = mask.sum(axis=1)
    require(np.all(n > 0), "No eligible observations for a participant.")
    return np.where(mask, values, 0).sum(axis=1)/n


def compare_confidence_masks(task, grid, ad, good, c1, accuracy, confidence):
    """Hold DT3 fixed. Weight people equally in each cell and categories equally at each level."""
    rows = []
    audit = {int(r["replacement_pct"]): r for r in task_rows(read_csv(AUDIT/"eligibility.csv"), task)}
    for level in LEVELS:
        means = []
        for label in (*TASKS[task], "all"):
            if label == "all":
                cell = np.logical_or.reduce([grid[c, level] for c in TASKS[task]])
                before, after = np.mean(means, axis=0)
            else:
                cell = grid[label, level]
                before, after = [participant_mean(confidence, cell & support).mean()
                                 for support in (ad, good)]
                means.append((before, after))
            row = dict(task=task, category=label, replacement_pct=level,
                       all_images=int(cell.sum()), eligible_images=int((cell & c1).sum()),
                       DT3_points=before, DT3_C1_points=after, change_with_C1=after-before)
            for name, outcome in [("correct", accuracy), ("error", ~accuracy)]:
                row[name+"_DT3_total"] = int((cell & ad & outcome).sum())
                row[name+"_eligible"] = int((cell & good & outcome).sum())
            rows.append(row)
            if label == "all":
                for key in ("all_images", "eligible_images", "correct_DT3_total", "correct_eligible",
                            "error_DT3_total", "error_eligible"):
                    require(row[key] == int(audit[level][key]), "A24 C1 counts differ.")
    return rows


def verify_cells(task, grid, ad, good, c1, accuracy, departure, confidence):
    """Check 35 reference counts, endpoint means and participant standard errors."""
    reference = task_rows(read_csv(AUDIT/"human_cells.csv"), task)
    require(len(reference) == len(grid), "A24 grid size differs.")
    for row in reference:
        mask = grid[row["category"], int(row["replacement_pct"])]
        d, c = mask & ad, mask & good
        by_person = np.stack([100*participant_mean(accuracy, d), 1000*participant_mean(departure, d),
                              participant_mean(confidence, c)])
        observed = [d.sum(), c.sum(), (c1 & mask).sum(), 100*accuracy[d].mean(),
                    1000*departure[d].mean(), by_person[2].mean(),
                    *list(by_person.std(axis=1, ddof=1)/np.sqrt(ad.shape[0]))]
        fields = ("AD_count", "C_count", "C1_images", "human_accuracy_pct", "human_D_ms",
                  "human_C_points", "SEM_A_pp", "SEM_D_ms", "SEM_C")
        require(np.allclose(observed, [float(row[k]) for k in fields], rtol=0, atol=1e-8),
                "A24 cell coverage, mean or standard error differs.")


def compare_segments(task, cells, outcomes, ad, good, orders, block, pos, length):
    # Resample participants jointly across all their paired contrasts and outcomes.
    rng = np.random.default_rng(SEED + len(TASKS[task]))
    draws = rng.integers(0, ad.shape[0], size=(DRAWS, ad.shape[0]))
    groups = np.array([1/Counter(orders)[seq] for seq in orders])
    segments = {"block1": block == 1, "block2": block == 2, "block3": block == 3,
                "first_half": pos <= length//2, "second_half": pos > length//2}
    pairs = [("block3_minus_block1", "block1", "block3"),
             ("within_block_second_half_minus_first", "first_half", "second_half"),
             ("block2_minus_block1", "block1", "block2"),
             ("block3_minus_block2", "block2", "block3")]
    audit = {(r["contrast"], r["support"], r["outcome"]): r
             for r in task_rows(read_csv(AUDIT/"order_contrasts.csv"), task)}
    summary, contrasts = [], []
    for support in ("raw", "DT3_C1"):
        for outcome, values in outcomes.items():
            valid = good if outcome == "C_points" else ad
            if support == "raw":
                valid = np.ones_like(valid)
            means = {}
            for segment, segment_mask in segments.items():
                m = valid & segment_mask
                counts = np.stack([(m & cell).sum(axis=1) for cell in cells], axis=1)
                sums = np.stack([np.where(m & cell, values, 0).sum(axis=1) for cell in cells], axis=1)
                est = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
                means[segment] = est
                n = (counts > 0).sum(axis=1)
                people = participant_mean(est, counts > 0)
                summary.append(dict(task=task, segment=segment, support=support, outcome=outcome,
                                    participants=len(people), trials=int(m.sum()),
                                    min_cells=int(n.min()), max_cells=int(n.max()),
                                    mean=people.mean(), SEM=people.std(ddof=1)/np.sqrt(len(people))))
            for name, first, last in pairs:
                a, b = means[first], means[last]
                common = np.isfinite(a) & np.isfinite(b)
                matched = common.sum(axis=1)
                early, late = participant_mean(a, common), participant_mean(b, common)
                delta = late - early
                ci = np.quantile(delta[draws].mean(axis=1), [.025, .975], method="linear")
                row = dict(task=task, contrast=name, support=support, outcome=outcome,
                           n=len(delta), min_paired_cells=int(matched.min()), max_paired_cells=int(matched.max()),
                           early=early.mean(), late=late.mean(), mean_difference=delta.mean(),
                           SEM=delta.std(ddof=1)/np.sqrt(len(delta)), positive_differences=int((delta > 1e-9).sum()),
                           lower95=ci[0], upper95=ci[1], order_balanced_difference=np.average(delta, weights=groups))
                if name in (pairs[0][0], pairs[1][0]):
                    ref = audit.pop((name, support, outcome))
                    require(all(abs(float(ref[k])-row[k]) < 1e-8 for k in ref
                                if k not in ("task", "contrast", "support", "outcome")),
                            "A24 paired contrast differs.")
                contrasts.append(row)
    require(not audit, "An A24 contrast was not checked.")
    return summary, contrasts


def write_outputs(out, results):
    out.mkdir(parents=True, exist_ok=True)
    for name in results[0]:
        rows = [row for result in results for row in result[name]]
        with (out/(name+".csv")).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with DT3/C1 exports")
    parser.add_argument("--trials", type=Path, help="Selected pre-screen CSV, default from mask receipt")
    parser.add_argument("--out", type=Path, required=True, help="Directory for aggregate CSV outputs")
    args = parser.parse_args()
    rows = read_cohort(args.data_dir, args.trials)
    results = []
    for task in TASKS:
        saved = read_csv(args.data_dir/f"behavioral_{task}_DT3_C1.csv")
        results.append(read_task(task_rows(rows, task), saved, task))
    write_outputs(args.out, results)
    print("Verified both frozen row sets per task, 35 human cells and 24 A24 contrasts.")


if __name__ == "__main__":
    main()
