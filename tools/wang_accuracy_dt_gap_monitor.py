"""Summarize native TRAIN winner–rival rate gaps without reading human outcomes."""
from argparse import ArgumentParser
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from behavioral.research.wang_accuracy_dt_stage import IMAGES_PER_CLASS, NOISES
from tools.propose_final_wang_fit import bind, checked, require, save


SCHEMA = "wang_accuracy_dt_raw_gap_monitor_v1"
REVIEW_SCHEMA = "wang_accuracy_dt_native_review_v1"
BANK_SCHEMA = "verified_wang_accuracy_dt_native_bank_v1"


def _rates(gaps):
    if not gaps:
        return {name: None for name in ("mean", "median", "p25", "p75")}
    lower, median, upper = np.percentile(gaps, [25, 50, 75])
    return dict(mean=float(np.mean(gaps)), median=float(median), p25=float(lower), p75=float(upper))


def _stats(rows):
    ties = sum(row["tie"] for row in rows)
    timeouts = sum(row["timeout"] for row in rows)
    gaps = [row["gap_hz"] for row in rows if row["choice"] >= 0]
    return dict(paths=len(rows), images=len({row["index"] for row in rows}), unique_decisions=len(gaps),
                ties=ties, timeouts=timeouts, winner_rival_gap_hz=_rates(gaps))


def summarize_bank(bank, native_rows, train_ids, *, task):
    """Aggregate complete verified TRAIN paths and omit scores for unresolved decisions."""
    k = int(task[0])
    tier = tuple(bank["repeat_ids"])
    phase = bank["phase"]
    ids = bank["image_ids"]
    rows = [row for row in native_rows if row["index"] in train_ids]
    allowed = set(ids) & train_ids
    per_class = IMAGES_PER_CLASS[phase] if phase != "all" else IMAGES_PER_CLASS["train_full"]
    require(len(allowed) == per_class*k and (phase == "all" or set(ids) == allowed)
            and len(tier) in (1, 3, 10) and tier == tuple(range(len(tier))),
            "Verified native gap banks must use a registered TRAIN stage and repeat tier")
    seen = set()
    image_labels = {}
    grouped = defaultdict(list)
    for row in rows:
        idx, rep, label, noise = (row[key] for key in ("index", "repeat", "label", "noise_level"))
        choice, tie, timeout = row["choice"], row["tie"], row["timeout"]
        require(idx in allowed and rep in tier and (idx,rep) not in seen and 0 <= label < k and noise in NOISES
                and image_labels.setdefault(idx, (label,noise)) == (label,noise)
                and type(choice) is int and type(tie) is bool and type(timeout) is bool
                and ((0 <= choice < k and not tie and not timeout) or (choice == -1 and tie != timeout)),
                "Native gap bank contains a duplicate or invalid decision identity")
        if choice >= 0:
            gap = row["gap_hz"]
            require(type(gap) in (float, int) and math.isfinite(gap) and gap >= 0.,
                    "A unique native decision requires its measured nonnegative gap in hertz")
        seen.add((idx,rep))
        grouped[label,noise].append(row)
    require(seen == {(idx,rep) for idx in allowed for rep in tier}
            and len(grouped) == k*len(NOISES)
            and all(len(group) == per_class//len(NOISES)*len(tier) for group in grouped.values()),
            "Native gap summary requires complete matched TRAIN class/noise coverage")
    return dict(overall=_stats(rows), by_class_noise=[
        dict(label=label, noise_level=noise, **_stats(group))
        for (label, noise), group in sorted(grouped.items())
    ])


def summarize_review(preflight_pin, review_pin, output):
    """Use terminal independently reviewed banks and only the registered TRAIN split."""
    study, review = checked(preflight_pin), checked(review_pin)
    registration = study["registration"]
    task = review["task"]
    require(review["schema"] == REVIEW_SCHEMA and review["registration"] == registration
            and review["raw_human_outcomes_used"] is False and task in ("3class", "4class"),
            "Expected an independent, native-only review from this exact Wang study")
    split = checked(registration)["tasks"][task]["split"]
    train_ids = set(split["train_image_ids"])
    require(train_ids.isdisjoint(split["held_image_ids"]), "Expected the original disjoint source split")
    summarized = []
    identities = set()
    for pin in review["banks"]:
        bank = checked(pin)
        key = bank["physical_trial_identity"], bank["threshold_hz"], bank["phase"], tuple(bank["repeat_ids"])
        require(key not in identities and bank["schema"] == BANK_SCHEMA and bank["task"] == task
                and bank["registration"] == registration and bank["phase"] in IMAGES_PER_CLASS,
                "Reviewed native-bank identity or stage changed")
        identities.add(key)
        stats = None
        if bank["status"] == "independently_verified_native_bank":
            require(bank["native_controls_eligible"] is True and bank["endpoints"],
                    "Measured decisions must come from an eligible native bank")
            stats = summarize_bank(bank, checked(bank["endpoints"]), train_ids, task=task)
        else:
            require(bank["status"] in ("native_controls_ineligible", "native_coverage_incomplete")
                    and bank["endpoints"] is None, "A nonverified native bank may not yield gap statistics")
        summarized.append(dict(bank=pin, parameters=bank["parameters"], threshold_hz=bank["threshold_hz"],
                  phase=bank["phase"], repeat_ids=bank["repeat_ids"], native_bank_status=bank["status"],
                  raw_train_gap=stats))
    payload = dict(schema=SCHEMA, task=task, registration=registration, native_review=review_pin,
                   banks=summarized, human_outcomes_used=False, held_endpoints_used=False,
                   selection_feedback=False, gap_at="first threshold crossing for a unique native decision",
                   gap_units="hertz")
    output = Path(output)
    if output.exists():
        existing = bind(output)
        require(checked(existing) == payload, "An existing gap monitor report belongs to another review")
        return existing
    return save(output, payload)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("preflight", "review", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize_review(bind(args.preflight), bind(args.review), args.output)))


if __name__ == "__main__":
    main()
