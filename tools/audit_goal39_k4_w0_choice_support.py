"""Measure human choice mass outside the exact archived K4 W0 R10 support."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from tools import goal39_k4_archive as archive


OUT = archive.WORK / "pooled_human_fit_20261112_v39"
SCHEMA = "goal39_k4_w0_r10_choice_support_v1"


def save_new(path, record):
    archive.require(path.resolve().parent == OUT.resolve(), "Use the Goal 39 work directory")
    content = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)


def lock(path):
    save_new(path, dict(
        schema=SCHEMA, status="locked_before_scoring", task=archive.TASK,
        scope="Original source_0 ownTRAIN only; protected visual connector W0.",
        source=archive.reference(Path(__file__)), adapter=archive.reference(Path(archive.__file__)),
        protocol_sha256=archive.PROTOCOL_SHA256, train_signature=archive.TRAIN_SIGNATURE,
        native_bank_sha256=archive.BANK_SHA256, native_endpoints_sha256=archive.ENDPOINTS_SHA256,
        images=archive.TRAIN_IMAGES, humans_per_image=archive.HUMANS_PER_IMAGE,
        actual_repeats_per_image=archive.NATIVE_REPEATS,
        primary="Observed wrong human trial count for an option never chosen in the ten native "
                "repeats of that same image, divided by all wrong human trials.",
        summaries="Overall, by class/noise, by true class and rival, and by class/noise/rival. "
                  "Separately count images with any missing human-supported wrong choice, plus "
                  "observed native class support size. Keep tie and timeout in native responses.",
        secondary="Normalized Jensen–Shannon divergence with base-2 units, averaged per image. "
                  "Report observed empirical divergence and the minimum among arbitrary "
                  "per-image probability vectors supported on observed native outcomes. "
                  "Use the human distribution restricted and renormalized on that support. "
                  "Disjoint supports have minimum divergence one.",
        inference="Descriptive ownTRAIN audit. A zero count across ten repeats does not imply "
                  "zero latent probability. The support-constrained minimum is an oracle "
                  "description with no shared model or native dynamics constraint.",
        fits=0, new_native_runs=0, held_outcomes_allowed=False,
        recorded_at=datetime.now(timezone.utc).isoformat(),
    ))


def jsd(human, model):
    midpoint = (human + model) / 2
    terms = np.zeros_like(human)
    for distribution in (human, model):
        positive = distribution > 0
        terms[positive] += distribution[positive] * np.log2(distribution[positive] / midpoint[positive])
    return terms.sum(axis=1) / 2


def measure(data):
    native, labels, levels, counts = (np.asarray(data[key])
                                      for key in ("native", "labels", "noise", "full"))
    k = len(archive.CLASSES)
    n = archive.TRAIN_IMAGES
    native_counts = np.rint(native * archive.NATIVE_REPEATS)
    archive.require(native.shape == (n, k + 2) and counts.shape == (n, k)
                    and labels.shape == levels.shape == (n,)
                    and counts.dtype.kind in "iu" and labels.dtype.kind in "iu"
                    and set(labels) == set(range(k)) and set(levels) == set(archive.LEVELS)
                    and (counts >= 0).all() and (native >= 0).all()
                    and (counts.sum(axis=1) == archive.HUMANS_PER_IMAGE).all()
                    and (native_counts.sum(axis=1) == archive.NATIVE_REPEATS).all()
                    and np.array_equal(native, native_counts / archive.NATIVE_REPEATS),
                    "Require the original complete native and human choice matrices")
    human = np.pad(counts / archive.HUMANS_PER_IMAGE, ((0, 0), (0, 2)))
    support = native_counts > 0
    retained = np.where(support, human, 0.)
    overlap = retained.sum(axis=1, keepdims=True)
    optimistic = np.divide(retained, overlap, where=overlap > 0, out=native.copy())
    observed_jsd = jsd(human, native)
    support_floor = jsd(human, optimistic)
    archive.require((support_floor >= -1e-12).all() and (support_floor <= observed_jsd + 1e-12).all(),
                    "Observed support projection must lower bound the empirical JSD")

    wrong = counts.copy()
    wrong[np.arange(n), labels] = 0
    missing = np.where(support[:, :k], 0, wrong)
    missing_any = missing.sum(axis=1) > 0
    support_size = support[:, :k].sum(axis=1)
    human_wrong_support_size = (wrong > 0).sum(axis=1)

    def summaries(mask):
        wrong_total = int(wrong[mask].sum())
        absent = int(missing[mask].sum())
        return dict(
            images=int(mask.sum()), human_trials=int(counts[mask].sum()),
            human_wrong_trials=wrong_total, missing_human_wrong_trials=absent,
            missing_fraction_of_human_wrong_trials=absent / wrong_total if wrong_total else None,
            images_with_human_errors=int((human_wrong_support_size[mask] > 0).sum()),
            images_with_any_missing_human_wrong_choice=int(missing_any[mask].sum()),
            images_with_all_human_wrong_choices_missing=int(
                ((human_wrong_support_size[mask] > 0)
                 & ((missing[mask] > 0).sum(axis=1) == human_wrong_support_size[mask])).sum()),
            native_distinct_choice_count_histogram={str(i): int((support_size[mask] == i).sum())
                                                   for i in range(k + 1)},
            native_tie_repeats=int(native_counts[mask, k].sum()),
            native_timeout_repeats=int(native_counts[mask, k + 1].sum()),
            mean_image_empirical_jsd=float(observed_jsd[mask].mean()),
            mean_image_observed_support_minimum_jsd=float(support_floor[mask].mean()),
            mean_image_jsd_remaining_within_observed_support=float(
                (observed_jsd[mask] - support_floor[mask]).mean()),
            images_with_disjoint_human_and_observed_native_support=int((overlap[mask] == 0).sum()),
        )

    def rivals(mask, true_label):
        result = {}
        for i, name in enumerate(archive.CLASSES):
            if i == true_label:
                continue
            total = int(wrong[mask, i].sum())
            absent = int(missing[mask, i].sum())
            result[name] = dict(
                human_wrong_trials=total, missing_human_wrong_trials=absent,
                missing_fraction_of_human_wrong_trials=absent / total if total else None,
                images_where_humans_chose_rival=int((wrong[mask, i] > 0).sum()),
                images_where_humans_chose_rival_and_native_never_did=int((missing[mask, i] > 0).sum()),
            )
        return result

    by_class = {}
    for label, name in enumerate(archive.CLASSES):
        mask = labels == label
        cells = {}
        for level in archive.LEVELS:
            cell = mask & (levels == level)
            archive.require(cell.sum() == 28, "Expected 28 sources per original class/noise cell")
            cells[str(level)] = dict(**summaries(cell), rivals=rivals(cell, label))
        by_class[name] = dict(**summaries(mask), rivals=rivals(mask, label), by_noise=cells)
    return dict(
        overall=summaries(np.ones(n, dtype=bool)),
        by_noise={str(level): summaries(levels == level) for level in archive.LEVELS},
        by_true_class=by_class,
    )


def score(registration, output):
    locked = archive.read(registration)
    archive.require(locked["schema"] == SCHEMA and locked["status"] == "locked_before_scoring"
                    and locked["source"] == archive.reference(Path(__file__))
                    and locked["adapter"] == archive.reference(Path(archive.__file__))
                    and locked["native_endpoints_sha256"] == archive.ENDPOINTS_SHA256
                    and locked["train_signature"] == archive.TRAIN_SIGNATURE
                    and locked["held_outcomes_allowed"] is False,
                    "The preregistered source, archive, and TRAIN scope must be unchanged")
    data = archive.load()
    save_new(output, dict(schema=SCHEMA, status="ownTRAIN_choice_support_complete",
                          registration=archive.reference(registration), provenance=data["provenance"],
                          held_outcomes_read=False, fits=0, new_native_runs=0,
                          interpretation=locked["inference"], **measure(data)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    register = sub.add_parser("register")
    register.add_argument("--output", type=Path, required=True)
    evaluate = sub.add_parser("score")
    evaluate.add_argument("--registration", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "register":
        lock(args.output)
    else:
        score(args.registration, args.output)
