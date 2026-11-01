"""TRAIN-only pooled-mean targets, grouped folds and matched human variation.

All outcomes retain their original units. Bootstrap arms use the same sampled
sources (including every noise derivative), but independent subject resamples.
Validation identifiers set sample sizes; their outcomes never set fit norms.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

NOISES = (.68, .74, .8, .86, .92)
FLOORS = dict(choice_jsd=1e-6, accuracy=1e-6, DT=1e-6, RT=1e-6, C=1e-4)
CLASSES = dict(three=("cow", "dog", "horse"), four=("car", "cow", "cup", "pear"))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ("decision_time_s", "reaction_time_s", "confidence_0_100", "noise_level"):
            row[key] = float(row[key]) if row[key] != "" else float("nan")
        for key in ("true_label_vision", "choice_vision"):
            row[key] = int(row[key]) if row[key] != "" else -1
        for key in ("valid_choice", "valid_DT", "valid_RT", "valid_C"):
            if row[key] not in ("True", "False"):
                raise ValueError("Explicit endpoint validity flags required")
            row[key] = row[key] == "True"
    return rows


def training_signature(rows):
    fields = ("trial_id", "subject_id", "source_id", "true_label_vision", "choice_vision",
              "noise_level", "decision_time_s", "reaction_time_s", "confidence_0_100",
              "valid_choice", "valid_DT", "valid_RT", "valid_C")
    def canonical(value):
        return None if isinstance(value, float) and not np.isfinite(value) else value
    return fingerprint([tuple(canonical(row[key]) for key in fields)
                        for row in sorted(rows, key=lambda r: r["trial_id"])])


def rank(identifier, context):
    return hashlib.sha256(("seed0|" + context + "|" + identifier).encode()).hexdigest()


def fold_maps(rows, k):
    subjects = sorted({r["subject_id"] for r in rows}, key=lambda s: rank(s, "subject"))
    sources = {}
    for row in rows:
        source, label = row["source_id"], row["true_label_vision"]
        if source in sources and sources[source] != label:
            raise ValueError("Source label changed")
        sources[source] = label
    maps = {"subject": {s: i % 5 for i, s in enumerate(subjects)}, "source": {}}
    for label in range(k):
        members = sorted((s for s, c in sources.items() if c == label),
                         key=lambda s: rank(s, "source|" + str(label)))
        if len(members) < 5:
            raise ValueError("At least five independent sources/class required")
        maps["source"].update({s: i % 5 for i, s in enumerate(members)})
    return maps


def make_grid(rows, k):
    subjects = sorted({r["subject_id"] for r in rows})
    subject_index = {s: i for i, s in enumerate(subjects)}
    sources = [sorted({r["source_id"] for r in rows if r["true_label_vision"] == c})
               for c in range(k)]
    grids = [np.full((len(subjects), len(members), len(NOISES), 4), np.nan)
             for members in sources]
    source_index = [{s: i for i, s in enumerate(members)} for members in sources]
    seen = set()
    for row in rows:
        label = row["true_label_vision"]
        key = (row["subject_id"], row["source_id"], row["noise_level"])
        if key in seen:
            raise ValueError("Repeated subject/source/noise requires an explicit repetition policy")
        seen.add(key)
        loc = (subject_index[key[0]], source_index[label][key[1]], NOISES.index(key[2]))
        fields = ("choice_vision", "decision_time_s", "reaction_time_s", "confidence_0_100")
        flags = ("valid_choice", "valid_DT", "valid_RT", "valid_C")
        for column, (field, flag) in enumerate(zip(fields, flags)):
            if row[flag]:
                value = row[field]
                if not np.isfinite(value):
                    raise ValueError("An endpoint marked valid is not finite")
                grids[label][loc + (column,)] = value
    if not subjects or any(not s for s in sources):
        raise ValueError("Every class and at least one subject required")
    return dict(subjects=subjects, sources=sources, arrays=grids, k=k)


def grid_summary(grid, subject_draw=None, source_draws=None):
    k = grid["k"]
    subject_draw = np.arange(len(grid["subjects"])) if subject_draw is None else subject_draw
    matrix = np.zeros((len(NOISES), k, k + 2))
    continuous = np.zeros((len(NOISES), k, 3))
    for label, cube in enumerate(grid["arrays"]):
        source_draw = (np.arange(cube.shape[1]) if source_draws is None
                       else source_draws[label])
        selected = cube[np.asarray(subject_draw)[:, None], np.asarray(source_draw)[None, :]]
        choices = selected[..., 0]
        for choice in range(k):
            valid = np.isfinite(choices)
            count = valid.sum(axis=1)
            if np.any(count.sum(axis=0) == 0):
                raise ValueError("Empty choice condition")
            per_subject = np.divide(((choices == choice) & valid).sum(axis=1), count,
                                    out=np.full(count.shape, np.nan), where=count > 0)
            matrix[:, label, choice] = np.nanmean(per_subject, axis=0)
        means = np.nanmean(np.nanmean(selected[..., 1:], axis=1), axis=0)
        if not np.isfinite(means).all():
            raise ValueError("Empty continuous condition")
        continuous[:, label] = means
    matrix = matrix.reshape(-1, k + 2)
    continuous = continuous.reshape(-1, 3)
    accuracy = matrix[np.arange(len(matrix)), np.tile(np.arange(k), len(NOISES))]
    return dict(matrix=matrix, accuracy=accuracy, DT=continuous[:, 0],
                RT=continuous[:, 1], C=continuous[:, 2])


def discrepancies(a, b):
    p, q = a["matrix"], b["matrix"]
    midpoint = (p + q) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * np.log(p / midpoint), 0)
        terms += np.where(q > 0, q * np.log(q / midpoint), 0)
    result = dict(choice_jsd=float(np.mean(.5 * terms.sum(axis=1)) / np.log(2)))
    for name in ("accuracy", "DT", "RT", "C"):
        result[name] = float(np.mean(np.abs(a[name] - b[name])))
    return result


def bootstrap_margins(rows, k, *, subject_draws, source_draws, iterations=200, seed=0):
    if iterations < 1 or subject_draws < 1 or len(source_draws) != k or min(source_draws) < 1:
        raise ValueError("Positive resampling sizes required")
    grid = make_grid(rows, k)
    rng = np.random.default_rng(seed)
    samples = defaultdict(list)
    for _ in range(iterations):
        common_sources = [rng.integers(len(members), size=n)
                          for members, n in zip(grid["sources"], source_draws)]
        a = grid_summary(grid, rng.integers(len(grid["subjects"]), size=subject_draws), common_sources)
        b = grid_summary(grid, rng.integers(len(grid["subjects"]), size=subject_draws), common_sources)
        for name, value in discrepancies(a, b).items():
            samples[name].append(value)
    raw = {name: float(np.quantile(values, .95)) for name, values in samples.items()}
    norms = {name: max(FLOORS[name], value) for name, value in raw.items()}
    return dict(norms={n: norms[n] for n in ("choice_jsd", "DT", "RT", "C")},
                human_human_margins=raw, accuracy_margin=max(FLOORS["accuracy"], raw["accuracy"]),
                bootstrap=dict(iterations=iterations, seed=int(seed), sampling_pool="TRAIN outcomes only",
                               subject_draws_per_arm=subject_draws, source_draws_per_class=source_draws,
                               same_sources_between_arms=True, independent_subject_draws=True,
                               percentile=.95, floors=FLOORS))


def task_protocol(rows, task, classes, iterations=200):
    k = len(classes)
    maps = fold_maps(rows, k)
    result = dict(classes=list(classes), human_rows=len(rows), subjects=len(maps["subject"]),
                  sources=len(maps["source"]), folds={"source": [], "subject": []},
                  fold_maps=maps, groups=[[n, c] for n in NOISES for c in range(k)],
                  full_data_reporting_only={})
    for grouping, mapping in maps.items():
        field = "source_id" if grouping == "source" else "subject_id"
        for fold in range(5):
            validation_ids = sorted(s for s, f in mapping.items() if f == fold)
            train_ids = sorted(set(mapping) - set(validation_ids))
            train = [r for r in rows if r[field] in train_ids]
            validation = [r for r in rows if r[field] in validation_ids]
            counts = [len({r["source_id"] for r in validation if r["true_label_vision"] == c})
                      for c in range(k)]
            nsubjects = len({r["subject_id"] for r in validation})
            seed = int(rank(task, grouping + "|" + str(fold))[:8], 16)
            boot = bootstrap_margins(train, k, subject_draws=nsubjects, source_draws=counts,
                                     iterations=iterations, seed=seed)
            result["folds"][grouping].append(dict(fold=fold, train_ids=train_ids,
                validation_ids=validation_ids, train_signature=training_signature(train),
                train_rows=len(train), validation_rows=len(validation), **boot))
    summary = grid_summary(make_grid(rows, k))
    result["full_data_reporting_only"] = dict(
        not_for_candidate_selection=True,
        curves={name: value.tolist() for name, value in summary.items()},
        **bootstrap_margins(rows, k, subject_draws=len(maps["subject"]),
                           source_draws=[sum(s.startswith(classes[c] + "/") for s in maps["source"])
                                         for c in range(k)], iterations=iterations,
                           seed=int(rank(task, "full_descriptive")[:8], 16)))
    return result
