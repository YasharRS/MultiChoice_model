"""Audited endpoint-wise minimal preprocessing of the preserved 20/20 cohort.

Raw values and original columns are never rewritten. Statistical tail flags are
descriptive only; this tool does not fit a model or learn trimming thresholds.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from behavioral.contract import TASK_CLASSES, VISION_CLASSES, PINNED_ANALYSIS_COMMIT, parse_stimulus_name

NOISES = (.68, .74, .80, .86, .92)
EXPECTED_ROWS = {"3class": 10800, "4class": 14400}
ENDPOINTS = {"DT": "decision_time_s", "RT": "reaction_time_s", "C": "confidence_0_100"}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def number(value):
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def integer(value):
    value = number(value)
    return int(value) if value is not None and value == int(value) else None


def endpoint_flags(row):
    """Independent outcome masks; an inconsistent pair does not erase either value."""
    task = row.get("task"); classes = VISION_CLASSES.get(task, ())
    truth = integer(row.get("true_label_vision")); choice = integer(row.get("choice_vision"))
    noise = number(row.get("noise_level")); reasons = []; flags = []
    context = (bool(classes) and truth is not None and 0 <= truth < len(classes)
               and row.get("class_name") == classes[truth]
               and str(row.get("source_id", "")).startswith(classes[truth] + "/")
               and noise in NOISES and row.get("vision_match_status") == "matched")
    task_truth = integer(row.get("true_label_task"))
    if context and task_truth is not None:
        context = 1 <= task_truth <= len(classes) and TASK_CLASSES[task][task_truth-1] == classes[truth]
    if context and row.get("source_image_name"):
        stimulus = parse_stimulus_name(row["source_image_name"])
        context = (stimulus["source_id"] == row["source_id"] and stimulus["class_name"] == row["class_name"]
                   and stimulus["noise_level"] == noise)
    if not context: reasons.append("source_class_noise_context_invalid")
    choice_ok = choice is not None and 0 <= choice < len(classes)
    if choice_ok and row.get("choice_class"):
        choice_ok = row["choice_class"] == classes[choice]
    task_choice = integer(row.get("choice_task"))
    if choice_ok and task_choice is not None:
        choice_ok = 1 <= task_choice <= len(classes) and TASK_CLASSES[task][task_choice-1] == classes[choice]
    if not choice_ok: reasons.append("choice_invalid_or_missing")
    values = {key: number(row.get(column)) for key, column in ENDPOINTS.items()}
    dt_ok = values["DT"] is not None and values["DT"] >= 0
    rt_ok = values["RT"] is not None and values["RT"] >= 0
    c_ok = values["C"] is not None and 0 <= values["C"] <= 100
    for key, ok in (("DT", dt_ok), ("RT", rt_ok), ("C", c_ok)):
        if not ok: reasons.append(key + "_invalid_or_missing")
    pair_ok = dt_ok and rt_ok and values["RT"] >= values["DT"]
    if dt_ok and rt_ok and not pair_ok: flags.append("RT_before_DT_review_clock_provenance")
    if dt_ok and values["DT"] == 0: flags.append("zero_DT_review_clock_precision")
    if rt_ok and values["RT"] == 0: flags.append("zero_RT_review_clock_precision")
    for key in ("DT", "RT"):
        if values[key] is not None and 0 <= values[key] < .15:
            flags.append(key + "_below150ms_descriptive_not_excluded")
    if "outside_fit_1_99pct" in row.get("pilot_flags", ""):
        flags.append("preserved_legacy_training_tail_flag_not_excluded")
    if row.get("historical_capture_commit", "") == "": flags.append("historical_acquisition_commit_unknown")
    chronology = "absent" not in row.get("trial_order_provenance", "").lower()
    chronology = chronology and bool(row.get("trial_order_provenance"))
    if not chronology: flags.append("original_trial_order_not_established")
    return dict(source_context_valid=context, valid_choice=context and choice_ok,
                valid_DT=context and dt_ok, valid_RT=context and rt_ok, valid_C=context and c_ok,
                valid_time_pair=context and pair_ok,
                valid_joint=context and choice_ok and pair_ok and c_ok,
                positive_DT_for_log=dt_ok and values["DT"] > 0,
                positive_RT_for_log=rt_ok and values["RT"] > 0,
                historical_chronology_known=chronology,
                preprocess_flags="|".join(flags), preprocess_reasons="|".join(reasons))


def derive_rows(rows):
    """Retain every raw row, flag only confirmed accidental duplicates/conflicts."""
    grouped = defaultdict(list)
    for index, row in enumerate(rows): grouped[row.get("trial_id", "")].append(index)
    roles = {}
    for trial, ids in grouped.items():
        signatures = {json.dumps(rows[i], sort_keys=True) for i in ids}
        if not trial or len(signatures) > 1:
            for i in ids: roles[i] = "conflicting_or_missing_trial_identity"
        else:
            for n, i in enumerate(ids): roles[i] = "canonical" if n == 0 else "exact_accidental_duplicate"
    result = []
    for index, row in enumerate(rows):
        added = endpoint_flags(row); role = roles[index]
        if role != "canonical":
            for key in ("valid_choice", "valid_DT", "valid_RT", "valid_C", "valid_time_pair", "valid_joint"):
                added[key] = False
            added["preprocess_reasons"] = "|".join(filter(None, [added["preprocess_reasons"], role]))
        result.append(dict(row, **added, preprocess_record_role=role, row_source_index=index))
    return result


def mean(values):
    values = [v for v in values if v is not None]
    return math.fsum(values) / len(values) if values else None


def describe(rows):
    result = {}
    for task in EXPECTED_ROWS:
        subset = [r for r in rows if r["task"] == task]
        conditions = {}
        for name in VISION_CLASSES[task]:
            for noise in NOISES:
                selected = [r for r in subset if r["class_name"] == name and number(r["noise_level"]) == noise]
                entry = {"rows": len(selected), "subjects": len({r["subject_id"] for r in selected}),
                         "sources": len({r["source_id"] for r in selected})}
                for key, column in ENDPOINTS.items():
                    valid = [r for r in selected if r["valid_" + key]]
                    entry[key] = dict(n=len(valid), arithmetic_mean=mean([number(r[column]) for r in valid]),
                                     raw_finite_mean=mean([number(r[column]) for r in selected]))
                valid = [r for r in selected if r["valid_choice"]]
                entry["choice"] = dict(n=len(valid), accuracy=mean([float(integer(r["choice_vision"]) == integer(r["true_label_vision"])) for r in valid]),
                                       frequencies=dict(Counter(r["choice_class"] for r in valid)))
                conditions[name + "|" + str(noise)] = entry
        result[task] = dict(rows=len(subset), subjects=len({r["subject_id"] for r in subset}),
                           unique_sources=len({r["source_id"] for r in subset}),
                           unique_stimuli=len({r["stimulus_id"] for r in subset}),
                           usable={key:sum(bool(r["valid_" + key]) for r in subset) for key in ("choice", "DT", "RT", "C", "time_pair", "joint")},
                           confidence_zero=sum(number(r["confidence_0_100"]) == 0 for r in subset),
                           confidence_100=sum(number(r["confidence_0_100"]) == 100 for r in subset),
                           chronology_known=sum(r["historical_chronology_known"] for r in subset),
                           flags=dict(Counter(flag for r in subset for flag in r["preprocess_flags"].split("|") if flag)),
                           reasons=dict(Counter(flag for r in subset for flag in r["preprocess_reasons"].split("|") if flag)),
                           conditions=conditions)
    return result


def trajectory_inventory(rows, source_repo):
    """Metadata summaries only; do not duplicate raw trajectories or infer timing beyond cadence."""
    if source_repo is None:
        return dict(status="not_inspected", reason="Raw trajectory values are absent from the canonical trial CSV.")
    import numpy as np
    from scipy.io import loadmat
    source_repo = Path(source_repo).resolve(); files = []
    for name in sorted({r["source_file"] for r in rows}):
        path = (source_repo / name).resolve()
        if not path.is_relative_to(source_repo): raise ValueError("MAT source escaped the bound repository")
        entry = dict(relative_path=name, sha256=sha(path))
        try:
            content = loadmat(path, variable_names=["data"], simplify_cells=True).get("data", {})
            if not isinstance(content, dict): raise ValueError("Unexpected MATLAB data structure")
            entry["trial_order_field_present"] = "trialOrder" in content
            field = "mouseTrajectories" if "mouseTrajectories" in content else None
            entry["trajectory_field"] = field
            if field:
                raw = content[field]
                if isinstance(raw, np.ndarray) and raw.dtype == object: cells = list(raw.ravel())
                elif isinstance(raw, (list, tuple)): cells = list(raw)
                elif isinstance(raw, np.ndarray) and raw.ndim == 3: cells = list(raw)
                else: cells = [raw]
                samples = []; cadence = []; valid = 0; nonmonotone = 0
                for cell in cells:
                    arr = np.asarray(cell)
                    if arr.ndim != 2 or arr.shape[1] < 3 or not len(arr): continue
                    valid += 1; samples.append(len(arr)); t = arr[:, 2].astype(float)
                    diff = np.diff(t)
                    if np.any(diff < 0): nonmonotone += 1
                    cadence.extend(diff[(diff > 0) & np.isfinite(diff)].tolist())
                entry.update(cells=len(cells), nonempty_traces=valid,
                             median_samples=float(statistics.median(samples)) if samples else None,
                             median_positive_sample_interval_s=float(statistics.median(cadence)) if cadence else None,
                             nonmonotone_traces=nonmonotone)
            entry["status"] = "inspected"
        except Exception as exc:
            entry.update(status="unavailable", error=type(exc).__name__ + ": " + str(exc))
        files.append(entry)
    return dict(status="complete" if all(f["status"] == "inspected" for f in files) else "partial",
                files=len(files), fields_present=sum(bool(f.get("trajectory_field")) for f in files),
                nonempty_traces=sum(f.get("nonempty_traces", 0) for f in files), records=files)


def prepare(human_root, output, expected_cohort_sha256, source_repo=None):
    started = time.monotonic(); human_root = Path(human_root).resolve(); output = Path(output).resolve()
    if output.exists(): raise FileExistsError("Preserve existing preprocessing output: " + str(output))
    cohort_path = human_root / "cohort.json"; trials_path = human_root / "trials.csv"
    cohort_hash = sha(cohort_path); trials_hash = sha(trials_path)
    if cohort_hash != expected_cohort_sha256: raise ValueError("Cohort does not match the frozen human-fit reference")
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    if (cohort["source_commit"] != PINNED_ANALYSIS_COMMIT or cohort["trials_sha256"] != trials_hash
            or cohort["rows_per_task"] != EXPECTED_ROWS or cohort["time_unit"] != "seconds"
            or cohort["confidence_scale"] != [0, 100]): raise ValueError("Cohort identity, units or source binding differs")
    with trials_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream); fields = reader.fieldnames; rows = list(reader)
    if len(rows) != 25200: raise ValueError("Expected all25,200 original cohort rows")
    for task, count in EXPECTED_ROWS.items():
        part = [r for r in rows if r["task"] == task]; config = cohort["tasks"][task]
        subjects = set(config["development_subjects"] + config["holdout_subjects"])
        if len(part) != count or len(subjects) != 20 or {r["subject_id"] for r in part} != subjects:
            raise ValueError("Selected20-subject cohort changed")
    derived = derive_rows(rows)
    for raw, processed in zip(rows, derived):
        if any(processed[key] != raw[key] for key in fields): raise AssertionError("An original observed value changed")
    trajectories = trajectory_inventory(rows, source_repo)
    output.mkdir(parents=True)
    with (output / "trials.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(derived[0])); writer.writeheader(); writer.writerows(derived)
    # Preserve the selected cohort specification byte-for-byte as a source artifact.
    (output / "cohort_source.json").write_bytes(cohort_path.read_bytes())
    (output / "preprocessing_source.py").write_bytes(Path(__file__).read_bytes())
    write(output / "trajectory_inventory.json", trajectories)
    report = dict(schema="audited_minimal_pooled_human_data_v1", status="complete", input_cohort=str(cohort_path),
                  input_cohort_sha256=cohort_hash, input_trials=str(trials_path), input_trials_sha256=trials_hash,
                  source_commit=PINNED_ANALYSIS_COMMIT, original_rows=len(rows), original_columns=fields,
                  observed_values_changed=0, rows_physically_deleted=0, imputed_values=0,
                  conventional_RT_cutoff_applied=False, new_statistical_cutoffs_learned=False,
                  automatic_tail_exclusion=False, pipeline="preserve_all_observed_values_add_endpoint_masks_v1",
                  per_task=describe(derived), record_roles=dict(Counter(r["preprocess_record_role"] for r in derived)),
                  target_units=dict(DT="seconds", RT="seconds", C="0–100"),
                  primary_estimand="Arithmetic condition means; no log/median/winsorized substitution",
                  source_files_unchanged=(sha(cohort_path) == cohort_hash and sha(trials_path) == trials_hash),
                  trials_sha256=sha(output / "trials.csv"), trajectory_inventory_sha256=sha(output / "trajectory_inventory.json"),
                  trajectory_status=trajectories["status"], uncertainty="No model fitting or participant/image resampling performed here.",
                  chronology_caution="Do not infer temporal criterion drift from missing/identity-inferred trial order.",
                  historical_task_caution=cohort["timing_contract"], elapsed_seconds=time.monotonic()-started)
    if not report["source_files_unchanged"]: raise RuntimeError("Source data changed during preprocessing")
    write(output / "report.json", report)
    write(output / "manifest.json", dict(schema=report["schema"], status="complete", report_sha256=sha(output / "report.json"),
          trials_sha256=report["trials_sha256"], cohort_source_sha256=sha(output / "cohort_source.json"),
          trajectory_inventory_sha256=report["trajectory_inventory_sha256"], source_cohort=str(human_root),
          source_cohort_sha256=cohort_hash, source_trials_sha256=trials_hash, observed_values_changed=0,
          code_sha256=sha(__file__), code_snapshot="preprocessing_source.py", original_rows=len(rows)))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-cohort-sha256", required=True)
    parser.add_argument("--source-repo", type=Path)
    args = parser.parse_args(); result = prepare(**vars(args))
    print(json.dumps({key: result[key] for key in ("status", "original_rows", "observed_values_changed", "trajectory_status", "elapsed_seconds")}, indent=2))
