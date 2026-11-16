"""Score measured Wang candidates on choice, DT, RT and confidence jointly."""

from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit, logit, rel_entr

from behavioral.pilot.observation import make_native, quadrature
from behavioral.research.goal32_native_objective import bind, bound
from behavioral.research.mean_confidence_transfer import scales as confidence_scales
from behavioral.research.pooled_observation import (
    FIELDS, _native_group, _pool, endpoint_valid, fit_staged, make_target,
)
from tools.kaggle_parallel_vision import now, state_lock, write_json
from tools.replay_wang_choice_only_objective import endpoints
from tools.score_goal47_direct_choices import FOCAL, REFERENCE, REFERENCE_SHA, compare, require
from tools.summarize_pooled_human_fit import learn_noimage, metrics_for_prediction, predict_noimage

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
STREAM_AUDIT = WORK / "pooled_human_fit_20261113_v47" / "confirmation_stream_audit_01.json"
BANK_SCHEMAS = {"joint_conv3_wang_native_bank_v1", "goal47_regional_timing_native_bank_v1"}
MODEL_VERSION = "bounded_causal_gap_time_mean_v1"
REPORT_FIELDS = {"choice_jsd": "choice_jsd", "accuracy_mae": "accuracy",
                 "DT_mean_mae_s": "DT", "RT_mean_mae_s": "RT", "C_mean_mae": "C"}
PHYSICAL_FIELDS = ("ref", "version", "batch", "slot", "seed")
READOUT_FIELDS = ("threshold_hz", "readout_gate_fraction", "readout_rule",
                  "readout_dwell_ms", "readout_margin_hz")
OUTCOME_FIELDS = ("choice", "tie", "timeout", "L_s", "gap_hz")
TOL = 1e-12
BOOTSTRAP_DRAWS = 1000


def checked_endpoint_file(ref):
    require(bind(ref["path"]) == ref, "Native endpoint digest differs")
    with Path(ref["path"]).open(encoding="utf-8-sig") as stream:
        return list(map(json.loads, stream))


def archive_subset(ref, sources, repeats):
    rows = {}
    for row in checked_endpoint_file(ref):
        if row["source_id"] in sources and row["repeat"] in repeats:
            key = row["index"], row["repeat"]
            require(key not in rows, "Ambiguous archived stimulus and repeat")
            rows[key] = row
    return rows


def validate_endpoints(ref, samples, repeats, task):
    rows, physical = {}, set()
    k = int(task[0])
    for row in checked_endpoint_file(ref):
        i = row["index"]
        key = i, row["repeat"]
        path = row["physical_native_path"]
        token = tuple(path[field] for field in PHYSICAL_FIELDS)
        sample = samples[i]
        require(key not in rows and token not in physical and row["task"] == task
                and row["source_id"] == sample["source_id"] and row["label"] == sample["label"]
                and row["noise_level"] == sample["noise_level"]
                and row["slot"] == path["slot"] and row["native_seed"] == path["seed"]
                and path["version"] == 1, "Duplicate or mismatched measured endpoint")
        require(type(row["choice"]) is int and type(row["tie"]) is bool and type(row["timeout"]) is bool
                and (0 <= row["choice"] < k and not (row["tie"] or row["timeout"])
                     or row["choice"] == -1 and row["tie"] != row["timeout"]),
                "Invalid choice, tie or timeout")
        if row["choice"] >= 0:
            require(np.isfinite(row["L_s"]) and row["L_s"] >= 0
                    and np.isfinite(row["gap_hz"]) and row["gap_hz"] >= 0,
                    "A unique choice requires measured latency and rate gap")
        physical.add(token)
        rows[key] = row
    require(set(rows) == {(i, repeat) for i in samples for repeat in repeats},
            "Native endpoints did not cover every locked image and requested repeat")
    return rows


def validate_pairs(reference, candidate, archive, streams):
    for key, baseline in reference.items():
        measured = candidate[key]
        base_path = baseline["physical_native_path"]
        comparable = OUTCOME_FIELDS + READOUT_FIELDS
        if key in archive:
            original = archive[key]
            require(base_path == original["physical_native_path"]
                    and all(baseline[field] == original[field] for field in comparable),
                    "Reference endpoint is not the archived protected response")
        if streams is not None:
            stream = streams[key]
            require((baseline["slot"], baseline["native_seed"]) == (stream["slot"], stream["seed"])
                    and (stream["cached_reference"] is None or base_path == stream["cached_reference"]),
                    "Confirmation stream differs from the prospective three-repeat audit")
        require(base_path != measured["physical_native_path"]
                and measured["paired_baseline_native_path"] == base_path
                and all(baseline[field] == measured[field] for field in (*READOUT_FIELDS, "slot", "native_seed")),
                "Candidate/reference readout or random streams differ")


def local_support(panel, task, phase):
    protocol = bound(panel["protocol"])
    fold = protocol["tasks"][task]["folds"]["source"][0]
    part = panel["tasks"][task]
    members = {phase: set(part[f"{phase}_sources"]) for phase in ("screen", "confirm")}
    allowed = set(fold["train_ids"])
    require(part["train_signature"] == fold["train_signature"] and not members["screen"] & members["confirm"]
            and members["screen"] | members["confirm"] <= allowed
            and not allowed & set(fold["validation_ids"]), "Source separation differs")
    support = set(part[f"{phase}_indices"])
    fixture = bound(part["fixture"])
    samples = {row["index"]: row for row in fixture["rows"] if row["index"] in support}
    scoring = members[phase]
    discovery = allowed - members["screen"] - members["confirm"]
    require(samples.keys() == support and {row["source_id"] for row in samples.values()} == scoring,
            "Phase panel has incomplete support")
    dataset = protocol["dataset"]
    trial_ref = dict(path=dataset["trials_path"], sha256=dataset["trials_sha256"])
    require(bind(trial_ref["path"]) == trial_ref, "Human TRAIN trial source changed")
    other, observed = [], []
    with Path(trial_ref["path"]).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["task"] != task:
                continue
            source = row["source_id"]
            if source in scoring:
                observed.append(row)
            elif source in discovery:
                other.append(row)
    keys = {(r["source_id"], r["noise_level"], r["label"]) for r in samples.values()}
    observed_keys = [(r["source_id"], float(r["noise_level"]), int(r["true_label_vision"])) for r in observed]
    require(Counter(observed_keys) == dict.fromkeys(keys, 20)
            and len({row["subject_id"] for row in observed}) == 20
            and len({(row["subject_id"], key) for row, key in zip(observed, observed_keys, strict=True)}) == len(observed),
            "Stimulus-by-person cohort changed")
    return samples, observed, other, discovery, fold, protocol["tasks"][task]["classes"]


def fit_observer(target, native):
    """Reuse the bounded mean time fit. Fit one monotone confidence readout."""
    timing = fit_staged(target, native, "histogram")
    require(timing["status"] == "converged", "The shared bounded time observer could not fit TRAIN")
    scale = confidence_scales(native)
    x = (np.column_stack((native.log_gap, native.log_latency)) - scale["mean"]) / scale["rms"]
    group, weights, total = _native_group(native)
    keep = np.isfinite(target.means["C"])
    require(keep.any() and (total[keep] > 0).all(), "Missing observed confidence condition in observer fitting")
    average = float(np.mean(target.means["C"][keep]))
    intercept = float(logit(np.clip(average / 100., 1e-4, 1. - 1e-4)))
    match = least_squares(
        lambda theta: (_pool(100. * expit(theta[0] + x @ theta[1:]), group, weights, total)[keep]
                       - target.means["C"][keep]) / 100.,
        [intercept, .1, -.1], bounds=([-10., 0., -5.], [10., 5., 0.]),
    )
    require(match.success and np.isfinite(match.x).all(), "Monotone confidence observer did not converge")
    return dict(version=MODEL_VERSION, theta=timing["theta"], confidence_theta=match.x.tolist(),
                confidence_scale=scale, native_paths=len(native.rows), human_rows=len(target.rows),
                effective_time_free_coefficients=2, confidence_free_coefficients=3)


def native_predictions(native, observer):
    x = (np.column_stack((native.log_gap, native.log_latency)) - observer["confidence_scale"]["mean"])
    x /= observer["confidence_scale"]["rms"]
    b = np.asarray(observer["confidence_theta"])
    confidence = 100. * expit(b[0] + x @ b[1:])
    z = quadrature(0)
    b = observer["theta"]
    dt = np.exp(native.log_latency + b[0]) * np.exp(b[1] * z[:, 0]).mean()
    rt = dt + np.exp(b[2] + b[3] * z[:, 1]).mean()
    return dict(DT=dt, RT=rt, C=confidence)


def native_metrics(target, native, observer):
    require(target.groups == native.groups, "Behavioral condition coverage differs")
    group, weights, total = _native_group(native)
    values = native_predictions(native, observer)
    means = {key: _pool(x, group, weights, total) for key, x in values.items()}
    details = dict(cont_means={key: [float(x) if np.isfinite(x) else None for x in q] for key, q in means.items()},
                   defined_native_groups=int((total > 0).sum()))
    available = all(np.isfinite(values[np.isfinite(target.means[key])]).all() for key, values in means.items())
    if available:
        details["metrics"] = metrics_for_prediction(target, dict(matrix=native.matrix, means=means))
    else:
        # A diagnostic MAE may be shown on covered cells but does not enter optimization.
        complete_means = {key: np.where(np.isfinite(x), x, target.means[key]) for key, x in means.items()}
        details["metrics"] = metrics_for_prediction(target, dict(matrix=native.matrix, means=complete_means))
        for key, field in (("DT", "DT_mean_mae_s"), ("RT", "RT_mean_mae_s"), ("C", "C_mean_mae")):
            valid = np.isfinite(target.means[key]) & np.isfinite(means[key])
            details["metrics"][field] = (
                float(np.mean(np.abs(target.means[key][valid] - means[key][valid]))) if valid.any() else None
            )
    details["all_observed_means_predicted"] = available
    return details


def objective_vector(reference, candidate, noimage, margins, guards, complete):
    require(all(np.isfinite(margins[key]) and margins[key] > 0 for key in REPORT_FIELDS.values()),
            "Original positive human–human margins are required")
    values, deltas = {}, {}
    for field, key in REPORT_FIELDS.items():
        values[field] = {
            name: None if arm[field] is None else float(arm[field] / margins[key])
            for name, arm in (("reference", reference), ("candidate", candidate), ("only_noise", noimage))
        }
        data = values[field]
        deltas[field] = (float(data["reference"] - data["candidate"])
                         if complete and data["candidate"] is not None and data["reference"] is not None else None)
    joint_gain = min(deltas.values()) if all(v is not None for v in deltas.values()) else None
    qualifiers = dict(guards, all_observed_means_predicted=complete,
                      all_five_improved=joint_gain is not None and joint_gain > TOL)
    within_human = complete and all(row["candidate"] <= 1. + TOL for row in values.values())
    beats_noise = complete and all(row["candidate"] < row["only_noise"] - TOL for row in values.values())
    return dict(objectives_human_human_scaled=values, normalized_gain=deltas, min_normalized_gain=joint_gain,
                passes_all_five_with_guards=all(qualifiers.values()), at_human_human_margins=within_human,
                beats_only_noise_all_five=beats_noise, guards=qualifiers,
                optimization_objectives={name: row["candidate"] if complete else None for name, row in values.items()},
                estimation_complete=complete)


def divide_or_nan(values, counts):
    return np.divide(values, counts, out=np.full_like(values, np.nan, dtype=float), where=counts > 0)


def bootstrap_errors(target, samples, natives, observer, margins, *, draws=BOOTSTRAP_DRAWS):
    """Resample matched sources and people with the same draws across all model arms."""
    k, groups = target.k, target.groups
    people = {person: i for i, person in enumerate(sorted({r["subject_id"] for r in target.rows}))}
    human = {(r["source_id"], r["noise_level"], r["subject_id"]): r for r in target.rows}
    models = {}
    for name, native in natives.items():
        values = np.full((len(native.rows), len(FIELDS)), np.nan)
        values[native.valid_indices] = np.column_stack(list(native_predictions(native, observer).values()))
        by_source = {}
        for row, fields in zip(native.rows, values, strict=True):
            key = row["source_id"], row["noise_level"]
            choice = row["choice"] if row["choice"] >= 0 else k + int(row["timeout"])
            by_source.setdefault(key, []).append((choice, fields))
        models[name] = by_source

    rng = np.random.default_rng(0)
    subject_weights = rng.multinomial(len(people), np.full(len(people), 1. / len(people)), size=draws)
    sources = {label: sorted({r["source_id"] for r in samples.values() if r["label"] == label})
               for label in range(k)}
    source_weights = {label: rng.multinomial(len(ids), np.full(len(ids), 1. / len(ids)), size=draws)
                      for label, ids in sources.items()}
    choice_arrays = {name: np.empty((draws, len(groups), k + 2)) for name in ("human", *natives)}
    continuous_arrays = {name: np.empty((draws, len(groups), len(FIELDS))) for name in choice_arrays}
    eye = np.eye(k + 2)

    for at, (noise, label) in enumerate(groups):
        ids = sources[label]
        weights = source_weights[label]
        choices = np.zeros((len(ids), len(people), k + 2))
        values = np.full((len(ids), len(people), len(FIELDS)), np.nan)
        for i, source in enumerate(ids):
            for person, j in people.items():
                row = human.get((source, noise, person))
                if row is None:
                    continue
                if endpoint_valid(row, "choice"):
                    choices[i, j] = eye[row["choice_vision"]]
                for index, (field, name) in enumerate(FIELDS.items()):
                    if endpoint_valid(row, field):
                        values[i, j, index] = row[name]
        subject_choices = np.einsum("di,ipk->dpk", weights, choices)
        subject_choices = divide_or_nan(subject_choices, subject_choices.sum(axis=-1, keepdims=True))
        subject_values = divide_or_nan(np.einsum("di,ipf->dpf", weights, np.nan_to_num(values)),
                                       np.einsum("di,ipf->dpf", weights, np.isfinite(values)))
        for array, subject_metric in ((choice_arrays, subject_choices), (continuous_arrays, subject_values)):
            denominator = np.einsum("dp,dpf->df", subject_weights, np.isfinite(subject_metric))
            numerator = np.einsum("dp,dpf->df", subject_weights, np.nan_to_num(subject_metric))
            array["human"][:, at] = divide_or_nan(numerator, denominator)
        for name, rows in models.items():
            source_choices, source_values, source_counts = [], [], []
            for source in ids:
                outputs = rows[source, noise]
                source_choices.append(eye[[response for response, _ in outputs]].mean(axis=0))
                predicted = np.asarray([fields for _, fields in outputs])
                source_values.append(np.nansum(predicted, axis=0) / len(outputs))
                source_counts.append(np.isfinite(predicted).mean(axis=0))
            choice_arrays[name][:, at] = weights @ np.asarray(source_choices) / len(ids)
            continuous_arrays[name][:, at] = divide_or_nan(weights @ np.asarray(source_values),
                                                           weights @ np.asarray(source_counts))

    labels = np.asarray([label for _, label in groups])
    h = choice_arrays["human"]
    target_values = continuous_arrays["human"]
    errors = {}
    for name in natives:
        proposed = choice_arrays[name]
        midpoint = .5 * (h + proposed)
        jsd = .5 * (rel_entr(h, midpoint) + rel_entr(proposed, midpoint)).sum(axis=-1).mean(axis=-1) / np.log(2.)
        accuracy = abs(h[:, np.arange(len(groups)), labels] - proposed[:, np.arange(len(groups)), labels]).mean(axis=-1)
        other = np.abs(target_values - continuous_arrays[name]).mean(axis=1)
        errors[name] = np.column_stack((jsd, accuracy, other))
    gains = (errors["reference"] - errors["candidate"]) / np.asarray(list(margins[k] for k in REPORT_FIELDS.values()))
    valid = np.isfinite(gains).all(axis=1)
    gains = gains[valid]
    details = dict(requested_draws=draws, complete_draws=int(valid.sum()),
                   scope="paired sources within class and participants, all matched repeat IDs retained; conditional on recorded streams")
    if len(gains):
        details["normalized_gain_95"] = {key: np.quantile(x, (.025, .975)).tolist()
                                         for key, x in zip(REPORT_FIELDS, gains.T, strict=True)}
        details["minimum_normalized_gain_95"] = np.quantile(gains.min(axis=1), (.025, .975)).tolist()
    return details


def commit(output, result):
    with state_lock(output):
        require(not output.exists(), "Preserve previous score")
        write_json(output, result)
    return bind(output)


def cache_key(panel, task, calibrator, archive_ref, discovery):
    return dict(panel=panel, task=task, scorer=calibrator, reference_archive=archive_ref,
                training_sources=sorted(discovery), model_version=MODEL_VERSION)


def shared_observer(target, reference, key, cache=None):
    if cache is None:
        return fit_observer(target, reference), None
    with state_lock(cache):
        if cache.exists():
            ref = bind(cache)
            payload = bound(ref)
            require(payload["key"] == key, "Shared observer cache identity changed")
            return payload["observer"], ref
        observer = fit_observer(target, reference)
        write_json(cache, dict(key=key, observer=observer))
    return observer, bind(cache)


def score(panel_path, bank_path, output, *, panel_digest=None, bank_digest=None, observer_cache=None):
    start = time.monotonic()
    panel_ref, bank_ref = bind(panel_path), bind(bank_path)
    require((panel_digest is None or panel_ref["sha256"] == panel_digest)
            and (bank_digest is None or bank_ref["sha256"] == bank_digest), "Registered input hash changed")
    panel, bank = bound(panel_ref), bound(bank_ref)
    task, phase = bank["task"], bank["phase"]
    require(bank["schema"] in BANK_SCHEMAS and bank["panel"] == panel_ref
            and panel["schema"] == "goal47_regional_timing_train_panel_v1"
            and panel["status"] == "locked_before_candidate_features" and panel["human_outcomes_opened"] is False
            and panel["context"] == "source_0" and phase in ("screen", "confirm") and task in FOCAL,
            "Independently verified bank and prospective source panel required")
    result = dict(schema="joint_conv3_wang_behavioral_score_v1", task=task, phase=phase, source=bind(__file__),
                  bank=bank_ref, panel=panel_ref, held_outcomes_read=False, human_fit_accepted=False)
    if bank["status"] != "verified" or bank["readout_eligible"] is not True:
        result.update(status=("nominal_control_ineligible" if bank["status"] == "verified"
                              else "technical_result_unscored"),
                      scientific_status=bank.get("scientific_status"), min_normalized_gain=None,
                      optimization_objectives={key: None for key in REPORT_FIELDS},
                      passes_all_five_with_guards=False, recorded_at=now())
        return commit(output, result)

    repeats = tuple(range(1 if phase == "screen" else 3))
    require(bank["native_repetitions_per_image"] == len(repeats), "Unexpected number of actual repeats")
    samples, observed, training, discovery, fold, classes = local_support(panel, task, phase)
    require(bank["native_data_paths"] == len(samples) * len(repeats), "Unexpected number of actual native paths")
    ref = validate_endpoints(bank["reference_endpoint"], samples, repeats, task)
    candidate = validate_endpoints(bank["candidate_endpoint"], samples, repeats, task)
    archive_ref = bound(dict(path=str(REFERENCE), sha256=REFERENCE_SHA))["tasks"][task]["endpoints"]
    archive = endpoints(archive_ref, task, fold)
    known = {(i, 0): row for i, row in archive.items()}
    streams = None
    if phase == "confirm":
        audit = bound(bind(STREAM_AUDIT))
        require(audit["panel"] == panel_ref and audit["status"] == "verified_archive_coverage",
                "Original audited confirmation streams required")
        stream = audit["tasks"][task]
        streams = {(row["index"], row["repeat"]): row for row in stream["matched_streams"]}
        extra_ref = stream["original_archives"]["extra"]
        known.update(archive_subset(extra_ref, {r["source_id"] for r in samples.values()}, (1, 2)))
        require(all(record["cached_reference"] is None or key in known for key, record in streams.items()),
                "Registered cached reference missing in native endpoint archive")

    validate_pairs(ref, candidate, known, streams)
    k = int(task[0])
    target = make_target(observed, k, norms=fold["norms"])
    train_target = make_target(training, k, norms=fold["norms"])
    reference_train = make_native([row for row in archive.values() if row["source_id"] in discovery], k)
    require(len(reference_train.rows) * 20 == len(training), "Observer TRAIN source coverage differs")
    common, cache = shared_observer(
        train_target, reference_train, cache_key(panel_ref, task, result["source"], archive_ref, discovery),
        cache=observer_cache,
    )
    natives = {name: make_native(list(rows.values()), k) for name, rows in (("reference", ref), ("candidate", candidate))}
    metrics = {name: native_metrics(target, native, common) for name, native in natives.items()}
    control = predict_noimage(learn_noimage(training, k), [g[0] for g in target.groups])
    noimage = metrics_for_prediction(target, control)
    choice = compare(target, natives["reference"].matrix, natives["candidate"].matrix,
                     control["matrix"], fold["human_human_margins"], True, FOCAL[task], classes)
    complete = all(row["all_observed_means_predicted"] for row in metrics.values())
    vector = objective_vector(metrics["reference"]["metrics"], metrics["candidate"]["metrics"], noimage,
                              fold["human_human_margins"], choice["guards"], complete)
    result.update(status=("measured_joint_objectives" if complete else "measured_incomplete_continuous_conditions"),
                  scope="source_0 TRAIN with screen and confirm source groups excluded from reference observer fitting",
                  noise_only_metrics=noimage, shared_observer=common, shared_observer_cache=cache,
                  arm_measurements=metrics, native_choice=choice,
                  observed_means={key: [float(x) if np.isfinite(x) else None for x in vals]
                                  for key, vals in target.means.items()},
                  image_count=len(samples), native_data_paths=len(candidate), actual_repeats_per_image=len(repeats),
                  human_observations=len(observed), observer_training_sources=len(discovery), panel_phase=phase,
                  original_reference_training_scope="Conditional on already fitted protected t11/W0 identities",
                  observers_refit_on_candidate=False, neural_readout_unchanged=True,
                  original_human_margins=fold["human_human_margins"], params=bank.get("parameters"),
                  reference_endpoint=bank["reference_endpoint"], candidate_endpoint=bank["candidate_endpoint"], **vector)
    if complete:
        result["paired_uncertainty"] = bootstrap_errors(
            target, samples, natives, common, fold["human_human_margins"],
        )
    result.update(recorded_at=now(), wall_seconds=time.monotonic() - start)
    return commit(output, result)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("panel", "bank", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--panel-sha")
    parser.add_argument("--bank-sha")
    parser.add_argument("--observer-cache", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.panel, args.bank, args.output, panel_digest=args.panel_sha,
                           bank_digest=args.bank_sha, observer_cache=args.observer_cache)))


if __name__ == "__main__":
    main()

