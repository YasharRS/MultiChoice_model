"""Transfer locked K3 M2/M1 confidence reports without fitting or simulation.

register/prepare/review never open the human trial table. evaluate requires a
separate SHA-bound release after the independently sealed native-input review.
"""
from __future__ import annotations
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WORK = ROOT.parent / "work"
import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr
from behavioral.pilot.observation import make_native, balanced_weights, quadrature
from behavioral.research import incumbent_strength_observer as strength
from behavioral.research import mean_confidence_transfer as numeric
from behavioral.research.pooled_observation import make_target, endpoint_valid, _mae
from behavioral.research.population_gain_fit import metrics
from tools.fit_incumbent_strength_observer import ArchivedSchedules
from tools.protected_kinetic_api import bind, read, sha
from tools.kaggle_parallel_vision import write_json, state_lock
from tools.summarize_pooled_human_fit import predict_noimage

SCHEMA = "goal37_locked_K3_confidence_transfer_v1"
PREP = "goal37_locked_K3_confidence_native_preparation_v1"
REVIEW = "goal37_locked_K3_confidence_independent_input_review_v1"
HEAD = "9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591"
TRAIN = "c7a195f91c4bb112ed11280be60c8cbda40eaffb62c1cc2a8e6d403e74f8477d"
SOURCES = ("tools/transfer_goal37_confidence.py", "tools/fit_incumbent_strength_observer.py",
           "tools/review_incumbent_strength_inputs.py", "tools/review_incumbent_strength_fits.py",
           "behavioral/research/incumbent_strength_observer.py", "behavioral/research/mean_confidence_transfer.py",
           "behavioral/pilot/observation.py", "behavioral/research/pooled_observation.py",
           "behavioral/research/population_gain_fit.py", "tools/windows_artifact_inventory.py",
           "tools/review_synaptic_precision_readback.py", "tools/summarize_pooled_human_fit.py", "bridge/schedule.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(spec):
    require(bind(spec["path"]) == spec, "Locked artifact or source SHA changed")
    return Path(spec["path"]).resolve()


def bound(spec):
    return read(checked(spec))


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def fresh(path, value):
    path = Path(path).resolve()
    require(not path.exists(), "Preserve the prior registration or result")
    write_json(path, value)


def load(registration):
    reg = read(registration)
    require(reg["schema"] == SCHEMA and reg["task"] == "3class" and reg["context"] == "source_0"
            and reg["primary_family"] == "M2" and reg["secondary_family"] == "M1"
            and reg["native_paths"] == 540 and reg["TRAIN_images"] == 420 and reg["held_images"] == 120
            and reg["held_human_rows"] == 2400 and reg["new_fits"] == reg["new_neural_paths"] == 0,
            "Prospectively locked single-context confidence transfer required")
    for name, value in reg["source_sha256"].items():
        require(sha(ROOT / name) == value, "Registered confidence source changed")
    checked(reg["goal"])
    protocol, measurement, review, summary = [bound(reg[k]) for k in ("protocol", "measurement", "TRAIN_review", "TRAIN_summary")]
    fold = protocol["tasks"]["3class"]["folds"]["source"][0]
    require(fold["train_signature"] == TRAIN and len(fold["train_ids"]) == 84 and len(fold["validation_ids"]) == 24
            and not set(fold["train_ids"]) & set(fold["validation_ids"])
            and fold["train_rows"] == 8400 and fold["validation_rows"] == 2400,
            "Original source_0 ownership changed")
    require(measurement["status"] == "valid" and measurement["actual_native_objective"] is True
            and measurement["task"] == "3class" and measurement["context"] == "source_0"
            and measurement["actual_output_head_sha256"] == HEAD and measurement["original_TRAIN_signature"] == TRAIN
            and measurement["full_presented_native_images"] == 540 and measurement["ownTRAIN_native_paths"] == 420
            and measurement["held_human_outcomes_read"] is False and measurement["native_controls_eligible"] is True
            and all(measurement["choice_guards"].values()), "Exact previously qualified t11 native identity required")
    require(review["schema"] == "independent_goal34_incumbent_confidence_TRAIN_fit_review" and review["status"] == "verified"
            and review["summary"] == reg["TRAIN_summary"] and review["original_outer_held_used"] is False
            and summary["original_outer_held_used"] is False and review["registration"] == summary["registration"],
            "Independent original TRAIN-only observer review required")
    checked(review["source"])
    arms = {}
    for arm in ("candidate", "reference"):
        spec = reg["arms"][arm]
        require(spec["endpoint"] == measurement[arm + "_endpoint"]
                and spec["bank"] == measurement["native_bank" if arm == "candidate" else "reference_bank"]
                and review["arms"][arm]["selected"] == summary["arms"][arm]["selection"]["winner"] == "M2",
                "Both primary M2 families must be selected by the old five inner TRAIN folds")
        ledger = bound(summary["arms"][arm]["ledger"])
        require(ledger["status"] == "attempts_terminal" and ledger["original_outer_held_used"] is False,
                "Original observer worker is not terminal")
        models = {}
        for family in ("M1", "M2"):
            binding = summary["arms"][arm]["fullTRAIN"][family]["model"]
            require(binding == spec[family] == ledger["fullTRAIN"][family]["model"], "Locked fullTRAIN model differs")
            model = bound(binding)
            require(model["status"] == "converged" and model["family"] == ("M1" if family == "M1" else "M2_past_strength")
                    and model["held_evaluation_performed"] is False and model["observation_quadrature_points"] == 64,
                    "Invalid or foreign saved confidence model")
            if family == "M2":
                require(model["human_TRAIN_signature"] == TRAIN, "M2 learned on another TRAIN context")
            models[family] = model
        bank = bound(spec["bank"])
        require(bank["status"] == "verified", "Verified cached full native bank required")
        bound(bank["jobs_manifest"]); bound(bank["terminal_state"])
        noimage = bound(spec["noimage"])
        old = summary["arms"][arm]["fullTRAIN"]["M1"]["score"]
        noimage_means = predict_noimage(noimage, [g[0] for g in old["groups"]])["means"]["C"]
        require(abs(float(np.mean(np.abs(np.array(old["human"]) - noimage_means)))
                    - measurement["noimage"]["raw"]["C_mean_mae"]) <= 1e-9,
                "Saved no-image control differs from its original TRAIN result")
        arms[arm] = dict(spec=spec, bank=bank, models=models, noimage=noimage)
    require(arms["candidate"]["noimage"] == arms["reference"]["noimage"], "Matched original no-image controls differ")
    return reg, protocol, fold, measurement, summary, arms


def register(output, goal, destination):
    fit = WORK / "pooled_human_fit_20261105_v34/incumbent_strength_fit_01"
    summary = read(fit / "TRAIN_summary.json")
    measurement = WORK / "kaggle_parallel_vision/goal33-Ax-native-20261104t233000z/Ax_ownTRAIN_objectives/3class/wang-g33ax-3c-t11/result.json"
    data = read(measurement)
    value = dict(schema=SCHEMA, registered_at=datetime.now(timezone.utc).isoformat(), task="3class", context="source_0",
                 goal=bind(goal), protocol=bind(WORK / "pooled_human_fit_20261101/protocol_01.json"), measurement=bind(measurement),
                 TRAIN_summary=bind(fit / "TRAIN_summary.json"),
                 TRAIN_review=bind(WORK / "pooled_human_fit_20261105_v34/incumbent_strength_fit_TRAIN_review_01.json"),
                 primary_family="M2", secondary_family="M1", native_paths=540, TRAIN_images=420, held_images=120,
                 held_human_rows=2400, output_root=str(Path(destination).resolve()),
                 primary="Arithmetic mean numeric confidence by true class and noise, original TRAIN C margin; pooled mean descriptive.",
                 secondary=["noise-level curves", "correct/error means", "per-image confidence", "confidence versus neural/human times"],
                 frozen_selection="M2 for both arms, fixed by old five inner TRAIN folds; M1 is secondary, no held selection.",
                 limitations=["One source context, same-cohort adaptive internal conditional observer transfer, not whole-pipeline validation.",
                              "Native choices and DT/RT calibration unchanged; no full human-fit acceptance or new best-model promotion.",
                              "Unique-native-decision confidence is compared to all valid human confidence; omissions remain explicit.",
                              "64 fixed observation quadrature points are not independent neural repeats."],
                 required_evaluation_release="Separate root-issued SHA-bound authorization after independent input review.",
                 new_fits=0, new_neural_paths=0, raw_human_uploads=False, held_human_outcomes_read=False,
                 source_sha256={name: sha(ROOT / name) for name in SOURCES}, arms={})
    for arm in ("candidate", "reference"):
        value["arms"][arm] = dict(endpoint=data[arm + "_endpoint"],
                    bank=data["native_bank" if arm == "candidate" else "reference_bank"],
                    M1=summary["arms"][arm]["fullTRAIN"]["M1"]["model"],
                    M2=summary["arms"][arm]["fullTRAIN"]["M2"]["model"], noimage=bind(fit / arm / "fullTRAIN/noimage_TRAIN.json"))
    fresh(output, value)
    load(output)
    return value


def native_rows(spec, fold):
    path = checked(spec)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
    images, sources = set(), set(fold["train_ids"]) | set(fold["validation_ids"])
    for row in rows:
        p, s = row["physical_native_path"], row["setting"]
        require(row["task"] == "3class" and row["split"] == "test_noisy" and row["repeat"] == 0
                and row["source_id"] in sources and row["index"] not in images
                and p["version"] == 1 and p["seed"] == row["native_seed"] == 2026110201
                and p["batch"] == row["batch"] and p["slot"] == row["slot"] == row["expected_slot"]
                and s["mapping_sha256"] == HEAD and s["gain"] == 16. and s["contrast"] == .25
                and s["window_ms"] == 1000. and row["threshold_hz"] == 20.
                and row["readout_rule"] == "gated_sustained_same_winner" and row["readout_dwell_ms"] == 50.
                and row["readout_gate_fraction"] == .25 and row["readout_margin_hz"] == 0.,
                "Actual full native identity, streams, clock or readout changed")
        images.add(row["index"])
    require(len(rows) == len(images) == 540 and Counter(r["source_id"] for r in rows) == Counter({s: 5 for s in sources}),
            "All540 original noisy native paths required")
    require(all(r["source_id"].split("/")[0] == ("cow", "dog", "horse")[r["label"]] for r in rows)
            and Counter((r["noise_level"], r["label"]) for r in rows)
            == Counter({(n, c): 36 for n in (.68, .74, .8, .86, .92) for c in range(3)}),
            "Original class ordering or five-noise support differs")
    held = sorted([r for r in rows if r["source_id"] in fold["validation_ids"]], key=lambda r: r["index"])
    require(len(held) == 120, "All120 original source-held native paths required")
    return held


def locked_predictions(rows, features, model):
    native = make_native(rows, 3)
    if model["family"] == "M1":
        points = numeric.point_predictions(native, model)
        # Reconstruct dispersion points, preserving the original Sobol nodes.
        x = np.column_stack((native.log_gap, native.log_latency))
    else:
        require(model["family"] == "M2_past_strength", "Foreign confidence family")
        strength._validate_theta(model["theta"])
        x = np.column_stack((native.log_gap, native.log_latency, strength._strength(native, features)))
        points = None
    x = (x - np.asarray(model["scales"]["mean"])) / np.asarray(model["scales"]["rms"])
    theta = np.asarray(model["theta"])
    values = 100. * expit((theta[0] + x @ theta[1:-1])[:, None] + theta[-1] * quadrature(0)[None, :, 2])
    if points is not None:
        np.testing.assert_allclose(points, values.mean(axis=1), rtol=0, atol=1e-12)
    output = np.full((len(rows), 64), np.nan)
    output[native.valid_indices] = values
    return output


def prepare(registration, output):
    reg, protocol, fold, measurement, summary, arms = load(registration)
    output = Path(output).resolve()
    require(output == Path(reg["output_root"]) / "native_preparation_01", "Registered preparation destination required")
    intent = output.with_suffix(".intent.json")
    with state_lock(intent):
        require(not output.exists() and not intent.exists(), "Preserve or reconcile prior preparation")
        write_json(intent, dict(status="started", registration=bind(registration), human_table_opened=False))
        output.mkdir(parents=True)
    started, cpu, prepared, streams = time.monotonic(), time.process_time(), {}, None
    for arm, spec in arms.items():
        rows = native_rows(spec["spec"]["endpoint"], fold)
        keys = {r["index"]: (r["source_id"], r["noise_level"], r["label"], r["slot"], r["native_seed"]) for r in rows}
        require(streams is None or keys == streams, "Candidate/reference image and random-stream support differs")
        streams = keys
        provider = ArchivedSchedules(spec["bank"])
        for row in rows:
            if row["choice"] < 0:
                provider(row)
        features = strength.build_features(rows, provider)
        arrays = dict(strength=features.values)
        arrays.update({family: locked_predictions(rows, features, model) for family, model in spec["models"].items()})
        np.savez_compressed(output / (arm + "_predictions.npz"), **arrays)
        write_json(output / (arm + "_native.json"), rows)
        write_json(output / (arm + "_input_proofs.json"), dict(keys=list(features.keys), proofs=list(features.proofs), artifacts=provider.artifacts))
        prepared[arm] = dict(native=bind(output / (arm + "_native.json")), predictions=bind(output / (arm + "_predictions.npz")),
                             input_proofs=bind(output / (arm + "_input_proofs.json")), native_paths=120,
                             unique_decisions=sum(r["choice"] >= 0 for r in rows), validated_batches=len(provider.artifacts))
        print(json.dumps(dict(status="locked_native_reports_prepared", arm=arm, native_paths=120)), flush=True)
    result = dict(schema=PREP, status="prepared_without_human_outcomes", registration=bind(registration), source=bind(__file__), arms=prepared,
                  primary_family="M2", secondary_family="M1", frozen_scales_reused=True, human_table_opened=False,
                  held_human_outcomes_read=False, new_fits=0, new_neural_paths=0, goal_complete=False,
                  actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-started)
    write_json(output / "preparation.json", result)
    write_json(intent, dict(status=result["status"], preparation=bind(output / "preparation.json")))
    return result


def independent_points(rows, values, model):
    valid = np.array([i for i, row in enumerate(rows) if row["choice"] >= 0])
    width = 3 if model["family"] == "M2_past_strength" else 2
    x = np.array([[np.log1p(rows[i]["gap_hz"]), np.log(max(rows[i]["L_s"], .0001)), values[i]][:width] for i in valid])
    standardized = (x - np.array(model["scales"]["mean"])) / np.array(model["scales"]["rms"])
    t = np.array(model["theta"])
    log_odds = t[0] + np.sum(standardized * t[1:-1], axis=1)
    z = quadrature(0)[:, 2]
    output = np.full((len(rows), 64), np.nan)
    output[valid] = 100. / (1. + np.exp(-(log_odds[:, None] + t[-1] * z)))
    return output


def review(registration, preparation, output):
    reg, protocol, fold, measurement, summary, arms = load(registration)
    prep = read(preparation)
    require(prep["schema"] == PREP and prep["status"] == "prepared_without_human_outcomes"
            and prep["registration"] == bind(registration) and prep["human_table_opened"] is False
            and prep["held_human_outcomes_read"] is False and prep["new_fits"] == 0,
            "Frozen outcome-free preparation required")
    checked(prep["source"])
    require(not Path(output).exists(), "Preserve independent input review")
    started, cpu, reports = time.monotonic(), time.process_time(), {}
    edges = np.rint(np.linspace(50., 1050., 31) / .1).astype(int)
    ticks = np.arange(edges[0], edges[-1]); bins = np.searchsorted(edges[1:], ticks, side="right")
    for arm, record in prep["arms"].items():
        rows, proof = bound(record["native"]), bound(record["input_proofs"])
        require(rows == native_rows(arms[arm]["spec"]["endpoint"], fold), "Prepared paths changed")
        with np.load(checked(record["predictions"]), allow_pickle=False) as npz:
            saved = {k: npz[k].copy() for k in npz.files}
        require(set(saved) == {"strength", "M1", "M2"} and saved["strength"].shape == (120,)
                and proof["keys"] == [strength.native_key(r) for r in rows], "Frozen feature/key geometry differs")
        values = np.full(120, np.nan); cache, identifier = None, None; maximum = 0.
        for i, row in enumerate(rows):
            path = row["physical_native_path"]
            name = path["ref"] + ":" + str(path["batch"])
            artifact = proof["artifacts"][name]
            if identifier != name:
                for spec in artifact.values():
                    if isinstance(spec, dict) and "sha256" in spec:
                        checked(spec)
                meta = bound(artifact["batch"])
                with np.load(artifact["activity"]["path"], allow_pickle=False) as npz:
                    cache = meta, npz["input_evidence"].copy(), float(npz["gain_hz"]), npz["time_ms"].copy()
                with np.load(artifact["selected_readout"]["path"], allow_pickle=False) as npz:
                    selected = {k: npz[k].copy() for k in npz.files}
                identifier = name
            meta, evidence, gain, clock = cache
            slot = path["slot"]; item = meta["items"][slot]
            require(path["batch"] == meta["index"] and path["seed"] == meta["native_seed"]
                    and slot in meta["valid_slots"] and all(item[k] == row[k] for k in ("source_id", "noise_level", "label", "repeat", "index"))
                    and all(selected[k][slot].item() == row[k] for k in ("choice", "tie", "timeout")), "Independent archived slot mismatch")
            if row["choice"] < 0:
                require(np.isnan(saved["strength"][i]) and proof["proofs"][i]["status"] == "no_unique_decision_no_strength_report",
                        "Omission received a confidence report")
                continue
            crossing = float(selected["crossing_time_ms"][slot])
            np.testing.assert_allclose(crossing, 50. + 1000. * row["L_s"], atol=1e-8, rtol=0)
            np.testing.assert_allclose(selected["confidence_rate_gap_hz"][slot], row["gap_hz"], atol=1e-8, rtol=0)
            stop = min(int(round(crossing / .1)), edges[-1])
            exposure = np.maximum(0, np.minimum(edges[1:], stop) - edges[:-1])
            values[i] = 0. if stop <= edges[0] else np.log1p(np.sum(evidence[slot].sum(axis=1) * exposure) * gain / exposure.sum())
            maximum = max(maximum, abs(values[i] - saved["strength"][i]))
            require(abs(values[i] - saved["strength"][i]) <= 1e-12, "Independent strictly-past strength differs")
            program = np.zeros((30000, 3), dtype=np.float64); program[ticks] = evidence[slot, bins] * gain
            require(digest(program) == proof["proofs"][i]["actual_sensory_schedule_float64_sha256"]
                    and digest(clock) == proof["proofs"][i]["actual_time_ms_float64_sha256"], "Independent full schedule/clock hash differs")
        for family, model in arms[arm]["models"].items():
            np.testing.assert_allclose(saved[family], independent_points(rows, values, model), atol=1e-12, rtol=0, equal_nan=True)
            require(np.isnan(saved[family][[i for i,r in enumerate(rows) if r["choice"] < 0]]).all(), "Synthetic omission confidence")
        reports[arm] = dict(native_paths=120, unique_decisions=record["unique_decisions"], maximum_strength_error=maximum,
                            locked_models={f: reg["arms"][arm][f] for f in ("M1", "M2")}, independent_predictions_verified=True)
    result = dict(schema=REVIEW, status="verified_without_human_outcomes", registration=bind(registration), preparation=bind(preparation),
                  source=bind(__file__), arms=reports, native_paths=240, human_table_opened=False, held_human_outcomes_read=False,
                  new_fits=0, new_neural_paths=0, human_fit_accepted=False, goal_complete=False,
                  actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-started)
    fresh(output, result)
    return result


def read_held(path, fold):
    """Filter task/source identity before parsing any behavioral outcome."""
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for raw in csv.DictReader(stream):
            if raw["task"] != "3class" or raw["source_id"] not in set(fold["validation_ids"]):
                continue
            row = dict(raw)
            for name in ("decision_time_s", "reaction_time_s", "confidence_0_100", "noise_level"):
                row[name] = float(row[name]) if row[name] else float("nan")
            for name in ("true_label_vision", "choice_vision"):
                row[name] = int(row[name]) if row[name] else -1
            for name in ("valid_choice", "valid_DT", "valid_RT", "valid_C"):
                require(row[name] in ("True", "False"), "Original validity flags required")
                row[name] = row[name] == "True"
            rows.append(row)
    require(len(rows) == 2400 and len({r["subject_id"] for r in rows}) == 20
            and Counter(r["source_id"] for r in rows) == Counter({s: 100 for s in fold["validation_ids"]}),
            "Original all20people/120image held support required")
    return rows


def group_mean(rows, values, human, predicate=lambda r: True):
    selected = [(r, v) for r, v in zip(rows, values) if predicate(r) and np.isfinite(v)]
    if not selected:
        return None
    return float(np.average([v for r,v in selected], weights=balanced_weights([r for r,v in selected], human)))


def correlation(x, y):
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 3 or len(set(np.asarray(x)[good])) < 2 or len(set(np.asarray(y)[good])) < 2:
        return dict(n=int(good.sum()), rho=None)
    return dict(n=int(good.sum()), rho=float(spearmanr(np.asarray(x)[good], np.asarray(y)[good]).statistic))


def evaluate(registration, preparation, input_review, authorization, output):
    reg, protocol, fold, measurement, summary, arms = load(registration)
    prep, proof, release = read(preparation), read(input_review), read(authorization)
    require(proof["schema"] == REVIEW and proof["status"] == "verified_without_human_outcomes"
            and proof["registration"] == bind(registration) and proof["preparation"] == bind(preparation)
            and proof["human_table_opened"] is False and proof["held_human_outcomes_read"] is False,
            "Independently sealed input and locked predictions required before evaluation")
    checked(proof["source"])
    require(release["schema"] == "goal37_locked_confidence_held_evaluation_authorization_v1"
            and release["registration"] == bind(registration) and release["input_review"] == bind(input_review)
            and release["held_evaluation_authorized"] is True and release["new_fitting_authorized"] is False,
            "Separate post-review release required before held human outcomes")
    require(not Path(output).exists(), "Preserve the first locked held evaluation")
    # Revalidate every cached prediction before opening the original human table.
    saved = {}
    for arm, spec in prep["arms"].items():
        native = bound(spec["native"])
        require(native == native_rows(arms[arm]["spec"]["endpoint"], fold), "Native held cache changed")
        with np.load(checked(spec["predictions"]), allow_pickle=False) as npz:
            saved[arm] = (native, {name: npz[name].copy() for name in ("M1", "M2")})
    trials = protocol["dataset"]
    require(sha(trials["trials_path"]) == trials["trials_sha256"], "Original behavioral table changed")
    human = read_held(trials["trials_path"], fold)
    target = make_target(human, 3, norms=fold["norms"])
    require(len(target.rows) == 2400, "No outcome-driven removal is allowed")
    human_C = np.array([r["confidence_0_100"] if endpoint_valid(r, "C") else np.nan for r in human])
    results = {}
    for arm, (rows, predictions) in saved.items():
        native = make_native(rows, 3)
        require(native.groups == target.groups, "Original class/noise groups differ")
        curves, secondary = {}, {}
        for family, points in predictions.items():
            means = np.array([points[i].mean() if rows[i]["choice"] >= 0 else np.nan for i in range(120)])
            cells = np.array([group_mean(rows, means, False, lambda r, g=g: (r["noise_level"], r["label"]) == g) for g in target.groups], float)
            error = _mae(target.means["C"], cells, fold["human_human_margins"]["C"])
            curves[family] = dict(status="valid_complete_means" if not error["missing_model_groups"] else "incomplete_unique_decision_support",
                                  raw_C_MAE=error["raw"] if not error["missing_model_groups"] else None,
                                  original_margin_scaled=error["standardized"] if not error["missing_model_groups"] else None,
                                  missing_model_groups=error["missing_model_groups"], model=[float(v) if np.isfinite(v) else None for v in cells],
                                  pooled_model_C=group_mean(rows, means, False), pooled_human_C=group_mean(human, human_C, True))
            conditional = []
            for noise in sorted({r["noise_level"] for r in rows}):
                for correct in (False, True):
                    hm = group_mean(human, human_C, True, lambda r: r["noise_level"] == noise and endpoint_valid(r, "choice")
                                    and (r["choice_vision"] == r["true_label_vision"]) == correct)
                    mm = group_mean(rows, means, False, lambda r: r["noise_level"] == noise and r["choice"] >= 0
                                    and (r["choice"] == r["label"]) == correct)
                    conditional.append(dict(noise=noise, correct=correct, human_C=hm, model_C=mm,
                                            available=hm is not None and mm is not None))
            image_C, image_DT, image_RT = [], [], []
            for row in rows:
                matched = [r for r in human if r["source_id"] == row["source_id"] and r["noise_level"] == row["noise_level"]]
                for name, field, destination in (("C", "confidence_0_100", image_C), ("DT", "decision_time_s", image_DT), ("RT", "reaction_time_s", image_RT)):
                    valid = [r[field] for r in matched if endpoint_valid(r, name)]
                    destination.append(float(np.mean(valid)) if valid else np.nan)
            secondary[family] = dict(correct_error=conditional,
                image_confidence_association=correlation(means, image_C),
                model_C_vs_human_image_mean_DT=correlation(means, image_DT), model_C_vs_human_image_mean_RT=correlation(means, image_RT),
                model_C_vs_native_neural_latency=correlation(means, [r["L_s"] if r["choice"] >= 0 else np.nan for r in rows]),
                image_C_MAE_unique_covered_only=float(np.nanmean(np.abs(means - image_C))) if np.isfinite(means).any() else None,
                unique_image_coverage=int(np.isfinite(means).sum()), no_confidence_imputed_for_omissions=True)
        noimage = predict_noimage(arms[arm]["noimage"], [g[0] for g in target.groups])["means"]["C"]
        results[arm] = dict(confidence=curves, secondary=secondary, choice_metrics_unchanged=metrics(target.matrix, native.matrix, 3),
                           noimage_C_MAE=float(np.mean(np.abs(target.means["C"] - noimage))), noimage_model=noimage.tolist(),
                           ties=sum(r["tie"] for r in rows), omissions=sum(r["timeout"] for r in rows))
    result = dict(schema="goal37_locked_K3_confidence_held_comparison_v1", status="locked_single_context_evaluated", registration=bind(registration),
                  preparation=bind(preparation), input_review=bind(input_review), release=bind(authorization), source=bind(__file__),
                  human_rows=2400, participants=20, images=120, native_repeats=1, groups=[list(g) for g in target.groups],
                  human_C=target.means["C"].tolist(), arms=results, primary_family="M2", secondary_family="M1", new_selection=False,
                  held_human_outcomes_read=True, new_fits=0, new_neural_paths=0, DT_RT_models_changed=False,
                  same_cohort_adaptive_conditional_transfer=True, whole_pipeline_validation=False,
                  human_fit_accepted=False, best_model_replaced=False, goal_complete=False)
    fresh(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("register")
    p.add_argument("--registration", type=Path, required=True); p.add_argument("--goal", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    for action in ("prepare", "review", "evaluate"):
        p = sub.add_parser(action)
        p.add_argument("--registration", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
        if action != "prepare": p.add_argument("--preparation", type=Path, required=True)
        if action == "evaluate":
            p.add_argument("--input-review", type=Path, required=True); p.add_argument("--authorization", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "register": result = register(args.registration, args.goal, args.output_root)
    elif args.action == "prepare": result = prepare(args.registration, args.output)
    elif args.action == "review": result = review(args.registration, args.preparation, args.output)
    else: result = evaluate(args.registration, args.preparation, args.input_review, args.authorization, args.output)
    print(json.dumps(dict(status=result.get("status", "registered"), new_fits=0, new_neural_paths=0,
                          held_human_outcomes_read=result.get("held_human_outcomes_read", False))))
