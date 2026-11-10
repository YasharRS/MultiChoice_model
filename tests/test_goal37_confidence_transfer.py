"""Synthetic confidence-transfer checks; no real human rows or fitting."""
from copy import deepcopy
import csv
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from tools import transfer_goal37_confidence as transfer


@pytest.fixture
def native(tmp_path):
    sources = [f"{name}/source{i}" for name in ("cow", "dog", "horse") for i in range(36)]
    train = [s for i,s in enumerate(sources) if i % 36 < 28]
    held = [s for i,s in enumerate(sources) if i % 36 >= 28]
    rows = []
    for source in sources:
        label = ("cow", "dog", "horse").index(source.split("/")[0])
        for noise in (.68, .74, .8, .86, .92):
            i = len(rows)
            rows.append(dict(task="3class", split="test_noisy", repeat=0, source_id=source, index=i,
                             noise_level=noise, label=label, choice=label, tie=False, timeout=False,
                             L_s=.3 + i/100000, gap_hz=10. + i/100, native_seed=2026110201,
                             slot=i % 20, expected_slot=i % 20, batch=i // 20,
                             physical_native_path=dict(ref="account/native", version=1, seed=2026110201,
                                                       slot=i % 20, batch=i // 20),
                             setting=dict(mapping_sha256=transfer.HEAD, gain=16., contrast=.25, window_ms=1000.),
                             threshold_hz=20., readout_rule="gated_sustained_same_winner", readout_dwell_ms=50.,
                             readout_gate_fraction=.25, readout_margin_hz=0.))
    path = tmp_path / "native.jsonl"
    def save():
        path.write_text("".join(json.dumps(row)+"\n" for row in rows), encoding="utf-8")
        return transfer.bind(path)
    return rows, dict(train_ids=train, validation_ids=held), save


def test_native_partition_only_uses_frozen_identity_metadata(native):
    rows, fold, save = native
    held = transfer.native_rows(save(), fold)
    assert len(held) == 120
    assert {r["source_id"] for r in held} == set(fold["validation_ids"])
    assert len(rows) == 540 and not set(fold["train_ids"]) & set(fold["validation_ids"])


@pytest.mark.parametrize("mutation", ["gain", "head", "seed", "repeat", "duplicate", "missing"])
def test_native_foreign_identity_or_coverage_rejected(native, mutation):
    rows, fold, save = native
    if mutation == "gain": rows[0]["setting"]["gain"] = 17
    elif mutation == "head": rows[0]["setting"]["mapping_sha256"] = "other"
    elif mutation == "seed": rows[0]["native_seed"] = 99
    elif mutation == "repeat": rows[0]["repeat"] = 1
    elif mutation == "duplicate": rows.append(deepcopy(rows[0]))
    else: rows.pop()
    with pytest.raises(ValueError): transfer.native_rows(save(), fold)


def feature_fixture(rows):
    values = np.linspace(1., 2., len(rows))
    proofs = []
    for i,r in enumerate(rows):
        if r["choice"] < 0:
            values[i] = np.nan
            proofs.append(dict(status="no_unique_decision_no_strength_report"))
        else:
            proofs.append(dict(status="strictly_past_actual_input", crossing_time_ms=50+1000*r["L_s"], input_start_ms=50.))
    return transfer.strength.StrengthFeatures(tuple(transfer.strength.native_key(r) for r in rows), values, tuple(proofs))


def test_saved_scale_prediction_matches_independent_formula_and_nested_M1(native, monkeypatch):
    rows = native[0][:20]
    rows[0].update(choice=-1, timeout=True)
    features = feature_fixture(rows)
    m1 = dict(status="converged", family="M1", theta=[.4, 1., -.5, .8], scales=dict(mean=[2., -1.], rms=[.5, .3]))
    m2 = dict(status="converged", family="M2_past_strength", theta=[.4, 1., -.5, 0., .8],
              scales=dict(mean=[2., -1., 1.3], rms=[.5, .3, .7]))
    monkeypatch.setattr(transfer.numeric, "scales", Mock(side_effect=AssertionError("no held scale fitting")))
    monkeypatch.setattr(transfer.strength, "fit", Mock(side_effect=AssertionError("no fitting")))
    p1 = transfer.locked_predictions(rows, features, m1)
    p2 = transfer.locked_predictions(rows, features, m2)
    np.testing.assert_allclose(p1, p2, rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(p2, transfer.independent_points(rows, features.values, m2), rtol=0, atol=1e-12, equal_nan=True)
    assert np.isnan(p1[0]).all() and np.isfinite(p1[1:]).all()
    assert np.nanmin(p1) >= 0 and np.nanmax(p1) <= 100


def test_held_evaluation_release_precedes_any_human_or_prediction_read(tmp_path, monkeypatch):
    reg = tmp_path / "reg.json"
    prep = tmp_path / "prep.json"
    review = tmp_path / "review.json"
    release = tmp_path / "release.json"
    transfer.write_json(reg, {})
    transfer.write_json(prep, {})
    transfer.write_json(review, dict(schema=transfer.REVIEW, status="verified_without_human_outcomes", registration=transfer.bind(reg),
                                    preparation=transfer.bind(prep), human_table_opened=False, held_human_outcomes_read=False,
                                    source=transfer.bind(Path(transfer.__file__))))
    transfer.write_json(release, dict(schema="goal37_locked_confidence_held_evaluation_authorization_v1", registration=transfer.bind(reg),
                                      input_review=transfer.bind(review), held_evaluation_authorized=False, new_fitting_authorized=False))
    monkeypatch.setattr(transfer, "load", lambda _: ({}, {}, {}, {}, {}, {}))
    reader = Mock(side_effect=AssertionError("no held outcomes before release"))
    monkeypatch.setattr(transfer, "read_held", reader)
    with pytest.raises(ValueError, match="Separate"):
        transfer.evaluate(reg, prep, review, release, tmp_path / "result.json")
    reader.assert_not_called()


def test_held_reader_filters_identity_before_parsing_and_keeps_invalid_rows(tmp_path, native):
    rows, fold, _ = native
    fields = ["task", "source_id", "subject_id", "noise_level", "decision_time_s", "reaction_time_s", "confidence_0_100",
              "true_label_vision", "choice_vision", "valid_choice", "valid_DT", "valid_RT", "valid_C"]
    path = tmp_path / "synthetic.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        bad = dict.fromkeys(fields, "DO_NOT_PARSE")
        bad.update(task="4class", source_id=fold["validation_ids"][0])
        writer.writerow(bad)
        for row in rows:
            if row["source_id"] not in fold["validation_ids"]: continue
            for subject in range(20):
                writer.writerow(dict(task="3class", source_id=row["source_id"], subject_id=str(subject), noise_level=row["noise_level"],
                    decision_time_s=.5, reaction_time_s=.8, confidence_0_100=50, true_label_vision=row["label"], choice_vision=row["label"],
                    valid_choice=True, valid_DT=False, valid_RT=True, valid_C=True))
    result = transfer.read_held(path, fold)
    assert len(result) == 2400 and all(r["valid_DT"] is False for r in result)


def test_correlation_reports_missing_or_constant_support_explicitly():
    assert transfer.correlation([1, 1, 1], [2, 3, 4]) == dict(n=3, rho=None)
    assert transfer.correlation([1, np.nan], [2, 3]) == dict(n=1, rho=None)
