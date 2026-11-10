"""Synthetic native endpoint tests only; no behavioral outcomes or fits."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from behavioral.pilot.common import fingerprint
from tools import score_goal37_temporal as score


POLICY = dict(rule="gated_sustained_same_winner", threshold_hz=20., gate_fraction=.25, dwell_ms=50., margin_hz=0.)


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return score.bind(path)


@pytest.fixture
def native(tmp_path):
    selection = dict(rows=[dict(index=i, source_id=f"class{i // 50}/source{(i % 50) // 5}",
                               label=i // 50, noise_level=(.68, .74, .80, .86, .92)[i % 5], split="test_noisy")
                           for i in range(150)])
    parent = dict(mapping_sha256="frozen", circuit={"tau": 20}, contrast=.25)
    jobs, entries = [], []
    for shard in range(3):
        part = selection["rows"][shard * 50:(shard + 1) * 50]
        selected = dict(rows=part, table_sha256=fingerprint(part))
        job = dict(job=f"shard{shard}", temporal_contrast_spec=dict(pilot_selection=selected), temporal_contrast_requests=[])
        for multiplier in (1., .5):
            parameters = dict(early_multiplier=multiplier)
            key = fingerprint(dict(schema=score.INPUT_SCHEMA, task=score.TASK, context="source_0", parameters=parameters,
                                   support=selected["table_sha256"]))
            model = fingerprint(dict(parent=parent, early_multiplier=multiplier))
            job["temporal_contrast_requests"].append(dict(evaluation_key=key, parameters=parameters, model_identity=model))
            rows = []
            for item in part:
                i = item["index"]
                rows.append(dict(item, task="3class", repeat=0, choice=item["label"], tie=False, timeout=False,
                                 L_s=.3, gap_hz=10., slot=i % 20, expected_slot=i % 20, batch=i // 20,
                                 native_seed=2026110201, threshold_hz=20., readout_gate_fraction=.25,
                                 readout_rule=POLICY["rule"], readout_dwell_ms=50., readout_margin_hz=0.,
                                 physical_native_path=dict(ref=f"account{shard}/run", version=1, batch=i // 20,
                                                           slot=i % 20, seed=2026110201)))
            endpoint = tmp_path / (key + ".jsonl")
            spec = write_rows(endpoint, rows)
            entries.append(dict(job=job["job"], task="3class", context="source_0", candidate="tc-" + key[:14],
                                evaluation_key=key, parameters=parameters, endpoint_path=spec["path"], endpoint_sha256=spec["sha256"],
                                image_indices=[r["index"] for r in part], native_paths=50, native_repeats_per_image=1,
                                readout_eligible=True, full_presented_stimulus_coverage=False, final_R10_confirmation=False))
        jobs.append(job)
    return dict(bank=dict(candidates=entries), jobs=jobs, selection=selection, root=tmp_path, parent=parent)


def merge(native):
    return score.merge_shards(native["bank"], native["jobs"], native["selection"], native["root"], POLICY, native["parent"])


def test_merges_all_three_shards_per_fixed_model(native):
    result = merge(native)
    assert set(result) == {1., .5}
    assert all(len(p["rows"]) == len(p["streams"]) == 150 for p in result.values())
    assert all(len(p["shard_evaluations"]) == 3 for p in result.values())
    assert result[1.]["streams"] == result[.5]["streams"]


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "changed_model", "changed_parameter", "borrowed_endpoint", "changed_hash"])
def test_incomplete_or_unbound_shard_rejected(native, mutation):
    if mutation == "missing": native["bank"]["candidates"].pop()
    elif mutation == "duplicate": native["bank"]["candidates"].append(deepcopy(native["bank"]["candidates"][0]))
    elif mutation == "changed_model": native["jobs"][0]["temporal_contrast_requests"][0]["model_identity"] = "foreign"
    elif mutation == "changed_parameter": native["bank"]["candidates"][0]["parameters"] = {"early_multiplier": .2}
    elif mutation == "borrowed_endpoint": native["bank"]["candidates"][0]["endpoint_path"] = str(native["root"].parent / "other.jsonl")
    else: native["bank"]["candidates"][0]["endpoint_sha256"] = "0" * 64
    with pytest.raises(ValueError): merge(native)


def test_one_shard_failed_controls_disqualifies_whole_arm(native):
    next(e for e in native["bank"]["candidates"] if e["parameters"]["early_multiplier"] == .5)["readout_eligible"] = False
    result = merge(native)
    assert result[1.]["readout_eligible"] is True
    assert result[.5]["readout_eligible"] is False


def test_repeat_and_source_alignment_preserved(native):
    entry = native["bank"]["candidates"][0]
    path = Path(entry["endpoint_path"])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["noise_level"] = .99
    entry["endpoint_sha256"] = write_rows(path, rows)["sha256"]
    with pytest.raises(ValueError, match="physical stimulus"):
        merge(native)


@pytest.mark.parametrize("field,new", [("choice", 2), ("L_s", .300000000001), ("gap_hz", 10.000000000001)])
def test_identity_replay_is_exact_and_not_selected_on_human_curves(native, field, new):
    baseline = merge(native)[1.]
    previous = deepcopy(baseline["rows"])
    assert score.replay_identity(baseline["rows"], previous, baseline["streams"], baseline["streams"])["passed"]
    previous[0][field] = new
    result = score.replay_identity(baseline["rows"], previous, baseline["streams"], baseline["streams"])
    assert not result["passed"] and result["mismatches"] == [dict(index=0, fields=[field])]
    assert not score.replay_identity(baseline["rows"], previous, baseline["streams"], {})["stream_alignment_passed"]


def test_negative_or_technical_choice_result_writes_no_fit_observer_receipt(tmp_path, monkeypatch):
    fitter = Mock(side_effect=AssertionError("no fit authorized"))
    monkeypatch.setattr(score, "calibrate_and_verify", fitter)
    for i, status in enumerate(("verified_TRAIN_choice_screen", "technical_baseline_replay_rejected")):
        out = tmp_path / str(i)
        out.mkdir()
        result = dict(status=status, candidate=dict(eligible_for_matched_observer_fit=False))
        score.write_json(out / "choice_result.json", result)
        report = score.calibrate(result, [], {}, {}, {}, out)
        assert "J_reg" not in report
        assert (out / "observer_result.json").is_file()
    fitter.assert_not_called()


@pytest.mark.parametrize("invalid", ["reference", "candidate", None])
def test_observers_use_equal_contract_and_invalid_fits_have_no_score(tmp_path, monkeypatch, invalid):
    out = tmp_path / "score"
    out.mkdir()
    result = dict(status="verified_TRAIN_choice_screen", candidate=dict(eligible_for_matched_observer_fit=True))
    score.write_json(out / "choice_result.json", result)
    contract = tmp_path / "contract.json"
    score.write_json(contract, dict(unchanged=True))
    original = dict(original_observer_contract=score.bind(contract))
    calls = []
    def fit(train, rows, task, fold, folder, reg):
        calls.append((rows, reg))
        if invalid == "reference" or invalid == "candidate" and len(calls) == 2:
            raise ValueError("nonconverged synthetic attempt")
        return dict(objective=dict(total=1. if len(calls) == 1 else .9))
    monkeypatch.setattr(score, "calibrate_and_verify", fit)
    report = score.calibrate(result, [], {1.: dict(rows=["ref"]), .5: dict(rows=["candidate"])}, {}, original, out)
    assert len(calls) == (1 if invalid == "reference" else 2)
    assert all(call[1] == dict(unchanged=True) for call in calls)
    if invalid == "candidate": assert "J_reg" not in report["candidates"][0]
    elif invalid == "reference": assert report["status"] == "invalid_reference_fit"
    else: assert report["candidates"][0]["J_reg"] == .9


def test_baseline_replay_rejection_never_opens_human_outcomes(native, tmp_path, monkeypatch):
    merged = merge(native)
    old = deepcopy(merged[1.]["rows"])
    old[0]["choice"] = 2
    archived = tmp_path / "old.jsonl"
    control = dict(locked_readout=POLICY, archived_endpoint=write_rows(archived, old))
    registration, bank_path = tmp_path / "reg.json", tmp_path / "bank.json"
    score.write_json(registration, {})
    score.write_json(bank_path, native["bank"])
    monkeypatch.setattr(score, "load_inputs", lambda *args: ({}, native["bank"], native["jobs"], native["selection"],
                                                          {}, {}, {}, control, native["parent"]))
    outcomes = Mock(side_effect=AssertionError("held/human outcomes must not be opened"))
    monkeypatch.setattr(score, "own_rows", outcomes)
    out = tmp_path / "scored"
    result = score.score(registration, bank_path, out, with_calibration=True)
    assert result["status"] == "technical_baseline_replay_rejected"
    assert result["human_rows_parsed"] == 0 and result["held_human_outcomes_read"] is False
    assert result["images"] == 150 and (out / "observer_result.json").is_file()
    outcomes.assert_not_called()
