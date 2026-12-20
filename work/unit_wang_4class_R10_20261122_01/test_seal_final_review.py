"""Regression tests for the local seal. No native runs or project writes."""
import copy
import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest

spec = importlib.util.spec_from_file_location("seal", Path(__file__).with_name("seal_final_review.py"))
seal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seal)


@pytest.fixture(scope="module")
def actual():
    if "MADM_ROOT" not in seal.os.environ:
        pytest.skip("Requires MADM_ROOT with the original independent audit")
    return seal.prepare_review()


@pytest.fixture
def case(actual):
    return dict(policy=seal.load_current_policy(seal.REPO),
                evidence=copy.deepcopy(actual["evidence"]),
                guard=copy.deepcopy(actual["guard_review"]["guard_comparison"]),
                timeout=copy.deepcopy(actual["guard_review"]["timeout_variation"]))


def test_historical_replay(actual):
    original = seal.read(seal.OUT / "final_review.json")
    for key in ("descriptive_fourclass_final_fit_accepted", "optional_strong_statistical_support",
                "final_identity_sha256", "preferred_control_accuracy_percent", "endpoints"):
        assert actual[key] == original[key]


def test_upper_bound_is_optional(case):
    case["evidence"]["upper_one_sided_95"]["accuracy_mae"] = 0.08
    result = seal.assess_review(**case)
    assert result["descriptive_fourclass_final_fit_accepted"]
    assert not result["optional_strong_statistical_support"]
    assert result["support_label"] == "strong_statistical_support_not_established"


@pytest.mark.parametrize("metric", ["choice_JSD_bits", "max_response_bias", "tie_fraction", "timeout_fraction"])
def test_explained_change_is_reviewable(case, metric):
    row = case["guard"][metric]
    row.update(fresh_R10=row["previous_R3"] + .001, difference=.001)
    if metric == "timeout_fraction":
        case["timeout"].update(observed_increase_percentage_points=.1,
                              independent_bootstrap_delta_percentile95_pp=[.02, .15],
                              delta_interval_contains_zero=False)
    pending = seal.assess_review(**case)
    assert metric in pending["guard_review"]["pending_review"]
    assert not pending["descriptive_fourclass_final_fit_accepted"]
    pins = case["evidence"]["source_pins"]
    reviewed = dict(passed=True, reviewer="test reviewer", reviewed_at_utc="2026-01-01T00:00:00Z",
                    explanations={metric: "Synthetic variation reviewed against repeat uncertainty."},
                    independent_native_audit_sha256=pins["independent_native_audit"]["sha256"],
                    human_and_neural_uncertainty_sha256=pins["human_and_neural_uncertainty"]["sha256"])
    assert seal.assess_review(**case, review=reviewed)["descriptive_fourclass_final_fit_accepted"]
    reviewed["independent_native_audit_sha256"] = "0"*64
    with pytest.raises(ValueError, match="another run"):
        seal.assess_review(**case, review=reviewed)


def test_timeout_improvement_outside_interval(case):
    row = case["guard"]["timeout_fraction"]
    row.update(fresh_R10=row["previous_R3"] - .01, difference=-.01)
    case["timeout"].update(observed_increase_percentage_points=-1.,
                           independent_bootstrap_delta_percentile95_pp=[-1.5, -.8],
                           delta_interval_contains_zero=False)
    assert seal.assess_review(**case)["descriptive_fourclass_final_fit_accepted"]


@pytest.mark.parametrize("field,value", [
    ("guards_passed", False), ("repeat_ids", [0]*10), ("images", 719),
    ("uncertainty_reported", False), ("complete_coverage", False), ("verified_native_proof", False),
])
def test_mandatory_requirements(case, field, value):
    case["evidence"][field] = value
    assert not seal.assess_review(**case)["descriptive_fourclass_final_fit_accepted"]


@pytest.mark.parametrize("field,value", [("accuracy_mae", .09), ("accuracy_mae", -1),
                                         ("DT_mean_mae_s", .15), ("DT_mean_mae_s", float("nan"))])
def test_primary_error(case, field, value):
    case["evidence"]["metrics"][field] = value
    assert not seal.assess_review(**case)["descriptive_fourclass_final_fit_accepted"]


def test_ten_different_repeats():
    with pytest.raises(ValueError):
        seal.check_repeats([dict(repeat=0, eligible=True)] * 10, "eligible")


def test_required_coverage(case):
    case["timeout"]["each_R10_response_at_least95pct"] = False
    with pytest.raises(ValueError, match="coverage"):
        seal.assess_review(**case)


def test_non_strong_report_is_consistent(actual):
    read = seal.read
    def simulated(path):
        doc = read(path)
        if path.name == "uncertainty_policy_review.json":
            doc["intervals"]["combined_independent_human_and_neural"]["choice_MAE_pp"]["one_sided95_upper"] = 8.
        if path.name == "independent_raw_and_endpoint_audit.json":
            doc["controls"][0]["preferred_accuracy_percent"] = 95.
        return doc
    with patch.object(seal, "read", simulated):
        result = seal.prepare_review()
    assert result["descriptive_fourclass_final_fit_accepted"]
    assert not result["optional_strong_statistical_support"]
    assert result["preferred_control_accuracy_percent"] == 99.5
    assert "احراز نشد" in seal.persian_summary(result)


def test_no_invented_visual_inspection(actual):
    read = seal.read
    def incomplete(path):
        doc = read(path)
        if path.name == "independent_figure_QA.json":
            doc["visual_inspection_complete"] = False
        return doc
    with patch.object(seal, "read", incomplete):
        assert seal.prepare_review(assessment_only=True)["descriptive_fourclass_final_fit_accepted"]
        with pytest.raises(ValueError, match="visual inspection"):
            seal.prepare_review()


def test_delivery_without_strong_support_keeps_flags_consistent(actual, tmp_path, monkeypatch):
    # Exercise registration in a synthetic workspace. No project output is writable here.
    out = tmp_path / "out"
    (out / "figures").mkdir(parents=True)
    (out / "yasharrs_v1").mkdir()
    (out / "yasharrs_v1/complete_results.zip").write_bytes(b"test fixture")
    for name in ["PROJECT_DECISIONS.jsonl", "PROJECT_NOTES_FA.txt"]:
        (tmp_path / name).touch()
    monkeypatch.setattr(seal, "ROOT", tmp_path)
    monkeypatch.setattr(seal, "OUT", out)
    monkeypatch.setattr(seal.sys, "argv", ["seal_final_review.py"])
    result = copy.deepcopy(actual)
    result.update(optional_strong_statistical_support=False,
                  support_label="strong_statistical_support_not_established")
    result["policy_task_assessment"]["strong_statistical_support"] = False
    monkeypatch.setattr(seal, "prepare_review", lambda **kw: result)
    seal.main()
    pointer = seal.read(tmp_path / "WANG_FOURCLASS_FINAL_FIT_CURRENT.json")
    assert pointer["fourclass_final_fit_accepted"] and not pointer["optional_strong_support"]
    assert not seal.read(tmp_path / "PROJECT_DECISIONS.jsonl")["optional_strong_support"]
    assert "احراز نشد" in (out / "FINAL_REVIEW_FA.txt").read_text(encoding="utf-8")
    with seal.zipfile.ZipFile(pointer["review_and_figures_archive"]["path"]) as archive:
        assert archive.testzip() is None
        assert not seal.json.loads(archive.read("final_review.json"))["optional_strong_statistical_support"]


def test_failed_primary_never_written(case, tmp_path, monkeypatch):
    case["evidence"]["metrics"]["accuracy_mae"] = .09
    result = seal.assess_review(**case)
    monkeypatch.setattr(seal, "ROOT", tmp_path)
    monkeypatch.setattr(seal, "OUT", tmp_path)
    monkeypatch.setattr(seal.sys, "argv", ["seal_final_review.py"])
    monkeypatch.setattr(seal, "prepare_review", lambda **kw: result)
    assert seal.main() == 1
    assert not list(tmp_path.iterdir())
