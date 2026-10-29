import json
import warnings

import joblib
import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC as RealLinearSVC

from vision import evaluation


def example(classes=3):
    rng = np.random.default_rng(17)
    y = np.repeat(np.arange(classes), 8)
    features = np.eye(classes)[y] * 3 + rng.normal(0, .03, (len(y), classes))
    x = np.repeat(features[:, None, :], 2, axis=1).astype(np.float32)
    test_y = np.repeat(np.arange(classes), 2)
    test = np.repeat((np.eye(classes)[test_y] * 3)[:, None, :], 2, axis=1).astype(np.float32)
    return x, y, test, test_y, np.array([f"source_{i}" for i in range(len(y))])


@pytest.mark.parametrize("classes", [3, 4])
def test_clean_and_noisy_reports_use_independent_class_count(tmp_path, classes):
    x, y, test, test_y, groups = example(classes)
    output = tmp_path / str(classes)
    report = evaluation.evaluate_representation(
        x, y, {"test_clean": (test, test_y, np.zeros(len(test))),
               "test_noisy": (test * .4, test_y, np.full(len(test), .68))},
        [f"class_{i}" for i in range(classes)], output, groups,
        prefixes=(1, 2), svm_c_grid=(.1,), cv_folds=2, svm_iterations=(1000, 5000),
    )
    for probe in report["probes"].values():
        assert probe["status"] == "validated"
        assert set(probe["evaluations"]) == {"test_clean", "test_noisy"}
        assert np.asarray(probe["evaluations"]["test_clean"]["confusion_matrix"]).shape == (classes, classes)
        assert probe["evaluations"]["test_clean"]["accuracy"] == 1
    assert len(report["temporal"]) == 2
    prefix_model = joblib.load(output / "temporal" / "prefix_01" / "model.joblib")
    assert all(estimator.coef_.shape[1] == classes for estimator in prefix_model.estimators_)
    assert (output / "legacy_lr" / "accuracy_by_noise.png").is_file()
    assert (output / "latency_bin_decoding.png").is_file()
    json.loads((output / "report.json").read_text())


def test_scaler_fits_training_rows_only(tmp_path):
    x, y, test, test_y, groups = example()
    test = test + 10000  # An accidental train+test scaler fit is easy to detect.
    report = evaluation.evaluate_representation(
        x, y, {"test_clean": (test, test_y, np.zeros(len(test)))},
        ["a", "b", "c"], tmp_path, groups, svm_c_grid=(.1,), cv_folds=2,
        svm_iterations=(1000, 5000), run_temporal=False,
    )
    assert report["probes"]["linear_svm"]["status"] == "validated"
    svm = joblib.load(tmp_path / "linear_svm" / "model.joblib")
    np.testing.assert_allclose(svm["scaler"].mean_, x.reshape(len(x), -1).mean(axis=0), atol=1e-6)
    for fold in report["probes"]["linear_svm"]["cross_validation"]["splits"]:
        assert not set(groups[fold["train_indices"]]).intersection(groups[fold["validation_indices"]])


def test_nonconverged_svm_is_not_validated_or_selected(tmp_path, monkeypatch):
    class AlwaysWarn(RealLinearSVC):
        def fit(self, *args, **kwargs):
            result = super().fit(*args, **kwargs)
            warnings.warn("deliberately unconverged", ConvergenceWarning)
            return result

    monkeypatch.setattr(evaluation, "LinearSVC", AlwaysWarn)
    x, y, test, test_y, groups = example()
    report = evaluation.evaluate_representation(
        x, y, {"test_clean": (test, test_y, np.zeros(len(test)))}, ["a", "b", "c"],
        tmp_path, groups, svm_c_grid=(.1,), cv_folds=2, svm_iterations=(100, 200), run_temporal=False,
    )
    assert report["probes"]["legacy_lr"]["status"] == "validated"
    svm = report["probes"]["linear_svm"]
    assert svm["status"] == "failed"
    attempts = svm["cross_validation"]["candidates"][0]["folds"][0]["fit_attempts"]
    assert [a["max_iter"] for a in attempts] == [100, 200]
    assert all(not a["valid"] and a["convergence_warnings"] for a in attempts)
    assert not (tmp_path / "linear_svm" / "model.joblib").exists()


def test_zero_features_are_counted_in_accuracy():
    metrics = evaluation.classification_metrics(
        np.array([0, 1, 2]), np.array([0, 0, 0]), np.zeros((3, 3)),
        np.zeros((3, 2, 3)), ["a", "b", "c"],
    )
    assert metrics["accuracy"] == pytest.approx(1 / 3)
    assert metrics["zero_feature_fraction"] == 1
    assert metrics["confusion_matrix"] == [[1, 0, 0], [1, 0, 0], [1, 0, 0]]


def test_feature_geometry_or_invalid_values_fail_before_fitting(tmp_path):
    x, y, test, test_y, groups = example()
    bad = test.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        evaluation.evaluate_representation(x, y, {"test": (bad, test_y, np.zeros(len(test)))},
                                            ["a", "b", "c"], tmp_path, groups)


def test_smaller_c_wins_exact_validation_tie():
    x, y, _, _, groups = example()
    model, report = evaluation._select_svm(x.reshape(len(x), -1), y, groups,
                                          (.3, .1), 2, 0, (1000, 5000))
    assert model is not None
    assert report["selected_C"] == .1


def test_missing_source_groups_fail_svm_without_invalidating_lr(tmp_path):
    x, y, test, test_y, _ = example()
    groups = np.array([f"only_one_group_for_class_{label}" for label in y])
    report = evaluation.evaluate_representation(
        x, y, {"test_clean": (test, test_y, np.zeros(len(test)))}, ["a", "b", "c"],
        tmp_path, groups, svm_c_grid=(.1,), cv_folds=2, run_temporal=False,
    )
    assert report["probes"]["legacy_lr"]["status"] == "validated"
    assert report["probes"]["linear_svm"]["status"] == "failed"
    assert "independent source groups" in report["probes"]["linear_svm"]["cross_validation"]["reason"]
