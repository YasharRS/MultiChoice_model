"""Actual isolated-worker parity, timeout, resume and grouped-CV checks."""
import json
from pathlib import Path
import subprocess
import sys
import time

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from vision.fit_backend import SubprocessFitter, validate_options
from vision.fit_transforms import TrainZeroColumns
from vision import evaluation


def data():
    rng = np.random.default_rng(123)
    y = np.repeat(np.arange(3), 12)
    x = np.column_stack((np.eye(3)[y] * 3 + rng.normal(0, .03, (len(y), 3)),
                         rng.normal(0, .1, (len(y), 2)), np.zeros((len(y), 2))))
    groups = np.array([f"source_{index}" for index in range(len(y))])
    return x, y, groups


@pytest.mark.parametrize("option", [dict(native_threads=4), dict(svm_workers=3), dict(lr_wall_seconds=0),
    dict(svm_total_seconds=float("inf")), dict(storage="invalid"), dict(mystery=True)])
def test_resource_options_are_explicit_and_bounded(option):
    with pytest.raises(ValueError):
        validate_options(option)


def test_zero_selector_uses_only_training_columns():
    x, y, _ = data()
    selector = TrainZeroColumns("csr").fit(x)
    test = x[:2].copy()
    test[:, -1] = 500
    assert selector.transform(test).shape[1] == 5
    assert selector.transform(test).format == "csr"
    assert selector.mask_.tolist() == [True] * 5 + [False, False]


def test_isolated_lr_matches_reference_and_is_torch_free(tmp_path):
    x, y, groups = data()
    fitter = SubprocessFitter(tmp_path, dict(heartbeat_seconds=.2), event_counts=True)
    model, attempts = fitter.fit("lr", x, y, groups, (2000, 10000), context=dict(probe="parity"))
    baseline = OneVsRestClassifier(LogisticRegression(C=1, solver="liblinear", max_iter=2000,
                                                      random_state=0), n_jobs=1).fit(x, y)
    assert model is not None and attempts[-1]["valid"]
    assert np.array_equal(model.predict(x), baseline.predict(x))
    np.testing.assert_allclose(model.decision_function(x), baseline.decision_function(x), rtol=1e-5, atol=1e-5)
    assert model["features"].storage == "csr" and model["features"].mask_.sum() == 5
    assert attempts[-1]["torch_imported"] is False
    assert all(pool["num_threads"] == 1 for pool in attempts[-1]["threadpools"])
    assert len(attempts[-1]["binary_fits"]) == 3


def test_fit_resume_requires_exact_train_groups_settings_and_model_hash(tmp_path, monkeypatch):
    x, y, groups = data()
    fitter = SubprocessFitter(tmp_path)
    first, attempts = fitter.fit("lr", x, y, groups, (2000,), context={"probe": "resume"})
    assert first is not None
    real_run = fitter._run
    monkeypatch.setattr(fitter, "_run", lambda *args, **kwargs: pytest.fail("Verified exact fit must be reused"))
    second, cached = fitter.fit("lr", x, y, groups, (2000,), context={"probe": "resume"})
    assert cached[-1]["cache_reused"] and np.array_equal(first.predict(x), second.predict(x))
    monkeypatch.setattr(fitter, "_run", real_run)
    changed, _ = fitter.fit("lr", x, y, np.char.add(groups, "_other"), (2000,), context={"probe": "resume"})
    assert changed is not None and len(list(tmp_path.glob("*/identity.json"))) == 2


def test_completed_binary_classes_resume_after_missing_pipeline_checkpoint(tmp_path):
    x, y, groups = data()
    fitter = SubprocessFitter(tmp_path)
    _, attempts = fitter.fit("lr", x, y, groups, (2000,))
    folder = Path(attempts[-1]["directory"])
    (folder / "model.joblib").unlink()
    model, resumed = fitter.fit("lr", x, y, groups, (2000,))
    assert model is not None
    assert all(item.get("cache_reused") for item in resumed[-1]["binary_fits"])


def test_wall_timeout_does_not_retry_or_terminate_an_unrelated_process(tmp_path):
    x, y, groups = data()
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
    try:
        fitter = SubprocessFitter(tmp_path, dict(lr_wall_seconds=.05))
        model, attempts = fitter.fit("lr", x, y, groups, (2000, 10000))
        assert model is None and len(attempts) == 1
        assert attempts[0]["status"] == "timeout" and not attempts[0]["valid"]
        assert attempts[0]["wall_seconds"] < 5
        assert unrelated.poll() is None
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=5)


def test_only_iteration_nonconvergence_receives_a_larger_retry(tmp_path):
    x, y, groups = data()
    fitter = SubprocessFitter(tmp_path)
    model, attempts = fitter.fit("lr", x, y, groups, (1, 2000))
    assert [item["status"] for item in attempts] == ["nonconverged", "validated"]
    assert not attempts[0]["valid"] and attempts[0]["capped"]
    assert model is not None


def test_non_iteration_failure_does_not_receive_an_iteration_retry(tmp_path, monkeypatch):
    x, y, groups = data()
    fitter = SubprocessFitter(tmp_path)
    def failed(*args, **kwargs):
        return dict(status="nonconverged", valid=False, capped=False, max_iter=2000,
                    n_iter=[3], convergence_warnings=["invalid numeric optimization"])
    monkeypatch.setattr(fitter, "_run", failed)
    model, attempts = fitter.fit("lr", x, y, groups, (2000, 10000))
    assert model is None and len(attempts) == 1


def test_different_c_and_retry_fits_share_exact_training_array_objects(tmp_path, monkeypatch):
    x, y, groups = data()
    fitter = SubprocessFitter(tmp_path)
    def capped(directory, config, wall, **kwargs):
        result = dict(identity_sha256=config["identity_sha256"], status="nonconverged", valid=False,
                      capped=True, max_iter=config["max_iter"], n_iter=[config["max_iter"]], convergence_warnings=[])
        return result
    monkeypatch.setattr(fitter, "_run", capped)
    for c in (.03, .1, .3, 1, 2.4, 10):
        model, attempts = fitter.fit("svm", x, y, groups, (20, 100), c=c)
        assert model is None and len(attempts) == 2
    assert len(list((tmp_path / "_arrays").glob("x_*.npy"))) == 1
    assert len(list((tmp_path / "_arrays").glob("y_*.npy"))) == 1
    assert not list(tmp_path.glob("*/train_x.npy"))
    configs = [json.loads(path.read_text()) for path in tmp_path.glob("*/iter_*/config.json")]
    assert len({config["x_path"] for config in configs}) == 1


def test_grouped_svm_scaler_folds_c_selection_and_resume(tmp_path, monkeypatch):
    x, y, groups = data()
    fitter = SubprocessFitter(tmp_path / "cache", dict(svm_workers=2, svm_dual=False))
    path = tmp_path / "cv.json"
    model, report = fitter.select_svm(x, y, groups, (.3, .1), 2, 0, (2000, 10000), path)
    assert model is not None and report["status"] == "validated" and report["search_complete"]
    assert report["selected_C"] == .1
    np.testing.assert_allclose(model["scaler"].mean_, x[:, model["features"].mask_].mean(0))
    for split in report["splits"]:
        assert not set(groups[split["train_indices"]]).intersection(groups[split["validation_indices"]])
    assert len(json.loads(path.read_text())["candidates"]) == 2
    monkeypatch.setattr(fitter, "_run", lambda *args, **kwargs: pytest.fail("CV resume must use exact saved fits"))
    reused, second = fitter.select_svm(x, y, groups, (.3, .1), 2, 0, (2000, 10000), path)
    assert reused is not None and second["selected_C"] == .1


class FakeModel:
    def predict(self, x):
        return np.argmax(x[:, :3], axis=1)


def test_incomplete_search_never_selects_an_already_valid_candidate(tmp_path, monkeypatch):
    x, y, groups = data()
    fitter = SubprocessFitter(tmp_path / "cache", dict(svm_total_seconds=.05, svm_workers=1))
    def fit(*args, **kwargs):
        time.sleep(.04)
        return FakeModel(), [dict(status="validated", valid=True)]
    monkeypatch.setattr(fitter, "fit", fit)
    model, report = fitter.select_svm(x, y, groups, (.1, .3), 2, 0, (2000,), tmp_path / "cv.json")
    assert model is None and report["status"] == "failed" and not report["search_complete"]
    assert "incomplete" in report["reason"]


def test_considered_timedout_candidates_are_invalid_and_never_selected(tmp_path, monkeypatch):
    x, y, groups = data()
    fitter = SubprocessFitter(tmp_path / "cache")
    def fit(*args, **kwargs):
        return (None, [dict(status="timeout", valid=False)]) if kwargs["c"] == .03 else (FakeModel(), [dict(status="validated", valid=True)])
    monkeypatch.setattr(fitter, "fit", fit)
    model, report = fitter.select_svm(x, y, groups, (.03, .1), 2, 0, (2000,), tmp_path / "cv.json")
    assert model is not None and report["search_complete"] and report["selected_C"] == .1
    assert not report["candidates"][0]["valid"] and "mean_balanced_accuracy" not in report["candidates"][0]


def test_opt_in_evaluation_saves_lr_prefixes_before_svm_and_reuses_full_prefix(tmp_path, monkeypatch):
    x, y, groups = data()
    train = np.repeat(x[:, None, :], 2, axis=1).astype(np.float32)
    test = train[:6]
    order = []
    original = SubprocessFitter.select_svm
    def inspect(self, *args, **kwargs):
        report = json.loads((tmp_path / "report.json").read_text())
        assert report["probes"]["legacy_lr"]["status"] == "validated"
        assert [item["prefix_bins"] for item in report["temporal"]] == [1, 2]
        assert (tmp_path / "temporal/prefix_02/model.joblib").is_file()
        order.append("SVM")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(SubprocessFitter, "select_svm", inspect)
    monkeypatch.setattr(evaluation, "_plot_results", lambda *args: None)
    monkeypatch.setattr(evaluation, "_plot_temporal", lambda *args: None)
    report = evaluation.evaluate_representation(train, y, {"test_clean": (test, y[:6], np.zeros(6))},
        ["a", "b", "c"], tmp_path, groups, prefixes=(1, 2), svm_c_grid=(.1,), cv_folds=2,
        svm_iterations=(2000,), fit_backend="subprocess", fit_options=dict(svm_dual=False))
    assert order == ["SVM"] and report["status"] == "complete"
    assert report["temporal"][-1]["reused_full_LR"]
    assert (tmp_path / "legacy_lr/predictions_test_clean.npz").read_bytes() == (tmp_path / "temporal/prefix_02/predictions_test_clean.npz").read_bytes()
