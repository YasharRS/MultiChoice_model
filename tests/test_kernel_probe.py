"""Optional raw-kernel subprocess probe: real grouped fits and held-out metrics."""
import json
import subprocess
import sys

import joblib
import numpy as np
import pytest

from vision import evaluation
from vision.kernel_probe import RawLinearKernelReadout, evaluate_kernel_probe


def data():
    rng = np.random.default_rng(7)
    labels = np.repeat(np.arange(3), 20)
    centres = np.eye(3, 12) * 5
    train = (centres[labels] + rng.normal(0, .05, (60, 12))).reshape(60, 2, 6)
    groups = np.array([f"class{label}/source{index // 2}" for label in range(3) for index in range(20)])
    test_y = np.tile(np.arange(3), 4)
    clean = (centres[test_y] + rng.normal(0, .05, (12, 12))).reshape(12, 2, 6)
    noisy = np.concatenate((clean * .8, clean * .6))
    sets = dict(test_clean=(clean, test_y, np.zeros(12)),
                test_noisy=(noisy, np.tile(test_y, 2), np.repeat([.68, .92], 12)))
    return train, labels, groups, sets


@pytest.fixture(autouse=True)
def no_plots(monkeypatch):
    monkeypatch.setattr(evaluation, "_plot_results", lambda *args, **kwargs: None)


def test_real_train_only_cv_evaluates_every_split_and_reloads_importable_readout(tmp_path):
    train, labels, groups, sets = data()
    result = evaluate_kernel_probe(train, labels, sets, ["a", "b", "c"], tmp_path, groups)
    assert result["status"] == "validated"
    assert result["settings"]["role"] == "optional_alternative_not_reference_SVM"
    assert result["settings"]["multiclass_training"] == "OVO" and result["settings"]["hinge"] == "L1"
    assert not result["fit"]["test_data_received"] and not result["fit"]["torch_imported"]
    assert all(pool["num_threads"] == 1 for pool in result["fit"]["threadpools"])
    assert result["cv"]["selected_C"] == .03
    assert set(result["evaluations"]) == {"test_clean", "test_noisy"}
    assert set(result["evaluations"]["test_noisy"]["by_noise"]) == {"0.68", "0.92"}
    assert result["evaluations"]["test_clean"]["accuracy"] == 1
    readout = joblib.load(tmp_path / "model.joblib")
    assert isinstance(readout, RawLinearKernelReadout)
    assert np.array_equal(readout.predict(sets["test_clean"][0]), sets["test_clean"][1])
    assert readout.decision_function(sets["test_clean"][0]).shape == (12, 3)
    assert (tmp_path / "predictions_test_noisy.npz").is_file()


def test_heldout_changes_reuse_train_fit_without_changing_c_or_model(tmp_path):
    train, labels, groups, sets = data()
    first = evaluate_kernel_probe(train, labels, sets, ["a", "b", "c"], tmp_path, groups)
    model_hash = first["model_sha256"]
    changed = {split: (x * -2 + 100, np.roll(y, 1), noise) for split, (x, y, noise) in sets.items()}
    second = evaluate_kernel_probe(train, labels, changed, ["a", "b", "c"], tmp_path, groups)
    assert second["status"] == "validated" and second["fit"]["cache_reused"]
    assert second["identity_sha256"] == first["identity_sha256"]
    assert second["cv"] == first["cv"]
    assert second["model_sha256"] == model_hash


def test_timeout_scores_are_absent_and_unrelated_process_is_untouched(tmp_path):
    train, labels, groups, sets = data()
    unrelated = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(20)"])
    try:
        result = evaluate_kernel_probe(train, labels, sets, ["a", "b", "c"], tmp_path, groups, wall_seconds=.01)
        assert result["status"] == "failed" and result["fit_status"] == "timeout"
        assert result["evaluations"] == {} and not (tmp_path / "model.joblib").exists()
        assert unrelated.poll() is None
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=5)


def test_invalid_group_cv_never_produces_valid_accuracy(tmp_path):
    train, labels, groups, sets = data()
    result = evaluate_kernel_probe(train, labels, sets, ["a", "b", "c"], tmp_path, labels)
    assert result["status"] == "failed" and result["evaluations"] == {}
    report = json.loads((tmp_path / "probe_report.json").read_text())
    assert report["status"] == "failed" and report["evaluations"] == {}


@pytest.mark.parametrize("wall", [0, -1, True, 91, float("inf")])
def test_wall_cap_is_explicit_and_never_silently_expanded(tmp_path, wall):
    train, labels, groups, sets = data()
    with pytest.raises(ValueError):
        evaluate_kernel_probe(train, labels, sets, ["a", "b", "c"], tmp_path, groups, wall_seconds=wall)
