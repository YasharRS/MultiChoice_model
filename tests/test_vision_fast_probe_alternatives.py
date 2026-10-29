"""Small real-array checks for local alternative objectives and saved inference."""
import json

import joblib
import numpy as np
import pytest

from tools.vision_fast_probe_alternatives import CANDIDATES, fit_candidate, predict_backup, run_benchmark


def data(tmp_path):
    directory = tmp_path / "data"
    directory.mkdir()
    rng = np.random.RandomState(9)
    centres = rng.normal(size=(3, 80)) * 2
    train_y = np.tile(np.arange(3), 12)
    test_y = np.tile(np.arange(3), 4)
    train = centres[train_y] + rng.normal(scale=.3, size=(36, 80))
    test = centres[test_y] + rng.normal(scale=.3, size=(12, 80))
    for name, value in (("train_x", train.reshape(36, 2, 40)), ("train_y", train_y),
                        ("test_x", test.reshape(12, 2, 40)), ("test_y", test_y)):
        np.save(directory / (name + ".npy"), value)
    return directory, train, train_y, test, test_y


@pytest.mark.parametrize("candidate", CANDIDATES, ids=lambda item: item["id"])
def test_real_small_array_fits_have_reloadable_complete_model_bundles(tmp_path, candidate):
    directory, train, train_y, test, test_y = data(tmp_path)
    output = tmp_path / "fit"
    result = fit_candidate(directory, output, candidate)
    assert result["valid"] and result["status"] == "converged"
    assert result["accuracy"] >= .9
    bundle = joblib.load(output / "model.joblib")
    assert bundle["valid_for_evaluation"]
    predictions = predict_backup(bundle, test.reshape(len(test), 2, 40))
    saved = np.load(output / "predictions.npz", allow_pickle=False)
    assert np.array_equal(predictions, saved["test_predictions"])
    assert result["model_backup"]["bytes"] > 0 and len(result["model_backup"]["sha256"]) == 64
    if candidate["scale"]:
        assert np.allclose(bundle["scaler"].mean_, train.mean(axis=0))
        assert not np.allclose(bundle["scaler"].mean_, np.vstack((train, test)).mean(axis=0))
    if candidate["learner"] == "svc_gram":
        assert bundle["train_basis"].shape == train.shape
        assert result["gram_bytes"] == (len(train)**2 + len(test) * len(train)) * 8
        assert "OVO hinge" in result["objective"] and "different from LinearSVC squared hinge" in result["objective"]
    assert result["native_threads"] == 1 and not result["test_selection"]


def test_iteration_limited_fit_has_no_valid_score_but_preserves_opaque_model(tmp_path):
    directory, *_ = data(tmp_path)
    result = fit_candidate(directory, tmp_path / "limited", dict(CANDIDATES[0], max_iter=1))
    assert not result["valid"] and result["status"] == "nonconverged"
    assert result["accuracy"] is None and result["train_accuracy"] is None
    assert not (tmp_path / "limited" / "predictions.npz").exists()
    assert not joblib.load(tmp_path / "limited" / "model.joblib")["valid_for_evaluation"]


def test_actual_subprocess_comparison_uses_same_data_and_never_selects_on_test(tmp_path):
    directory, *_ = data(tmp_path)
    output = tmp_path / "comparison"
    result = run_benchmark(directory, output, timeout=20)
    assert result["status"] == "complete"
    assert len(result["results"]) == 3
    assert all(item["valid"] for item in result["results"])
    assert "No automatic winner or TEST-based selection" in result["selection_rule"]
    assert len(set(item["objective"] for item in result["results"])) == 3
    assert set(result["data_sha256"]) == {"train_x.npy", "train_y.npy", "test_x.npy", "test_y.npy"}
    assert json.loads((output / "comparison.json").read_text())["status"] == "complete"
    with pytest.raises(FileExistsError): run_benchmark(directory, output, timeout=20)


def test_actual_worker_cap_never_reports_a_valid_result(tmp_path):
    directory, *_ = data(tmp_path)
    result = run_benchmark(directory, tmp_path / "timeout", timeout=.001,
                           candidate_ids=[CANDIDATES[0]["id"]])
    row = result["results"][0]
    assert row["status"] == "timeout" and not row["valid"]
    assert row["accuracy"] is None and row["train_accuracy"] is None
    assert row["exit_code"] is not None


@pytest.mark.parametrize("timeout", [0, -1, True, float("inf"), float("nan")])
def test_invalid_caps_are_rejected_before_launching(tmp_path, timeout):
    with pytest.raises(ValueError): run_benchmark(tmp_path / "unused", tmp_path / "out", timeout=timeout)
