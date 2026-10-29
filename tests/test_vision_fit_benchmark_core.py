"""Small synthetic readout checks; no Kaggle, weights or human data."""
from pathlib import Path
import json

import numpy as np
import pytest

from tools.vision_fit_benchmark_core import (
    CANDIDATES, compare_results, feature_statistics, fit_candidate, load_data,
    make_model, objective_family, penalized_objective, prepare_candidate, run_benchmark,
    OPTIONAL_CANDIDATES, fit_torch_candidate, torch_ovr_objective,
)


@pytest.fixture
def data(tmp_path):
    rng = np.random.default_rng(19)
    x = rng.normal(size=(120, 8))
    x[:, -2:] = 0
    y = np.argmax(np.column_stack((x[:, 0] + .2 * x[:, 1], -x[:, 0], x[:, 2])), axis=1)
    root = tmp_path / "data"
    root.mkdir()
    for name, value in (("train_x", x[:90]), ("test_x", x[90:]), ("train_y", y[:90]), ("test_y", y[90:])):
        np.save(root / (name + ".npy"), value)
    return root


def test_candidates_distinguish_changed_objective_and_solver_equivalence():
    assert len({c["id"] for c in CANDIDATES}) == 10
    assert objective_family(CANDIDATES[0]) == objective_family(CANDIDATES[5]) == objective_family(CANDIDATES[9])
    assert objective_family(CANDIDATES[6]) == objective_family(CANDIDATES[7])
    assert objective_family(CANDIDATES[8]).startswith("ALTERNATIVE_")


def test_zero_column_removal_never_uses_test_data(data):
    x, y, test, _ = load_data(data)
    test = test.copy()
    test[:, -1] = 99
    transformed, transformed_test, provenance, metadata = prepare_candidate(x, test, CANDIDATES[3])
    assert metadata["removed_zero_columns"] == 2
    assert transformed.shape[1] == transformed_test.shape[1] == 6
    assert not provenance["mask"][-1]
    assert feature_statistics(x, y)["zero_columns"] == 2


def test_standardization_is_train_only():
    train = np.array([[1., 2.], [3., 4.]])
    test = np.array([[1001., 1002.]])
    transformed, transformed_test, provenance, metadata = prepare_candidate(train, test, CANDIDATES[8])
    assert np.allclose(transformed.mean(0), 0)
    assert np.allclose(provenance["scaler"].mean_, [2, 3])
    assert np.allclose(transformed_test, [[999., 999.]])


def test_explicit_bias_regularization_matches_reference_objective(data, tmp_path):
    baseline = fit_candidate(data, tmp_path / "base", CANDIDATES[1])
    alternate = fit_candidate(data, tmp_path / "lbfgs", CANDIDATES[9])
    assert baseline["valid"] and alternate["valid"]
    first = baseline["train_objective"]["total"]
    second = alternate["train_objective"]["total"]
    assert abs(first - second) / first < 1e-5
    a = np.load(tmp_path / "base/predictions.npz")
    b = np.load(tmp_path / "lbfgs/predictions.npz")
    assert np.array_equal(a["train_predictions"], b["train_predictions"])


def test_csr_and_zero_drop_preserve_converged_objective(data, tmp_path):
    results = []
    for candidate in (CANDIDATES[1], CANDIDATES[4]):
        results.append(fit_candidate(data, tmp_path / candidate["id"], candidate))
    comparison = compare_results(tmp_path, results)[0]
    assert comparison["objective_relative_delta"] < 1e-8
    assert comparison["train_prediction_agreement"] == 1


def test_nonconverged_fits_never_save_valid_accuracy_or_model(data, tmp_path):
    candidate = dict(CANDIDATES[1], max_iter=1)
    result = fit_candidate(data, tmp_path / "short", candidate)
    assert result["status"] == "nonconverged" and result["valid"] is False
    assert result["accuracy"] is None and result["train_accuracy"] is None
    assert not (tmp_path / "short/model.joblib").exists()


def test_svm_primal_and_dual_retain_same_objective(data):
    x, y, test, _ = load_data(data)
    transformed, _, _, _ = prepare_candidate(x, test, CANDIDATES[6])
    objectives = []
    for candidate in (CANDIDATES[6], CANDIDATES[7]):
        model, limit = make_model(candidate)
        model.fit(transformed, y)
        assert model.n_iter_ < limit
        objectives.append(penalized_objective(model, transformed, y, candidate)["total"])
    assert abs(objectives[0] - objectives[1]) / objectives[0] < 1e-5


def test_invalid_input_and_candidate_selection_are_rejected(data, tmp_path):
    with pytest.raises(ValueError):
        run_benchmark(data, tmp_path / "out", timeout_seconds=float("inf"))
    with pytest.raises(ValueError):
        run_benchmark(data, tmp_path / "out", candidate_ids=["unrecognized"])
    with pytest.raises(ValueError):
        run_benchmark(data, tmp_path / "out", candidate_ids=[CANDIDATES[0]["id"]] * 2)
    np.save(data / "test_y.npy", np.zeros(1, dtype=int))
    with pytest.raises(ValueError, match="alignment"):
        load_data(data)


def test_worker_wallclock_limit_is_enforced(data, tmp_path):
    output = tmp_path / "bounded"
    report = run_benchmark(data, output, timeout_seconds=.02, candidate_ids=[CANDIDATES[0]["id"]])
    result = report["results"][0]
    assert result["status"] == "timeout"
    assert result["accuracy"] is None and result["valid"] is False
    assert report["status"] == "complete"  # diagnostics finished, not a valid probe
    assert (output / CANDIDATES[0]["id"] / "worker.log").exists()
    with pytest.raises(FileExistsError):
        run_benchmark(data, output, timeout_seconds=.02, candidate_ids=[CANDIDATES[0]["id"]])


def test_subprocess_smoke_reports_model_and_cpu_telemetry(data, tmp_path):
    output = tmp_path / "actual"
    report = run_benchmark(data, output, timeout_seconds=20, candidate_ids=[CANDIDATES[1]["id"]])
    result = report["results"][0]
    assert result["status"] == "converged", result
    assert result["valid"] and result["accuracy"] is not None
    assert result["process_cpu_seconds"] >= 0
    assert result["threadpools_during_fit"]
    assert all(pool["num_threads"] == 1 for pool in result["threadpools_during_fit"])
    assert (output / CANDIDATES[1]["id"] / "model.joblib").is_file()
    assert len(report["files"]["train_x.npy"]) == 64
    assert len(result["binary_subfits"]) == 3
    assert all(item["fit_seconds"] >= 0 for item in result["binary_subfits"])


def test_cuda_candidate_does_not_silently_use_cpu(data, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    result = fit_torch_candidate(data, tmp_path / "gpu", OPTIONAL_CANDIDATES[0])
    assert result["status"] == "unavailable"
    assert result["valid"] is False and result["accuracy"] is None
    assert not (tmp_path / "gpu/model.pt").exists()


def test_cuda_objective_algebra_and_gradients_match_canonical_ovr():
    torch = pytest.importorskip("torch")
    x = torch.tensor([[1., 2., 1.], [3., -1., 1.]], dtype=torch.float64)
    targets = torch.tensor([[0., 1.], [1., 0.]], dtype=torch.float64)
    weights = torch.tensor([[.1, -.3], [.2, .4], [.5, -.6]], dtype=torch.float64, requires_grad=True)
    scores = (x @ weights).detach().numpy()
    expected = .5 * np.sum(weights.detach().numpy() ** 2) + np.sum(np.logaddexp(0, scores) - targets.numpy() * scores)
    assert float(torch_ovr_objective(x, targets, weights).detach()) == pytest.approx(expected)
    assert torch.autograd.gradcheck(lambda value: torch_ovr_objective(x, targets, value), (weights,))
