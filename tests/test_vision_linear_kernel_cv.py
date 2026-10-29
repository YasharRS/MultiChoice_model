"""Real small-array group CV, held-out independence, and convergence gates."""
import json

import joblib
import numpy as np
import pytest

from tools.vision_linear_kernel_cv import C_GRID, load_groups, predict_backup, run_cv, select_c_from_gram


def data(tmp_path):
    directory = tmp_path / "data"
    directory.mkdir()
    rng = np.random.RandomState(3)
    centres = np.eye(3, 12) * 6
    labels = np.repeat(np.arange(3), 20)
    groups = np.asarray([f"class{label}/source{index // 2}" for label in range(3) for index in range(20)])
    train = centres[labels] + rng.normal(scale=.05, size=(60, 12))
    test_labels = np.tile(np.arange(3), 4)
    test = centres[test_labels] + rng.normal(scale=.05, size=(12, 12))
    for name, value in (("train_x", train), ("train_y", labels), ("test_x", test), ("test_y", test_labels)):
        np.save(directory / (name + ".npy"), value)
    path = directory / "samples_train_clean.json"
    path.write_text(json.dumps([dict(source_id=group, label=int(label)) for group, label in zip(groups, labels)]))
    return directory, path, train, labels, groups, test


def test_real_group_cv_is_disjoint_uses_fixed_grid_and_smaller_c_ties(tmp_path):
    _, _, train, labels, groups, _ = data(tmp_path)
    result = select_c_from_gram(train @ train.T, labels, groups)
    assert result["C_grid"] == list(C_GRID)
    assert result["folds"] == 5 and result["seed"] == 0
    assert result["selected_C"] == .03
    assert all(candidate["valid"] for candidate in result["candidates"])
    for fold in result["folds_identity"]:
        assert not set(groups[fold["train_indices"]]) & set(groups[fold["validation_indices"]])
        assert fold["source_groups_disjoint"]


def test_test_data_cannot_choose_c_and_model_backup_predicts(tmp_path):
    directory, path, train, labels, groups, test = data(tmp_path)
    first = run_cv(directory, tmp_path / "first", path)
    assert first["valid"] and first["test_accuracy"] == 1
    bundle = joblib.load(tmp_path / "first" / "model.joblib")
    assert np.array_equal(predict_backup(bundle, test), np.load(tmp_path / "first" / "predictions.npz")["test_predictions"])
    assert np.array_equal(bundle["train_basis"], train)
    np.save(directory / "test_y.npy", np.roll(np.load(directory / "test_y.npy"), 1))
    np.save(directory / "test_x.npy", test * -2 + 1000)
    second = run_cv(directory, tmp_path / "second", path)
    assert second["cv"]["selected_C"] == first["cv"]["selected_C"]
    assert [c["mean_balanced_accuracy"] for c in second["cv"]["candidates"]] == [c["mean_balanced_accuracy"] for c in first["cv"]["candidates"]]
    second_bundle = joblib.load(tmp_path / "second" / "model.joblib")
    assert np.array_equal(bundle["model"].dual_coef_, second_bundle["model"].dual_coef_)
    assert "OVO L1 hinge" in first["objective"] and "different from standardized LinearSVC squared hinge" in first["objective"]


def test_nonconverged_fold_nulls_entire_candidate_and_no_test_score(tmp_path):
    directory, path, *_ = data(tmp_path)
    result = run_cv(directory, tmp_path / "limited", path, max_iter=1)
    assert not result["valid"] and result["status"] == "no_valid_candidate"
    assert result["cv"]["selected_C"] is None
    assert all(not c["valid"] and c["mean_balanced_accuracy"] is None for c in result["cv"]["candidates"])
    assert result["test_accuracy"] is None and result["test_balanced_accuracy"] is None
    assert not (tmp_path / "limited" / "model.joblib").exists()


def test_nested_source_rows_and_missing_source_assumption_are_explicit(tmp_path):
    directory, path, _, labels, groups, _ = data(tmp_path)
    path.write_text(json.dumps([dict(sample=dict(source_id=group, label=int(label))) for group, label in zip(groups, labels)]))
    actual, metadata = load_groups(path, labels)
    assert np.array_equal(actual, groups) and not metadata["assumed_independent"]
    independent, metadata = load_groups(None, labels)
    assert len(set(independent)) == len(labels) and metadata["assumed_independent"]


def test_alignment_and_insufficient_groups_are_rejected(tmp_path):
    _, path, train, labels, groups, _ = data(tmp_path)
    rows = json.loads(path.read_text())
    rows[0]["label"] = 999
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError): load_groups(path, labels)
    with pytest.raises(ValueError): select_c_from_gram(train @ train.T, labels, labels)


def test_output_is_immutable(tmp_path):
    directory, path, *_ = data(tmp_path)
    output = tmp_path / "kept"
    output.mkdir()
    (output / "keep.txt").write_text("existing evidence")
    with pytest.raises(FileExistsError): run_cv(directory, output, path)
    assert (output / "keep.txt").read_text() == "existing evidence"
