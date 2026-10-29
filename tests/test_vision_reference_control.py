"""Restricted clean-control protocol and failure gates; no full SNN experiment."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from vision.data import Sample


MODULE = Path(__file__).resolve().parents[1] / "tools" / "vision_reference_control.py"
spec = importlib.util.spec_from_file_location("reference_control", MODULE)
control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)


def rows(classes=control.CLASSES, counts=control.COUNTS):
    return {split: [Sample(path=f"/{split}/{i}.png", relative_path=f"{i}.png",
        label=i % len(classes), class_name=classes[i % len(classes)], source_id=f"{split}/{i}",
        noise_level=0.0, split=split) for i in range(n)] for split, n in counts.items()}


def test_import_does_not_import_numeric_or_start_work():
    command = ("import runpy,sys; runpy.run_path(" + repr(str(MODULE)) + "); "
               "assert not any(x in sys.modules for x in ('torch','numpy','sklearn'))")
    result = subprocess.run([sys.executable, "-c", command], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr


def test_exact_full_clean_manifests_pass():
    control._validate_samples(rows())


@pytest.mark.parametrize("change", ["noisy_split", "partial", "mapping", "noise", "duplicate", "overlap"])
def test_wrong_or_partial_inputs_are_rejected(change):
    manifests = rows()
    if change == "noisy_split":
        manifests["test_noisy"] = []
    elif change == "partial":
        manifests["train_clean"].pop()
    elif change == "mapping":
        manifests["test_clean"][0] = replace(manifests["test_clean"][0], label=1)
    elif change == "noise":
        manifests["test_clean"][0] = replace(manifests["test_clean"][0], noise_level=.68)
    elif change == "duplicate":
        manifests["test_clean"][0] = replace(manifests["test_clean"][0], source_id=manifests["test_clean"][1].source_id)
    else:
        manifests["test_clean"][0] = replace(manifests["test_clean"][0], source_id=manifests["train_clean"][0].source_id)
    with pytest.raises(ValueError):
        control._validate_samples(manifests)


def test_previous_outputs_are_never_reused_or_overwritten(tmp_path):
    folder = tmp_path / "new"
    control._claim_output(folder)
    evidence = folder / "previous.json"
    evidence.write_text("retained")
    with pytest.raises(FileExistsError):
        control._claim_output(folder)
    assert evidence.read_text() == "retained"


def valid_fit():
    return SimpleNamespace(classes_=[0, 1, 2, 3]), [dict(valid=True, status="validated", max_iter=2000,
        n_iter=[18, 37, 16, 20], capped=False, convergence_warnings=[])]


def test_fresh_converged_four_class_fit_passes():
    model, attempts = valid_fit()
    assert control._validated_fit(model, attempts) is attempts[0]


@pytest.mark.parametrize("change", ["missing", "timeout", "cached", "capped", "warning", "iterations", "classes", "retry"])
def test_invalid_fit_never_becomes_valid_accuracy(change):
    model, attempts = valid_fit()
    if change == "missing":
        model = None
    elif change == "classes":
        model.classes_ = [0, 1, 2]
    elif change == "retry":
        attempts *= 2
    else:
        key, value = {"timeout": ("status", "timeout"), "cached": ("cache_reused", True),
            "capped": ("capped", True), "warning": ("convergence_warnings", ["failed"]),
            "iterations": ("n_iter", [2000, 37, 16, 20])}[change]
        attempts[0][key] = value
    with pytest.raises(RuntimeError):
        control._validated_fit(model, attempts)


def test_raw_feature_shape_dtype_and_finiteness_are_checked():
    a = np.zeros((2, 30, 400), dtype=np.float32)
    control._check_features(a, 2)
    for wrong in (a[:, :, :399], a.astype(np.float64)):
        with pytest.raises(ValueError):
            control._check_features(wrong, 2)
    a[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        control._check_features(a, 2)


def test_unknown_checkpoint_identity_fails_before_output_is_created(tmp_path):
    folder = tmp_path / "never_created"
    with pytest.raises(ValueError):
        control.run_control(folder, "wrong")
    assert not folder.exists()


def test_actual_runner_records_failure_before_any_extraction_or_fitting(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("SpykeTorch")
    folder = tmp_path / "failed_run"
    result = control.run_control(folder, "0" * 64, data_root=tmp_path / "missing_data",
                                 weights_root=tmp_path / "missing_weights", device="cpu")
    saved = json.loads((folder / "report.json").read_text())
    assert result["status"] == saved["status"] == "failed"
    assert saved["valid"] is False and "accuracy" not in saved
    assert not (folder / "classifier.joblib").exists()
    assert not list(folder.glob("temporal_potentials_*.npy"))


def test_three_class_counts_mapping_and_convergence_are_independent_of_four_class_defaults():
    classes = ("cow", "dog", "horse")
    counts = {"train_clean": 1122, "test_clean": 108}
    manifests = rows(classes, counts)
    control._validate_samples(manifests, classes=classes, counts=counts)
    with pytest.raises(ValueError):
        control._validate_samples(manifests)
    model = SimpleNamespace(classes_=[0, 1, 2])
    attempts = [dict(valid=True, status="validated", max_iter=2000,
        n_iter=[23, 25, 19], capped=False, convergence_warnings=[])]
    control._validated_fit(model, attempts, class_count=3)
    with pytest.raises(RuntimeError):
        control._validated_fit(model, attempts)
    manifests["test_clean"][0] = replace(manifests["test_clean"][0], class_name="car")
    with pytest.raises(ValueError, match="counts|identity"):
        control._validate_samples(manifests, classes=classes, counts=counts)


def checkpoint_fixture(tmp_path):
    path = tmp_path / "saved_l3_robust.net"
    path.write_bytes(b"opaque checkpoint fixture, never unpickled")
    payload = dict(dataset_mode="3class", completed=True, layer_idx=3, weight_file=path.name)
    marker = path.with_suffix(".complete.json")
    marker.write_text(json.dumps(payload))
    return path, marker, payload


def test_three_class_checkpoint_requires_exact_hash_and_retains_marker_identity(tmp_path):
    path, marker, payload = checkpoint_fixture(tmp_path)
    result = control._checkpoint_contract(path, control._hash(path), "3class", True)
    assert result == dict(path=str(marker), sha256=control._hash(marker), payload=payload)
    with pytest.raises(ValueError, match="SHA256"):
        control._checkpoint_contract(path, "0" * 64, "3class", True)


@pytest.mark.parametrize("change", ["missing", "cross_task", "incomplete", "layer", "filename"])
def test_wrong_robust_checkpoint_provenance_is_rejected_before_model_loading(tmp_path, change):
    path, marker, payload = checkpoint_fixture(tmp_path)
    if change == "missing":
        marker.unlink()
    else:
        key, value = {"cross_task": ("dataset_mode", "4class"), "incomplete": ("completed", False),
                      "layer": ("layer_idx", 2), "filename": ("weight_file", "saved_l3.net")}[change]
        payload[key] = value
        marker.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="marker"):
        control._checkpoint_contract(path, control._hash(path), "3class", True)


def test_three_class_actual_failure_report_never_applies_four_class_target(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("SpykeTorch")
    result = control.run_control(tmp_path / "three_class", "0" * 64,
        data_root=tmp_path / "missing", weights_root=tmp_path / "missing_weights",
        device="cpu", task_id="3class")
    assert result["status"] == "failed"
    assert result["task"] == "3class" and result["class_names"] == ["cow", "dog", "horse"]
    assert result["expected_counts"] == {"train_clean": 1122, "test_clean": 108}
    assert "accuracy" not in result and "historical_accuracy" not in result


def test_unknown_task_is_rejected_without_claiming_output(tmp_path):
    destination = tmp_path / "invalid_task"
    with pytest.raises(ValueError, match="task"):
        control.run_control(destination, "0" * 64, task_id="2class")
    assert not destination.exists()
