"""Published-cache integrity and CPU-only readout orchestration checks."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from vision import cache_runner as runner


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / "mounted" / "features"
    directory = root / "vision_outputs" / "condition"
    cache = directory / "cache"
    cache.mkdir(parents=True)
    spec = replace(runner.TASKS["3class"], expected_counts={"train_clean": 12, "test_clean": 3, "test_noisy": 15})
    monkeypatch.setitem(runner.TASKS, "3class", spec)
    identity = dict(task_id="3class", class_names=list(spec.classes), run_kind="full",
                    preprocessing={"profile": "v31_reference"}, implementation={"model.py": "a" * 64}, manifest={})
    frozen = root / "input_weights" / "3class.net"
    frozen.parent.mkdir()
    frozen.write_bytes(b"opaque fixture checkpoint, never loaded")
    digest = runner.file_sha256(frozen)
    identity["checkpoint"] = dict(task_id="3class", checkpoint_kind=spec.checkpoint_kind,
        checkpoint_sha256=digest, parameter_sha256="b" * 64,
        completion_marker=dict(completed=True, dataset_mode="3class", layer_idx=3))
    file_hashes = {}
    for split, n in spec.expected_counts.items():
        rows = []
        for i in range(n):
            label = i % 3
            group = f"train-{i}" if split == "train_clean" else f"test-{label}"
            noise = runner.EVAL_NOISE_LEVELS[i // 3] if split == "test_noisy" else 0.0
            rows.append(dict(path=f"/fixture/{split}/{i}.png", relative_path=f"{split}/{i}.png",
                             label=label, class_name=spec.classes[label], source_id=group, noise_level=noise, split=split))
        identity["manifest"][split] = [dict(relative_path=r["relative_path"], label=r["label"],
            source_id=r["source_id"], noise_level=r["noise_level"], file_sha256="c" * 64) for r in rows]
        row_path = cache / f"samples_{split}.json"
        save(row_path, rows)
        file_hashes[row_path.name] = runner.file_sha256(row_path)
        for representation in runner.REPRESENTATIONS:
            x = np.zeros((n, 30, 400), dtype=np.float32)
            x[np.arange(n), :, np.arange(n) % 3] = 1
            array = cache / f"{representation}_{split}.npy"
            np.save(array, x)
            file_hashes[array.name] = runner.file_sha256(array)
    marker = dict(schema_version=2, identity=identity, identity_sha256=runner.fingerprint(identity),
                  parameter_sha256="b" * 64, geometry=[30, 400, 15, 15], file_sha256=file_hashes)
    save(cache / "complete.json", marker)
    save(directory / "run_manifest.json", {"identity": identity, "environment": {}})
    save(directory / "gray_control.json", {"dog_active": 0, "event_count": 0})
    np.savez_compressed(directory / "gray_control_features.npz", **{
        representation: np.zeros((30, 400)) for representation in runner.REPRESENTATIONS})
    relative = lambda p: p.relative_to(root).as_posix()
    feature = dict(schema="vision_fast_features_v1", stage="extract", status="features_complete",
        kernel_slug="owner/features", account="owner", job="3class-both", run_id="run1",
        bundle_sha256="d" * 64, vendor_sha256="e" * 64,
        expected_checkpoint_sha256={"3class": digest}, expected_counts={"3class": spec.expected_counts},
        expected_input_versions={"multi-choice": {"version": 21}},
        conditions=[dict(task="3class", profile="v31_reference", run_directory=relative(directory),
            run_manifest=relative(directory / "run_manifest.json"), cache_directory=relative(cache),
            cache_marker=relative(cache / "complete.json"), counts=spec.expected_counts,
            checkpoint_sha256=digest, parameter_sha256="b" * 64, geometry=[30, 400, 15, 15])])
    feature["files"] = {relative(p): {"sha256": runner.file_sha256(p), "bytes": p.stat().st_size}
                        for p in root.rglob("*") if p.is_file()}
    save(root / "fast_feature_manifest.json", feature)
    job = dict(tasks=["3class"], profiles=["v31_reference"],
        expected_checkpoint_sha256=feature["expected_checkpoint_sha256"],
        expected_counts=feature["expected_counts"], expected_input_versions=feature["expected_input_versions"],
        extraction_source=dict(ref="owner/features", run_id="run1", version_number=1,
            account="owner", job="3class-both", bundle_sha256="d" * 64, vendor_sha256="e" * 64),
        run_fast_alternative=False, evaluation_options={"fit_backend": "subprocess"})
    return root, job, feature, cache


def test_valid_cache_preserves_labels_noise_groups_and_both_representations(source):
    root, job, _, _ = source
    _, _, conditions, digest = runner.validate_feature_source(job, root.parent)
    assert len(digest) == 64 and len(conditions) == 1
    data = conditions[0]
    assert data["features"]["temporal_potentials"]["train_clean"].shape == (12, 30, 400)
    assert [r.label for r in data["samples"]["test_clean"]] == [0, 1, 2]
    assert sorted({s.noise_level for s in data["samples"]["test_noisy"]}) == list(runner.EVAL_NOISE_LEVELS)


def test_corrupt_array_fails_before_any_fitting(source):
    root, job, _, cache = source
    path = cache / "temporal_potentials_train_clean.npy"
    with path.open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"x")
    with pytest.raises(ValueError, match="corrupt"):
        runner.validate_feature_source(job, root.parent)


@pytest.mark.parametrize("change", ["task", "source", "weight", "geometry", "escape"])
def test_wrong_source_or_protocol_never_reaches_fitting(source, change):
    root, job, feature, _ = source
    if change == "task":
        feature["conditions"][0]["task"] = "4class"
    elif change == "source":
        job["extraction_source"]["bundle_sha256"] = "wrong"
    elif change == "weight":
        feature["expected_checkpoint_sha256"] = {"3class": "wrong"}
    elif change == "geometry":
        feature["conditions"][0]["geometry"] = [30, 400, 14, 14]
    else:
        feature["files"]["../escape"] = {"bytes": 1, "sha256": "x"}
    save(root / "fast_feature_manifest.json", feature)
    with pytest.raises(ValueError):
        runner.validate_feature_source(job, root.parent)


def test_cpu_orchestration_keeps_baseline_protocol_and_saves_each_representation(source, tmp_path, monkeypatch):
    root, job, _, _ = source
    calls = []
    def evaluate(x, y, evaluations, classes, output, groups, **kwargs):
        calls.append((x.shape, y.tolist(), kwargs))
        assert len(set(groups)) == 12 and set(evaluations) == {"test_clean", "test_noisy"}
        report = dict(probes={p: dict(status="validated", evaluations={"test_clean": {"accuracy": 1.0}})
                              for p in ("legacy_lr", "linear_svm")},
                      temporal=[dict(prefix_bins=p, status="validated") for p in (5, 10, 15, 20, 25, 30)])
        save(output / "report.json", report)
        return report
    monkeypatch.setattr(runner, "evaluate_representation", evaluate)
    monkeypatch.setattr(runner, "paired_changes", lambda *args: None)
    class BlankPredictor:
        def predict(self, x):
            return np.zeros(len(x), dtype=int)
        def decision_function(self, x):
            return np.zeros((len(x), 3))
    monkeypatch.setattr(runner.joblib, "load", lambda path: BlankPredictor())
    output = tmp_path / "reports"
    result = runner.run_cached_evaluation(job, root.parent, output)
    assert result["status"] == "complete" and result["snn_training"] is False
    assert len(calls) == 2 and all(c[2]["fit_backend"] == "subprocess" for c in calls)
    assert len(list(output.rglob("report.json"))) == 2
    assert len(result["summary"]) == 4
    assert (output / "evaluation_complete.json").is_file()


def test_cpu_cache_runner_import_never_imports_torch():
    result = subprocess.run([sys.executable, "-c", "import sys; import vision.cache_runner; assert 'torch' not in sys.modules"],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
