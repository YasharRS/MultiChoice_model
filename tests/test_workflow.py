"""Integration checks at the exported-evidence/cache boundary, without STDP."""

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch
from PIL import Image

from vision.data import Sample
from vision.model import Conv3Activity
from vision.workflow import (
    _channel_diagnostics,
    _manifest_fingerprint,
    baseline_comparison,
    extract_features,
)


class FakeTransform:
    profile = "v31_reference"

    def __call__(self, image):
        return torch.tensor([image.getpixel((0, 0))], dtype=torch.float32)


class FakeModel(torch.nn.Module):
    """Expose canonical geometry while making sample identity easy to verify."""

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.tensor([1.0]), requires_grad=False)
        self.calls = 0

    def extract_conv3(self, x):
        self.calls += 1
        value = float(x[0])
        potentials = torch.full((30, 400, 15, 15), value)
        events = torch.zeros((30, 400, 15, 15), dtype=torch.uint8)
        events[0, 0, :7, :7] = 1
        cumulative = torch.zeros_like(events)
        cumulative[:] = events[0]
        return Conv3Activity(potentials, cumulative, events)


@pytest.fixture(scope="module", autouse=True)
def small_test_thread_count():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def cache_case(tmp_path):
    classes = ("cow", "dog", "horse")
    manifests = {}
    # The deliberate noncanonical row order models a nested Subset. Exports
    # must preserve it, never independently sort metadata or labels.
    specifications = {
        "train_clean": [(12, 2, 0.0), (10, 0, 0.0), (11, 1, 0.0)],
        "test_clean": [(21, 1, 0.0), (20, 0, 0.0)],
        "test_noisy": [(40, 0, 0.92), (30, 1, 0.68)],
    }
    for split, records in specifications.items():
        manifests[split] = []
        for index, (gray, label, level) in enumerate(records):
            name = f"{classes[label]}/view{index}-{level:.2f}.png"
            path = tmp_path / "images" / split / name
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("L", (256, 256), gray).save(path)
            manifests[split].append(Sample(
                str(path), name, label, classes[label],
                f"{classes[label]}/source{index}", level, split,
            ))
    identity = {
        "task_id": "3class",
        "class_names": list(classes),
        "checkpoint": {"checkpoint_sha256": "a" * 64},
        "preprocessing": {"profile": "v31_reference"},
        "manifest": _manifest_fingerprint(manifests),
    }
    return manifests, FakeModel(), FakeTransform(), tmp_path / "cache", identity


def _extract(case):
    manifests, model, transform, directory, identity = case
    return extract_features(manifests, model, transform, directory, identity)


def test_cache_roundtrip_preserves_values_and_manifest_row_order(cache_case):
    first = _extract(cache_case)
    manifests, model, _, directory, _ = cache_case
    assert model.calls == 7
    for split, samples in manifests.items():
        potentials = first["temporal_potentials"][split]
        events = first["temporal_event_counts"][split]
        assert potentials.shape == events.shape == (len(samples), 30, 400)
        assert potentials.dtype == np.float32
        assert events.dtype == np.uint16
        expected = [int(Image.open(s.path).getpixel((0, 0))) for s in samples]
        np.testing.assert_array_equal(potentials[:, 0, 0], expected)
        np.testing.assert_array_equal(events[:, 0, 0], np.full(len(samples), 49))
        assert np.count_nonzero(events[:, 1:]) == 0
        saved = json.loads((directory / f"samples_{split}.json").read_text())
        assert saved == [asdict(s) for s in samples]
    assert [r["label"] for r in json.loads((directory / "samples_train_clean.json").read_text())] == [2, 0, 1]
    assert [r["noise_level"] for r in json.loads((directory / "samples_test_noisy.json").read_text())] == [0.92, 0.68]
    second = _extract(cache_case)
    assert model.calls == 7, "A complete verified cache should not rerun the model"
    for representation, splits in second.items():
        for split, array in splits.items():
            np.testing.assert_array_equal(array, first[representation][split])


def test_cache_detects_single_byte_array_corruption(cache_case):
    _extract(cache_case)
    path = cache_case[3] / "temporal_potentials_test_clean.npy"
    with path.open("r+b") as stream:
        stream.seek(-1, 2)
        value = stream.read(1)[0]
        stream.seek(-1, 2)
        stream.write(bytes([value ^ 1]))
    with pytest.raises(ValueError, match="corrupt"):
        _extract(cache_case)


@pytest.mark.parametrize("change", ["task", "profile"])
def test_cache_rejects_task_or_preprocessing_identity_mismatch(cache_case, change):
    _extract(cache_case)
    manifests, model, transform, directory, identity = cache_case
    incompatible = json.loads(json.dumps(identity))
    if change == "task":
        incompatible["task_id"] = "4class"
    else:
        incompatible["preprocessing"]["profile"] = "gray_background_127"
    with pytest.raises(ValueError, match="identity"):
        extract_features(manifests, model, transform, directory, incompatible)
    assert model.calls == 7


@pytest.mark.parametrize("damage", ["edit", "delete"])
def test_cache_detects_tampered_or_missing_sample_provenance(cache_case, damage):
    _extract(cache_case)
    path = cache_case[3] / "samples_test_noisy.json"
    if damage == "delete":
        path.unlink()
    else:
        records = json.loads(path.read_text())
        records.reverse()
        path.write_text(json.dumps(records), encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt|Incomplete|manifest"):
        _extract(cache_case)


def test_cache_rejects_old_schema(cache_case):
    _extract(cache_case)
    path = cache_case[3] / "complete.json"
    metadata = json.loads(path.read_text())
    metadata["schema_version"] = 1
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="schema|version|legacy|format|incompatible",):
        _extract(cache_case)


def test_silent_and_tied_channels_do_not_become_class_zero_preferences():
    features = np.zeros((4, 3, 3), dtype=np.float32)
    features[:, :, 1] = 1.0  # Equally responsive to both classes.
    features[2:, :, 2] = 2.0  # Only channel 2 prefers the second class.
    rows = [Sample("x", "x", label, ("a", "b")[label], str(i), 0.0, "train_clean")
            for i, label in enumerate((0, 0, 1, 1))]
    report = _channel_diagnostics({"train_clean": features}, {"train_clean": rows}, ("a", "b"))
    assert report["preferred_class_from_train"] == [-1, -1, 1]
    assert report["preferred_class_counts"] == {"a": 0, "b": 1}
    assert report["silent_channel_count"] == 1
    assert report["unselective_channel_count"] == 2


def test_historical_score_target_is_only_for_full_four_class_reference():
    matrix = [[36, 0, 0, 0], [1, 34, 1, 0], [0, 0, 36, 0], [0, 2, 0, 34]]
    report = {"probes": {"legacy_lr": {"evaluations": {"test_clean": {
        "n": 144, "confusion_matrix": matrix, "accuracy": 140 / 144,
    }}}}}
    result = baseline_comparison("4class", "v31_reference", "temporal_potentials", report, "full")
    assert result["status"] == "matches_historical_confusion"
    assert result["historical_data_bytes_independently_verified"] is False
    for task, profile, representation, kind in [
        ("3class", "v31_reference", "temporal_potentials", "full"),
        ("4class", "gray_background_127", "temporal_potentials", "full"),
        ("4class", "v31_reference", "temporal_event_counts", "full"),
        ("4class", "v31_reference", "temporal_potentials", "smoke"),
    ]:
        assert baseline_comparison(task, profile, representation, report, kind)["status"] == "not_applicable"
