"""Small training-control tests; these never train the visual SNN."""

from __future__ import annotations

from collections import Counter
import random
from types import SimpleNamespace

import numpy as np
import pytest

from vision.training import BalancedInterleavedSampler, train_layer


def test_balanced_interleaving_is_complete_and_reproducible():
    labels = [0] * 20 + [1] * 20 + [2] * 20 + [3] * 20
    sampler = BalancedInterleavedSampler(labels, seed=7)
    order = list(sampler)
    assert order == list(sampler)
    assert sorted(order) == list(range(len(labels)))
    for start in range(0, len(order), 4):
        assert {labels[index] for index in order[start:start + 4]} == {0, 1, 2, 3}
    sampler.set_epoch(1)
    assert list(sampler) != order


def test_unequal_classes_are_not_oversampled_or_dropped():
    labels = [0, 0, 0, 0, 1, 1, 2]
    order = list(BalancedInterleavedSampler(labels, seed=0))
    assert sorted(order) == list(range(7))
    assert Counter(labels[index] for index in order) == Counter(labels)
    assert {labels[index] for index in order[:3]} == {0, 1, 2}


def test_interleaving_avoids_class_block_rate_exposure():
    labels = [0] * 374 + [1] * 374 + [2] * 374 + [3] * 374
    order = list(BalancedInterleavedSampler(labels, seed=0))
    rates = np.asarray([0.0004 * (2 ** ((index + 1) // 500)) for index in range(len(labels))])
    exposure = [rates[[labels[index] == label for index in order]].mean() for label in range(4)]
    assert max(exposure) / min(exposure) < 1.02


def test_empty_labels_and_invalid_epochs_are_rejected():
    with pytest.raises(ValueError, match="empty"):
        BalancedInterleavedSampler([])
    with pytest.raises(ValueError, match="nonnegative"):
        BalancedInterleavedSampler([0]).set_epoch(-1)


def test_fresh_never_overwrites_an_existing_run(tmp_path):
    (tmp_path / "existing.net").write_text("preserve")
    with pytest.raises(FileExistsError, match="empty"):
        train_layer(None, None, 1, 1, tmp_path, task_id="3class", preprocessing="legacy")
    assert (tmp_path / "existing.net").read_text() == "preserve"


def test_no_implicit_evaluation_or_training_fallback(tmp_path):
    with pytest.raises(ValueError, match="separate API"):
        train_layer(None, None, 1, 1, tmp_path, mode="evaluate", task_id="3class", preprocessing="legacy")
    with pytest.raises(ValueError, match="Resume requires"):
        train_layer(None, None, 1, 1, tmp_path, mode="resume", task_id="3class", preprocessing="legacy")


def _tiny_case():
    torch = pytest.importorskip("torch")

    class TinySTDP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Linear(1, 1, bias=False)
            self.conv1.weight.requires_grad_(False)
            self.conv1.weight.fill_(0.4)
            self.stdp1 = SimpleNamespace(learning_rate=[(torch.tensor([0.001]), torch.tensor([-0.00075]))])
            self.spk_cnt1 = self.spk_cnt2 = self.spk_cnt3 = 0
            self.ctx = {}

        def forward(self, sample, layer_idx):
            assert layer_idx == 1
            self.spk_cnt1 += 1
            self.ctx = {"winners": [(0, 0, 0)], "sample": float(sample[0])}
            return sample

        def stdp(self, layer_idx):
            jitter = random.random() + np.random.random() + float(torch.rand(()))
            self.conv1.weight.add_(0.001 * (self.ctx["sample"] + 0.01 * jitter))

    dataset = torch.utils.data.TensorDataset(torch.arange(6, dtype=torch.float32).reshape(6, 1) / 10,
                                             torch.tensor([0, 0, 1, 1, 2, 2]))
    return torch, TinySTDP, dataset


def test_epoch_resume_restores_rng_model_and_scheduler(tmp_path):
    torch, model_type, dataset = _tiny_case()
    common = dict(task_id="3class", preprocessing="legacy_v31", seed=13,
                  batch_size=2, stop_c=0, save_every=1)
    uninterrupted = model_type()
    whole = train_layer(uninterrupted, dataset, 1, 3, tmp_path / "whole", **common)
    partial = model_type()
    train_layer(partial, dataset, 1, 1, tmp_path / "split", **common)
    resumed = model_type()
    continuation = train_layer(resumed, dataset, 1, 3, tmp_path / "split", mode="resume",
                               resume_path=tmp_path / "split" / "resume.pt", **common)
    assert torch.equal(uninterrupted.conv1.weight, resumed.conv1.weight)
    assert resumed.spk_cnt1 == uninterrupted.spk_cnt1 == 18
    assert whole["history"] == continuation["history"]
    assert whole["final_model_sha256"] == continuation["final_model_sha256"]
    assert all(row["presentations"] == 6 and row["stdp_update_calls"] == 6 for row in whole["history"])
    assert all(row["changed_feature_maps"] == 6 for row in whole["history"])


def test_plain_weights_cannot_be_misreported_as_resume(tmp_path):
    torch, model_type, dataset = _tiny_case()
    checkpoint = tmp_path / "saved_l1.net"
    torch.save(model_type().state_dict(), checkpoint)
    with pytest.raises(ValueError, match="Weights-only"):
        train_layer(model_type(), dataset, 1, 2, tmp_path, mode="resume", resume_path=checkpoint,
                    task_id="3class", preprocessing="legacy", batch_size=2)


def test_resume_rejects_a_different_task(tmp_path):
    _, model_type, dataset = _tiny_case()
    train_layer(model_type(), dataset, 1, 1, tmp_path, task_id="3class", preprocessing="legacy", batch_size=2)
    with pytest.raises(ValueError, match="configuration differs"):
        train_layer(model_type(), dataset, 1, 2, tmp_path, mode="resume", resume_path=tmp_path / "resume.pt",
                    task_id="4class", preprocessing="legacy", batch_size=2)


def test_resume_rejects_non_tensor_model_behavior_changes(tmp_path):
    _, model_type, dataset = _tiny_case()
    first = model_type()
    first.conv1_t = 10
    train_layer(first, dataset, 1, 1, tmp_path, task_id="3class", preprocessing="legacy", batch_size=2)
    changed = model_type()
    changed.conv1_t = 11
    with pytest.raises(ValueError, match="configuration differs"):
        train_layer(changed, dataset, 1, 2, tmp_path, mode="resume", resume_path=tmp_path / "resume.pt",
                    task_id="3class", preprocessing="legacy", batch_size=2)
