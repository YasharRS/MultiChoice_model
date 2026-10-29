"""Explicit, optional STDP training. Importing this module never starts training.

Evaluation must load its complete checkpoint separately. A bare legacy ``.net``
file is an initialization, not an exact interrupted-training resume. New resume
files describe an epoch boundary and retain the random and scheduler states.
The supplied model's learning rates are intentionally not changed here.
"""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


RESUME_FORMAT = "vision_stdp_epoch_resume"
RESUME_VERSION = 1


class BalancedInterleavedSampler:
    """Shuffle within each class, then present one item per available class.

    Every index is visited exactly once. For unequal class sizes, exhausted
    classes leave later rounds; samples are neither duplicated nor discarded.
    The sampler deliberately avoids Torch imports and works with DataLoader.
    """

    def __init__(self, labels: Sequence[int], seed: int = 0) -> None:
        self.labels = tuple(int(label) for label in labels)
        if not self.labels:
            raise ValueError("Training labels must not be empty.")
        if seed < 0:
            raise ValueError("seed must be nonnegative")
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.labels)

    def __iter__(self) -> Iterable[int]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
        buckets: dict[int, list[int]] = {}
        for index, label in enumerate(self.labels):
            buckets.setdefault(label, []).append(index)
        for bucket in buckets.values():
            rng.shuffle(bucket)
        positions = dict.fromkeys(buckets, 0)
        active = sorted(buckets)
        while active:
            order = list(active)
            rng.shuffle(order)
            for label in order:
                position = positions[label]
                yield buckets[label][position]
                positions[label] = position + 1
            active = [label for label in active if positions[label] < len(buckets[label])]


def _dataset_labels(dataset: Any, seen: set[int] | None = None) -> list[int]:
    seen = set() if seen is None else seen
    if id(dataset) in seen:
        raise ValueError("Circular dataset wrapper")
    seen.add(id(dataset))
    if hasattr(dataset, "indices") and hasattr(dataset, "dataset"):
        labels = _dataset_labels(dataset.dataset, seen)
        return [labels[int(index)] for index in dataset.indices]
    for attribute in ("targets", "labels"):
        if hasattr(dataset, attribute):
            labels = getattr(dataset, attribute)
            if len(labels) == len(dataset):
                return [int(label) for label in labels]
    for attribute in ("manifest", "samples"):
        if hasattr(dataset, attribute):
            records = getattr(dataset, attribute)
            if len(records) == len(dataset):
                return [int(record.label if hasattr(record, "label") else record[1]) for record in records]
    if hasattr(dataset, "tensors") and len(dataset.tensors) >= 2:
        return [int(label) for label in dataset.tensors[-1]]
    if hasattr(dataset, "dataset"):
        labels = _dataset_labels(dataset.dataset, seen)
        if len(labels) != len(dataset):
            raise ValueError("Dataset wrapper changes order/length without explicit indices.")
        return labels
    raise ValueError("Cannot read labels without loading images; pass labels= explicitly.")


def _sample_keys(dataset: Any, seen: set[int] | None = None) -> list[str] | None:
    seen = set() if seen is None else seen
    if id(dataset) in seen:
        raise ValueError("Circular dataset wrapper")
    seen.add(id(dataset))
    if hasattr(dataset, "indices") and hasattr(dataset, "dataset"):
        keys = _sample_keys(dataset.dataset, seen)
        return None if keys is None else [keys[int(index)] for index in dataset.indices]
    for attribute in ("manifest", "samples"):
        if hasattr(dataset, attribute):
            records = getattr(dataset, attribute)
            if len(records) == len(dataset):
                return [str(record.path if hasattr(record, "path") else record[0]) for record in records]
    if hasattr(dataset, "dataset"):
        return _sample_keys(dataset.dataset, seen)
    return None


def _dataset_fingerprint(dataset: Any, labels: Sequence[int], config: Mapping[str, Any]) -> str:
    """Hash labels plus available source files or TensorDataset contents.

    Opaque custom datasets should supply ``config['dataset_fingerprint']`` and
    include any stochastic-transform settings in ``config``.
    """
    digest = hashlib.sha256()
    digest.update(np.asarray(labels, dtype=np.int64).tobytes())
    supplied = config.get("dataset_fingerprint")
    if supplied is not None:
        digest.update(str(supplied).encode("utf-8"))
    keys = _sample_keys(dataset)
    if keys is not None:
        for key in keys:
            digest.update(key.encode("utf-8"))
            path = Path(key)
            if not path.is_file():
                if supplied is None:
                    raise ValueError("Training source is not a file; provide config['dataset_fingerprint'].")
                continue
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
    elif hasattr(dataset, "tensors"):
        for tensor in dataset.tensors:
            tensor = tensor.detach().cpu().contiguous()
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(str(tensor.dtype).encode())
            digest.update(tensor.numpy().tobytes())
    elif supplied is None:
        raise ValueError("Opaque training dataset requires config['dataset_fingerprint'].")
    return digest.hexdigest()


def _state_hash(model: Any) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        tensor = tensor.detach().cpu().contiguous()
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _model_behavior(model: Any) -> dict[str, Any]:
    """Capture non-tensor settings which a state_dict cannot restore."""
    result = {}
    names = [f"conv{layer}_t" for layer in (1, 2, 3)]
    names += [name for layer in (1, 2, 3) for name in (f"k{layer}", f"r{layer}")]
    names += ["adaptive_stdp_schedule", "stdp_growth_interval", "stdp_growth_factor",
              "stdp_depression_ratio", "max_ap"]
    for name in names:
        if hasattr(model, name):
            value = getattr(model, name)
            if hasattr(value, "item"):
                value = value.item()
            if not isinstance(value, (bool, int, float, str)):
                raise ValueError(f"Unsupported non-tensor model setting: {name}")
            result[name] = value
    return result


def _capture_rng(torch: Any) -> dict[str, Any]:
    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "generator": state[0], "keys": state[1].tolist(), "position": int(state[2]),
            "has_gauss": int(state[3]), "cached_gaussian": float(state[4]),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng(torch: Any, saved: Mapping[str, Any]) -> None:
    random.setstate(saved["python"])
    state = saved["numpy"]
    np.random.set_state((state["generator"], np.asarray(state["keys"], dtype=np.uint32),
                         int(state["position"]), int(state["has_gauss"]), float(state["cached_gaussian"])))
    torch.set_rng_state(saved["torch_cpu"].cpu())
    if saved["torch_cuda"]:
        if len(saved["torch_cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA device count differs from the resume checkpoint.")
        torch.cuda.set_rng_state_all([state.cpu() for state in saved["torch_cuda"]])


def _atomic_save(torch: Any, payload: Any, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _atomic_json(payload: Any, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def train_layer(
    model: Any,
    dataset: Any,
    layer_idx: int,
    epochs: int,
    output_dir: str | Path,
    *,
    mode: str = "fresh",
    resume_path: str | Path | None = None,
    seed: int = 0,
    batch_size: int = 32,
    stop_c: float = 0.001,
    save_every: int = 10,
    labels: Sequence[int] | None = None,
    task_id: str,
    preprocessing: str,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Train one layer only, in its own explicitly selected output directory.

    ``fresh`` never loads any checkpoint. It starts a new run from the caller's
    model state, whose hash is recorded. ``resume`` restores this module's full
    epoch-boundary checkpoint and verifies task/data/configuration identity.
    No automatic evaluation-to-training or missing-layer fallback exists.

    ``epochs`` is the target total epoch count, so a completed boundary can be
    extended explicitly. To train another layer, choose another output directory.
    A completed epoch is saved after every epoch; ``save_every`` additionally
    retains numbered snapshots. The model's existing STDP schedule is preserved.
    """
    if mode not in {"fresh", "resume"}:
        raise ValueError("mode must be 'fresh' or 'resume'; evaluation is a separate API.")
    if layer_idx not in {1, 2, 3}:
        raise ValueError("layer_idx must be 1, 2, or 3")
    if epochs < 1 or batch_size < 1 or save_every < 1 or not 0 <= stop_c <= 0.25:
        raise ValueError("Invalid epoch, batch, checkpoint interval, or convergence threshold.")
    if not task_id or not preprocessing:
        raise ValueError("task_id and preprocessing must identify this training run.")
    output = Path(output_dir)
    if mode == "fresh":
        if resume_path is not None:
            raise ValueError("Fresh training does not accept resume_path.")
        if output.exists() and any(output.iterdir()):
            raise FileExistsError("Fresh training requires an empty layer-specific output directory.")
    elif resume_path is None:
        raise ValueError("Resume requires a complete epoch-boundary resume_path.")
    elif Path(resume_path).resolve().parent != output.resolve():
        raise ValueError("Resume output_dir must be the checkpoint's layer-specific directory.")

    # Torch is deliberately lazy: importing training never installs packages,
    # allocates a GPU, loads weights, or initiates training.
    import torch
    from torch.utils.data import DataLoader

    requested_labels = list(map(int, labels)) if labels is not None else _dataset_labels(dataset)
    if len(requested_labels) != len(dataset):
        raise ValueError("Training labels are not aligned with dataset rows.")
    sampler = BalancedInterleavedSampler(requested_labels, seed)
    normalized_config = json.loads(json.dumps(dict(config or {}), sort_keys=True, allow_nan=False))
    device = next(model.parameters()).device
    identity = {
        "task_id": str(task_id), "preprocessing": str(preprocessing), "layer_idx": int(layer_idx),
        "seed": int(seed), "batch_size": int(batch_size), "stop_c": float(stop_c),
        "sample_count": len(dataset), "class_counts": dict(sorted(Counter(map(str, requested_labels)).items())),
        "dataset_fingerprint": _dataset_fingerprint(dataset, requested_labels, normalized_config),
        "config": normalized_config,
        "model_class": type(model).__module__ + "." + type(model).__qualname__,
        "model_behavior": _model_behavior(model),
        "environment": {"python": platform.python_version(), "numpy": str(np.__version__),
                        "torch": str(torch.__version__), "device_type": device.type,
                        "cuda_devices": int(torch.cuda.device_count())},
    }
    start_epoch = 0
    history: list[dict[str, Any]] = []
    initial_hash = _state_hash(model)
    if mode == "resume":
        payload = torch.load(Path(resume_path), map_location=device, weights_only=True)
        if not isinstance(payload, dict) or payload.get("format") != RESUME_FORMAT:
            raise ValueError("Weights-only .net files are not exact resumes; initialize explicitly and start a fresh run.")
        required = {"version", "identity", "completed_epoch", "model_state_dict", "scheduler_counters",
                    "rng_state", "sampler_epoch", "sampler_seed", "history", "initial_model_sha256"}
        if required - payload.keys() or payload["version"] != RESUME_VERSION:
            raise ValueError("Incomplete or unsupported STDP resume checkpoint.")
        if payload["identity"] != identity or payload["sampler_seed"] != seed:
            raise ValueError("Resume task, data, preprocessing, environment, or training configuration differs.")
        start_epoch = int(payload["completed_epoch"])
        if int(payload["sampler_epoch"]) != start_epoch or epochs < start_epoch:
            raise ValueError("Resume epoch is inconsistent with the requested epoch budget.")
        counters = payload["scheduler_counters"]
        if set(counters) != {"spk_cnt1", "spk_cnt2", "spk_cnt3"}:
            raise ValueError("Resume checkpoint has incomplete STDP scheduler counters.")
        model.load_state_dict(payload["model_state_dict"], strict=True)
        for key, value in counters.items():
            setattr(model, key, int(value))
        _restore_rng(torch, payload["rng_state"])
        history = list(payload["history"])
        if len(history) != start_epoch:
            raise ValueError("Resume history is inconsistent with completed_epoch.")
        initial_hash = payload["initial_model_sha256"]
    else:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        for key in ("spk_cnt1", "spk_cnt2", "spk_cnt3"):
            if not hasattr(model, key):
                raise ValueError("Model lacks the explicit STDP scheduler counters.")

    output.mkdir(parents=True, exist_ok=True)
    _atomic_json({"identity": identity, "initial_model_sha256": initial_hash,
                  "resume_format": RESUME_FORMAT, "resume_version": RESUME_VERSION}, output / "run.json")
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=0)
    log_path = output / "training_log.jsonl"
    # The resume checkpoint is authoritative; discard partial-epoch/stale logs.
    with log_path.open("w", encoding="utf-8") as stream:
        for row in history:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    model.train()
    layer = getattr(model, f"conv{layer_idx}")
    stdp = getattr(model, f"stdp{layer_idx}")
    resume_file = output / "resume.pt"
    weights_file = output / f"saved_l{layer_idx}.net"
    for epoch in range(start_epoch + 1, epochs + 1):
        sampler.set_epoch(epoch)
        per_class = {str(label): {"presentations": 0, "winners": 0, "stdp_update_calls": 0,
                                 "changed_update_images": 0, "changed_feature_maps": 0,
                                 "ltp_sum": 0.0} for label in sorted(set(requested_labels))}
        for inputs, targets in loader:
            for sample, target in zip(inputs, targets):
                stats = per_class[str(int(target))]
                stats["presentations"] += 1
                model(sample.to(device), layer_idx)
                winners = model.ctx.get("winners")
                winners = [] if winners is None else winners
                stats["winners"] += len(winners)
                feature_ids = sorted({int(winner[0]) for winner in winners})
                before = layer.weight[feature_ids].detach().clone() if feature_ids else None
                stats["ltp_sum"] += float(stdp.learning_rate[0][0].item())
                result = model.stdp(layer_idx)
                if feature_ids and result is not False:
                    stats["stdp_update_calls"] += 1
                    changed = (layer.weight[feature_ids].detach() != before).reshape(len(feature_ids), -1).any(dim=1)
                    changed_count = int(changed.sum().item())
                    stats["changed_feature_maps"] += changed_count
                    stats["changed_update_images"] += int(changed_count > 0)
        for stats in per_class.values():
            stats["mean_ltp"] = stats.pop("ltp_sum") / stats["presentations"]
        weights = layer.weight.detach()
        convergence = float((weights * (1.0 - weights)).mean().item())
        if not np.isfinite(convergence):
            raise FloatingPointError("STDP produced nonfinite convergence statistics.")
        row = {"epoch": epoch, "presentations": sum(s["presentations"] for s in per_class.values()),
               "stdp_update_calls": sum(s["stdp_update_calls"] for s in per_class.values()),
               "changed_feature_maps": sum(s["changed_feature_maps"] for s in per_class.values()),
               "C": convergence, "per_class": per_class}
        history.append(row)
        payload = {"format": RESUME_FORMAT, "version": RESUME_VERSION, "identity": identity,
                   "completed_epoch": epoch, "target_epochs": epochs, "model_state_dict": model.state_dict(),
                   "scheduler_counters": {key: int(getattr(model, key)) for key in ("spk_cnt1", "spk_cnt2", "spk_cnt3")},
                   "rng_state": _capture_rng(torch), "sampler_epoch": epoch, "sampler_seed": seed,
                   "history": history, "initial_model_sha256": initial_hash}
        _atomic_save(torch, payload, resume_file)
        if epoch % save_every == 0:
            _atomic_save(torch, payload, output / f"resume_epoch_{epoch:04d}.pt")
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(f"Layer {layer_idx}, epoch {epoch}: {row['presentations']} images, "
              f"{row['stdp_update_calls']} STDP calls, C={convergence:.6g}")
        if convergence < stop_c:
            break

    _atomic_save(torch, model.state_dict(), weights_file)
    last = history[-1]
    with (output / "convergence.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "presentations", "stdp_update_calls", "changed_feature_maps", "C"])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in history)
    summary = {"completed": True, "mode": mode, "layer_idx": layer_idx, "task_id": task_id,
               "preprocessing": preprocessing, "completed_epoch": last["epoch"],
               "target_epochs": epochs, "converged_by_threshold": last["C"] < stop_c,
               "final_C": last["C"], "initial_model_sha256": initial_hash,
               "final_model_sha256": _state_hash(model), "weights_path": str(weights_file),
               "resume_path": str(resume_file), "history": history}
    _atomic_json(summary, output / f"saved_l{layer_idx}.complete.json")
    return summary
