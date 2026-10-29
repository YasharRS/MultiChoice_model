"""Explicit task-bound loading; no silent random or cross-task fallback."""
import hashlib
import json
from pathlib import Path

import torch


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_sha256(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tuple(tensor.shape), str(tensor.dtype))).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def load_evaluation_checkpoint(model, spec, weights_root, device="cpu"):
    root = Path(weights_root).resolve()
    path = (root / spec.checkpoint_relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise FileNotFoundError(f"Missing {spec.task_id} checkpoint: {path}")
    marker = None
    marker_path = path.with_suffix(".complete.json")
    if spec.marker_required:
        if not marker_path.is_file():
            raise ValueError(f"Task provenance marker required: {marker_path}")
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if (marker.get("dataset_mode") != spec.task_id or marker.get("completed") is not True
                or marker.get("layer_idx") != 3 or marker.get("weight_file") != path.name):
            raise ValueError("Checkpoint marker task/completion/layer does not match configuration")
    digest = file_sha256(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "conv3.weight" not in payload:
        raise ValueError("Expected a complete plain v31-compatible model state dictionary")
    # Duplicated STDP references must refer to the same stored convolution weights.
    for i in (1, 2, 3):
        alias = f"stdp{i}.conv_layer.weight"
        if alias in payload and not torch.equal(payload[f"conv{i}.weight"], payload[alias]):
            raise ValueError(f"Conflicting convolution/STDP weight aliases in layer {i}")
    model.load_state_dict(payload, strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        if not bool(torch.isfinite(parameter).all()):
            raise ValueError("Non-finite checkpoint parameters")
    for layer in (model.conv1, model.conv2, model.conv3):
        if bool(((layer.weight < 0) | (layer.weight > 1)).any()):
            raise ValueError("Expected excitatory bounded [0,1] weights")
    return dict(task_id=spec.task_id, checkpoint_path=str(path), checkpoint_sha256=digest,
                checkpoint_kind=spec.checkpoint_kind, completion_marker=marker,
                parameter_sha256=state_sha256(model),
                task_binding="explicit_task_config_and_marker" if marker else
                "explicit_legacy_W4V1_path_no_historical_task_marker")
