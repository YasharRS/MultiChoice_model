"""Recover the trained model tensors from authorized starting weights and the learned differences."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def state_hash(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        t = value.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str((tuple(t.shape), str(t.dtype))).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def restore(task, initial, inputs, out):
    pins = json.loads((HERE / "learned_updates.json").read_text())[task]
    update, metadata = inputs / task / "update.npy", inputs / task / "training.json"
    for p, key in [(initial, "initial"), (update, "update"), (metadata, "metadata")]:
        if digest(p) != pins[key + "_sha256"]:
            raise ValueError(f"Wrong task or file hash: {p}")
    original = json.loads(metadata.read_bytes())
    if original["task"] != task or original["weight_sha256"] != pins["original_trained_sha256"]:
        raise ValueError("Unexpected training identity")
    state = torch.load(initial, map_location="cpu", weights_only=True)
    delta = torch.from_numpy(np.load(update, allow_pickle=False))
    for name in pins["changed"]:
        if state[name].shape != delta.shape:
            raise ValueError(f"Wrong update shape for {name}")
        state[name] = (state[name].double() + delta).to(state[name].dtype)
    result = state_hash(state)
    if result != original["parameter_sha256"] or result != pins["state_sha256"]:
        raise ValueError("Rebuilt parameters differ from the trained model")
    out.mkdir(parents=True, exist_ok=False)
    weight = out / "best.net"
    torch.save(state, weight)
    adjusted = dict(original, weight_sha256=digest(weight))
    (out / "best.json").write_text(json.dumps(adjusted, indent=2) + "\n", encoding="utf8")
    source = HERE.parents[1] / "publication" / "r10" / task / "extraction.json"
    manifest = json.loads(source.read_bytes())
    identity = manifest["checkpoint"]
    if identity["parameter_sha256"] != result or identity["checkpoint_sha256"] != original["weight_sha256"]:
        raise ValueError("Mismatched extraction configuration")
    manifest["original_checkpoint"] = identity.copy()
    identity["checkpoint_sha256"] = adjusted["weight_sha256"]
    identity["checkpoint_metadata_sha256"] = digest(out / "best.json")
    manifest["checkpoint_job"] = dict(weight_sha256=identity["checkpoint_sha256"],
                                      metadata_sha256=identity["checkpoint_metadata_sha256"])
    (out / "extraction.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print(task, "matched trained parameter SHA-256", result)
    print("Rebuilt metadata SHA-256", digest(out / "best.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["3class", "4class"])
    p.add_argument("initial", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    restore(a.task, a.initial, a.inputs, a.out)
