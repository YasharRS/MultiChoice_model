"""Prepare, extract and assemble exact spatial Conv3 first-event caches."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


SCHEMA = "conv3_spatial_first_bins_v1"
MANIFEST = "conv3_spatial_first_bins_manifest_v1"
GEOMETRY = (30, 400, 15, 15)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pooled_digest(count):
    return hashlib.sha256(np.ascontiguousarray(count, dtype="<u2").tobytes()).hexdigest()


def row_counts(row):
    codes = row.reshape(400, 225).astype(np.int32)
    codes += 31 * np.arange(400, dtype=np.int32)[:, None]
    return np.bincount(codes.ravel(), minlength=400 * 31).reshape(400, 31)[:, 1:].T


def shard_for(source, shards):
    return int.from_bytes(hashlib.sha256(source.encode()).digest()[:8], "little") % shards


def read_manifest(path):
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if (manifest["schema"] != MANIFEST or manifest["task"] not in {"3class", "4class"} or
            [row["index"] for row in manifest["rows"]] != list(range(len(manifest["rows"]))) or
            len(manifest["rows"]) != {"3class": 540, "4class": 720}[manifest["task"]]):
        raise ValueError("Unexpected extraction manifest or row order")
    return manifest


def cache_fields(manifest, manifest_path):
    return dict(schema=SCHEMA, task=manifest["task"], manifest_sha256=digest(manifest_path),
                rows_sha256=manifest["rows_sha256"], pooled_sha256=manifest["pooled_sha256"],
                checkpoint_sha256=manifest["checkpoint"]["checkpoint_sha256"],
                activation_sha256=manifest["checkpoint"]["activation_sha256"])


def write_cache(output, manifest, manifest_path, index, first, **extra):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, first_bin=first, index=np.asarray(index, dtype=np.int64),
                            geometry=np.array(GEOMETRY), **cache_fields(manifest, manifest_path), **extra)
    temporary.replace(output)


def verify_rows(manifest, index, first):
    if first.dtype != np.uint8 or first.shape != (len(index), 90000) or np.any(first > 30):
        raise ValueError("Unexpected spatial first-bin array")
    for i, first_row in zip(index, first):
        if pooled_digest(row_counts(first_row)) != manifest["rows"][i]["pooled_sha256"]:
            raise ValueError(f"Pooled first-event parity failed for exact visual row {i}")


def extract(manifest_path, output, device, shard, shards, data_root=None, weight_root=None,
            checkpoint=None, metadata=None):
    import torch
    from PIL import Image
    from vision.config import get_task
    from vision.frozen_case_cache import bind_input
    from vision.frozen_cases import SharedFrozenExtractor, restore_learned_case
    from vision.checkpoints import state_sha256
    from vision.preprocessing import S1Transform

    manifest = read_manifest(manifest_path)
    if not (0 <= shard < shards):
        raise ValueError("Invalid zero-based shard number")
    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise RuntimeError("The frozen extraction worker requires CUDA")
    torch.cuda.set_device(torch.device(device))
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = Path(data_root) / get_task(manifest["task"]).data_subdir / "test_noisy"
    job = manifest["checkpoint_job"]
    weight_root = "/kaggle/input" if weight_root is None else weight_root
    checkpoint = bind_input(weight_root, "best.net", job["weight_sha256"]) if checkpoint is None else checkpoint
    metadata = bind_input(weight_root, "best.json", job["metadata_sha256"]) if metadata is None else metadata
    model, restored = restore_learned_case(checkpoint, metadata, manifest["task"], device,
                                           expected_metadata_sha256=job["metadata_sha256"])
    if restored != manifest["checkpoint"]:
        raise ValueError("Frozen case parameter, checkpoint or physical activation identity differs")
    activation = SharedFrozenExtractor.activation_signature(model)
    transform = S1Transform("gray_background")
    if model.extract_conv3(transform(Image.new("L", (256, 256), 127)).to(device)).events.any().item():
        raise ValueError("An exact gray blank generated Conv3 events")
    rows = [row for row in manifest["rows"] if shard_for(row["source_id"], shards) == shard]
    index = [row["index"] for row in rows]
    first = np.empty((len(rows), 90000), dtype=np.uint8)
    time_classes = torch.arange(1, 31, dtype=torch.uint8, device=device).reshape(30, 1, 1, 1)
    started = time.monotonic()
    for j, row in enumerate(rows):
        path = base / row["relative_path"]
        if digest(path) != row["image_sha256"]:
            raise ValueError(f"Pinned stimulus JPEG bytes changed for row {row['index']}")
        with Image.open(path) as image:
            spikes = transform(image).to(device)
        events = model.extract_conv3(spikes).events
        if (tuple(events.shape) != GEOMETRY or events.dtype != torch.uint8 or
                (events.sum(dim=0).amax().item() > 1)):
            raise ValueError("Invalid first-crossing event structure")
        first[j] = (events * time_classes).amax(dim=0).reshape(-1).cpu().numpy()
        verify_rows(manifest, index[j:j + 1], first[j:j + 1])
        if (j + 1) % 50 == 0 or j + 1 == len(rows):
            print(json.dumps(dict(task=manifest["task"], shard=shard, done=j + 1, total=len(rows),
                                  seconds=round(time.monotonic() - started, 2))), flush=True)
    if state_sha256(model) != restored["parameter_sha256"] or SharedFrozenExtractor.activation_signature(model) != activation:
        raise ValueError("Frozen weights or physical activation changed during extraction")
    write_cache(output, manifest, manifest_path, index, first, shard=shard, shards=shards,
                gpu=torch.cuda.get_device_name(torch.device(device)), elapsed_s=time.monotonic() - started)


def assemble(manifest_path, output, parts):
    manifest = read_manifest(manifest_path)
    first = np.empty((len(manifest["rows"]), 90000), dtype=np.uint8)
    seen = np.zeros(len(first), dtype=bool)
    cache = cache_fields(manifest, manifest_path)
    shard_count = len(parts)
    received = set()
    for part in parts:
        with np.load(part, allow_pickle=False) as data:
            if any(data[key].item() != value for key, value in cache.items()) or not np.array_equal(data["geometry"], GEOMETRY):
                raise ValueError(f"Shard provenance differs: {part}")
            indices, cells = data["index"], data["first_bin"]
            shard = data["shard"].item()
            if data["shards"].item() != shard_count or not 0 <= shard < shard_count or shard in received:
                raise ValueError(f"Duplicate or unexpected shard: {part}")
        expected = [row["index"] for row in manifest["rows"] if shard_for(row["source_id"], shard_count) == shard]
        if not np.array_equal(indices, expected) or np.any(seen[indices]):
            raise ValueError(f"Bad shard row order or duplicated rows: {part}")
        verify_rows(manifest, indices, cells)
        first[indices] = cells
        seen[indices] = True
        received.add(shard)
    if not seen.all():
        raise ValueError("Incomplete spatial extraction")
    write_cache(output, manifest, manifest_path, np.arange(len(first)), first,
                shard_sha256=np.asarray([digest(part) for part in parts]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="action", required=True)
    worker = stages.add_parser("extract")
    worker.add_argument("--manifest", required=True, type=Path)
    worker.add_argument("--output", required=True, type=Path)
    worker.add_argument("--device", default="cuda:0")
    worker.add_argument("--shard", default=0, type=int)
    worker.add_argument("--shards", default=1, type=int)
    worker.add_argument("--data-root", required=True, type=Path)
    worker.add_argument("--weight-root", type=Path)
    worker.add_argument("--checkpoint", type=Path)
    worker.add_argument("--metadata", type=Path)
    combine = stages.add_parser("assemble")
    combine.add_argument("--manifest", required=True, type=Path)
    combine.add_argument("--output", required=True, type=Path)
    combine.add_argument("parts", nargs="+", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.action == "assemble":
        assemble(args.manifest, args.output, args.parts)
    else:
        extract(args.manifest, args.output, args.device, args.shard, args.shards,
                args.data_root, args.weight_root, args.checkpoint, args.metadata)


if __name__ == "__main__":
    main()
