"""Notebook payload for the paired Conv3 spatial readout experiment."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic
from zipfile import ZipFile


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def unpack(bundle, expected, target):
    check(sha256(bundle).hexdigest() == expected, "Archived source or vendor differs")
    with ZipFile(BytesIO(bundle)) as archive:
        names = archive.namelist()
        check(len(set(names)) == len(names)
              and all((target / name).resolve().is_relative_to(target.resolve()) for name in names),
              "Invalid source archive members")
        archive.extractall(target)


def array_identity(array):
    return dict(shape=list(array.shape), dtype=str(array.dtype), sha256=sha256(array.tobytes()).hexdigest())


def fine_counts(events):
    """Two equally spaced lattices partition the same 15×15 event map."""
    check(tuple(events.shape) == (5, 400, 15, 15), "Unexpected Conv3 prefix shape")
    return events.reshape(5, 400, 5, 3, 5, 3).sum(axis=(3, 5))


def asset_loader(fixture, scratch):
    """Read the same bytes from the official dataset or a private pinned shard."""
    from vision.frozen_case_cache import bind_input

    root = Path("/kaggle/input")
    model = fixture["model"]
    portable = fixture.get("portable_sha256")
    if portable:
        archive_path = bind_input(root, f"payload-{portable}.bin", portable)
        weights, metadata = scratch / "best.net", scratch / "best.json"
        with ZipFile(archive_path) as archive:
            names = archive.namelist()
            expected = ["best.net", "best.json", *(f"images/{row['index']}.jpg" for row in fixture["rows"])]
            check(sorted(names) == sorted(expected), "Portable shard has unexpected contents")
            weights.write_bytes(archive.read("best.net"))
            metadata.write_bytes(archive.read("best.json"))

        def load(row):
            with ZipFile(archive_path) as archive:
                return archive.read(f"images/{row['index']}.jpg")

        return weights, metadata, load

    from vision.config import get_task

    roots = {path.resolve() for path in (root / "datasets/yasharrs/eth-animal", root / "eth-animal",
                                         root / "yasharrs/eth-animal") if path.is_dir()}
    check(len(roots) == 1, "The pinned eth-animal mount is absent or ambiguous")
    folder = (roots.pop() / get_task(fixture["task"]).data_subdir / "test_noisy").resolve()
    check(folder.is_dir(), "Expected original noisy image directory")
    weights = bind_input(root, "best.net", model["checkpoint_sha256"])
    metadata = bind_input(root, "best.json", model["checkpoint_metadata_sha256"])

    def load(row):
        path = (folder / row["relative_path"]).resolve(strict=True)
        check(path.is_relative_to(folder), "Image escaped its original dataset")
        return path.read_bytes()

    return weights, metadata, load


def extract(fixture, run, output, scratch):
    import numpy as np
    from PIL import Image
    import torch
    import SpykeTorch
    from vision.checkpoints import state_sha256
    from vision.frozen_cases import SharedFrozenExtractor, event_summaries, restore_learned_case
    from vision.preprocessing import S1Transform
    from vision.telemetry import GPUMonitor

    check(all(Path(module.__file__).resolve().is_relative_to(scratch.resolve())
              for name, module in sys.modules.items()
              if name.split(".")[0] in ("vision", "SpykeTorch") and getattr(module, "__file__", None)),
          "Source imported outside the pinned archive")
    check(torch.cuda.is_available() and torch.version.cuda == "12.8" and str(torch.__version__) == "2.11.0+cu128",
          "The pinned Torch/CUDA runtime is required")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    devices = list(range(min(2, torch.cuda.device_count())))
    names = [torch.cuda.get_device_name(index) for index in devices]
    check(devices and all(torch.cuda.get_device_capability(index) == (7, 5) for index in devices),
          "No actual T4 GPU is available")
    weights, metadata, load = asset_loader(fixture, scratch)
    expected = fixture["model"]
    check(digest(weights) == expected["checkpoint_sha256"]
          and digest(metadata) == expected["checkpoint_metadata_sha256"], "Original trained weights differ")

    run.update(status="running", torch=str(torch.__version__), cuda_runtime=torch.version.cuda,
               gpu_devices=names, fixture_sha256=sha256(canonical(fixture)).hexdigest(),
               checkpoint=expected, published_chunks=[], completed=0)
    report_path = output / "report.json"
    save(report_path, run)
    mutex = Lock()

    def worker(index):
        rows = fixture["rows"][index::len(devices)]
        device = torch.device(f"cuda:{index}")
        with torch.cuda.device(device), torch.inference_mode():
            model, identity = restore_learned_case(weights, metadata, fixture["task"], device,
                                                    expected_metadata_sha256=expected["checkpoint_metadata_sha256"])
            check(identity == expected, "Physical SNN identity differs")
            activation = SharedFrozenExtractor.activation_signature(model)
            transform = S1Transform("gray_background", timesteps=30)
            for start in range(0, len(rows), 16):
                batch = rows[start:start + 16]
                counts, proof = [], []
                for row in batch:
                    payload = load(row)
                    check(sha256(payload).hexdigest() == row["jpeg_sha256"], "Original image SHA256 differs")
                    with Image.open(BytesIO(payload)) as image:
                        check(image.size == (256, 256) and image.format == "JPEG", "Original JPEG geometry differs")
                        activity = model.extract_conv3(transform(image).to(device))
                    pooled = event_summaries(activity)
                    actual = {key: array_identity(pooled[key]) for key in ("global_sum", "regional_sum")}
                    check(actual == row["expected_conv3"], f"Archived Conv3 parity failed at image {row['index']}")
                    fine = fine_counts(activity.events[:5]).cpu().numpy().astype(np.uint8)
                    check(int(fine.max()) <= 9 and np.array_equal(fine.sum((-2, -1)), pooled["global_sum"][:5]),
                          "The two spatial scales do not contain the same spikes")
                    counts.append(fine)
                    proof.append(dict(index=row["index"], jpeg_sha256=row["jpeg_sha256"], conv3=actual))
                path = output / f"gpu{index}_{start:03}.npz"
                with path.open("xb") as stream:
                    np.savez_compressed(stream, ids=np.array([row["index"] for row in batch], dtype=np.int32),
                                        fine=np.stack(counts))
                with mutex:
                    run["completed"] += len(batch)
                    run["published_chunks"].append(dict(file=path.name, sha256=digest(path), rows=proof, device=index))
                    save(report_path, run)
                    print("WANG_PROGRESS " + json.dumps(dict(
                        phase="extracting_early_spatial_Conv3", task=fixture["task"],
                        condition=fixture["shard"], stage_samples_done=run["completed"],
                        stage_samples_total=run["planned"])), flush=True)
            check(state_sha256(model) == identity["parameter_sha256"]
                  and SharedFrozenExtractor.activation_signature(model) == activation,
                  "Frozen SNN parameters or thresholds changed")
        return index

    monitor = GPUMonitor(run["ref"], 1, output, interval_seconds=5).start()
    try:
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            done = list(pool.map(worker, devices))
    finally:
        monitor.stop()
    check(done == devices and run["completed"] == run["planned"], "Incomplete Conv3 extraction")
    run.update(status="complete", weights_unchanged=True, exact_Conv3_replayed=True)


def execute(fixture, job, source, vendor, output):
    started = monotonic()
    output.mkdir(parents=True, exist_ok=False)
    run = dict(schema="goal46_conv3_spatial_extraction_v1", ref=job["ref"], version_number=1,
               task=fixture["task"], shard=fixture["shard"], planned=len(fixture["rows"]),
               status="starting", snn_training=False, native_paths=0)
    save(output / "report.json", run)
    try:
        check(sha256(canonical(fixture)).hexdigest() == job["fixture_sha256"], "Embedded fixture differs")
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
            os.environ[var] = "1"
        with TemporaryDirectory(prefix="conv3-spatial-") as name:
            scratch = Path(name)
            unpack(source, job["source_sha256"], scratch)
            unpack(vendor, job["vendor_sha256"], scratch / "_vendor")
            sys.path[:0] = [str(scratch / "_vendor"), str(scratch)]
            extract(fixture, run, output, scratch)
    except Exception as error:
        run.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        run["wall_seconds"] = monotonic() - started
        save(output / "report.json", run)

