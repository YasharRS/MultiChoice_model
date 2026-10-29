"""Independent, resumable frozen-weight experiments for each task/profile."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .checkpoints import file_sha256, load_evaluation_checkpoint, state_sha256
from .config import TASKS, resolve_roots
from .data import task_manifests
from .evaluation import evaluate_representation
from .model import VisionModel
from .preprocessing import PROFILES, S1Transform, SPYKETORCH_COMMIT
from .reporting import paired_changes, _channel_diagnostics, baseline_comparison

REPRESENTATIONS = ("temporal_potentials", "temporal_event_counts")


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def environment():
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("torch", "torchvision", "numpy", "Pillow", "scikit-learn", "SpykeTorch-miladmozafari"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not_installed"
    try:
        direct = importlib.metadata.distribution("SpykeTorch-miladmozafari").read_text("direct_url.json")
        result["spyketorch_commit"] = json.loads(direct or "{}").get("vcs_info", {}).get("commit_id")
    except importlib.metadata.PackageNotFoundError:
        result["spyketorch_commit"] = None
    return result


def _smoke_subset(manifests, limit):
    if not limit:
        return manifests
    result = {}
    for split in ("train_clean", "test_clean"):
        selected = []
        counts = {}
        for sample in manifests[split]:
            if counts.get(sample.label, 0) < limit:
                selected.append(sample)
                counts[sample.label] = counts.get(sample.label, 0) + 1
        result[split] = selected
    sources = {s.source_id for s in result["test_clean"]}
    result["test_noisy"] = [s for s in manifests["test_noisy"] if s.source_id in sources]
    return result


def _manifest_fingerprint(manifests):
    # Hash decoded input files, not only path strings or timestamps.
    return {split: [dict(relative_path=s.relative_path, label=s.label,
                         source_id=s.source_id, noise_level=s.noise_level,
                         file_sha256=file_sha256(s.path)) for s in rows]
            for split, rows in manifests.items()}


def extract_features(manifests, model, transform, cache_dir, identity, full_spatial=False):
    """Stream every image once into small temporal summaries, never into RAM batches."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    marker = cache_dir / "complete.json"
    expected = fingerprint(identity)
    if marker.is_file():
        saved = json.loads(marker.read_text())
        if saved.get("schema_version") != 2 or "file_sha256" not in saved:
            raise ValueError("Incompatible cache schema; regenerate it with this vision package")
        if saved["identity_sha256"] != expected or fingerprint(saved.get("identity")) != expected:
            raise ValueError("Incompatible cache identity; old geometry must not be reused")
        expected_names = {f"{representation}_{split}.npy" for representation in REPRESENTATIONS
                          for split in manifests} | {f"samples_{split}.json" for split in manifests}
        if full_spatial:
            expected_names |= {f"unpooled_{kind}_{split}.npy" for kind in ("potentials", "events")
                               for split in manifests}
        if not expected_names.issubset(saved["file_sha256"]):
            raise ValueError("Cache provenance manifest is incomplete")
        for name, digest in saved["file_sha256"].items():
            if Path(name).name != name:
                raise ValueError("Unsafe cache manifest filename")
            if not (cache_dir / name).is_file() or file_sha256(cache_dir / name) != digest:
                raise ValueError(f"Incomplete or corrupted cache: {name}")
        for split, samples in manifests.items():
            recorded = json.loads((cache_dir / f"samples_{split}.json").read_text())
            if recorded != [asdict(s) for s in samples]:
                raise ValueError("Cached sample order/provenance differs from current manifest")
        print(f"Reusing verified cache: {cache_dir}", flush=True)
    else:
        lock = cache_dir / "extract.lock"
        try:
            handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RuntimeError(f"Cache extraction lock exists; check active process: {lock}") from exc
        os.close(handle)
        before = state_sha256(model)
        names = []
        try:
            if full_spatial:
                required = sum(len(s) for s in manifests.values()) * 30 * 400 * 15 * 15 * 5
                if shutil.disk_usage(cache_dir).free < required + 100 * 1024**2:
                    raise OSError("Insufficient space for explicitly requested full spatial export")
            device = next(model.parameters()).device
            for split, samples in manifests.items():
                if not samples:
                    raise ValueError(f"Empty split: {split}")
                arrays = {}
                for representation, dtype in ((REPRESENTATIONS[0], np.float32),
                                                (REPRESENTATIONS[1], np.uint16)):
                    name = f"{representation}_{split}.npy"
                    arrays[representation] = np.lib.format.open_memmap(
                        cache_dir / name, mode="w+", dtype=dtype, shape=(len(samples), 30, 400))
                    names.append(name)
                spatial = {}
                if full_spatial:
                    for kind, dtype in (("potentials", np.float32), ("events", np.uint8)):
                        name = f"unpooled_{kind}_{split}.npy"
                        spatial[kind] = np.lib.format.open_memmap(
                            cache_dir / name, mode="w+", dtype=dtype,
                            shape=(len(samples), 30, 400, 15, 15))
                        names.append(name)
                for index, sample in enumerate(samples):
                    with Image.open(sample.path) as image:
                        if image.size != (256, 256):
                            raise ValueError(f"Expected original 256x256 input: {sample.path}")
                        x = transform(image).to(device)
                    activity = model.extract_conv3(x)
                    if tuple(activity.potentials.shape) != (30, 400, 15, 15):
                        raise ValueError(f"Unexpected Conv3 geometry: {tuple(activity.potentials.shape)}")
                    for representation, values in activity.summaries().items():
                        if not bool(torch.isfinite(values).all()):
                            raise ValueError("Non-finite Conv3 activity")
                        arrays[representation][index] = values.cpu().numpy()
                    if full_spatial:
                        spatial["potentials"][index] = activity.potentials.cpu().numpy()
                        spatial["events"][index] = activity.events.cpu().numpy()
                    if (index + 1) % 100 == 0 or index + 1 == len(samples):
                        print(f"{identity['task_id']} {transform.profile} {split}: "
                              f"{index + 1}/{len(samples)}", flush=True)
                for array in [*arrays.values(), *spatial.values()]:
                    array.flush()
                del array, arrays, spatial
                sample_name = f"samples_{split}.json"
                write_json(cache_dir / sample_name, [asdict(s) for s in samples])
                names.append(sample_name)
            if state_sha256(model) != before:
                raise AssertionError("Model state changed during frozen extraction")
            write_json(marker, dict(schema_version=2, identity_sha256=expected, identity=identity,
                                   parameter_sha256=before,
                                   file_sha256={name: file_sha256(cache_dir / name) for name in names},
                                   representations={
                                       "temporal_potentials": "spatial max of raw potential per bin; float32",
                                       "temporal_event_counts": "spatial sum of first crossings per bin; uint16"},
                                   geometry=[30, 400, 15, 15],
                                   time_units="ordered_latency_bins_not_ms", rate_units="not_Hz"))
        finally:
            lock.unlink(missing_ok=True)
    return {representation: {split: np.load(cache_dir / f"{representation}_{split}.npy", mmap_mode="r")
                             for split in manifests} for representation in REPRESENTATIONS}








def run_experiments(tasks=("3class", "4class"), profiles=PROFILES, *, data_root=None,
                    weights_root=None, output_root="vision_outputs", device="auto",
                    full_spatial=False, smoke_sources=0, evaluate=True,
                    evaluation_options=None, torch_threads=None):
    """Run all requested independent experiments and write a transparent status table.

    smoke_sources>0 is explicitly a partial development run, never a full score.
    No SNN training or Wang fitting occurs in this function.
    """
    data_root, weights_root = resolve_roots(data_root, weights_root)
    if environment()["spyketorch_commit"] != SPYKETORCH_COMMIT:
        raise RuntimeError("Install the pinned SpykeTorch Git commit before running experiments; "
                           "its package version alone does not identify the encoder implementation")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch_threads:
        torch.set_num_threads(int(torch_threads))
    if smoke_sources < 0:
        raise ValueError("smoke_sources cannot be negative")
    if any(t not in TASKS for t in tasks) or any(p not in PROFILES for p in profiles):
        raise ValueError("Unknown task or preprocessing profile")
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    options = dict(evaluation_options or {})
    code_files = ("model.py", "preprocessing.py", "config.py", "data.py", "checkpoints.py", "workflow.py")
    implementation = {name: file_sha256(Path(__file__).parent / name) for name in code_files}
    report_identity = dict(options=options, evaluation_sha256=file_sha256(
        Path(__file__).parent / "evaluation.py"), environment=environment())
    rows = []
    for task in tasks:
        spec = TASKS[task]
        try:
            manifests = _smoke_subset(task_manifests(spec, data_root,
                strict_counts=not bool(smoke_sources)), smoke_sources)
            manifest_identity = _manifest_fingerprint(manifests)
            for profile in profiles:
                torch.manual_seed(0)
                model = VisionModel()
                checkpoint = load_evaluation_checkpoint(model, spec, weights_root, device)
                transform = S1Transform(profile)
                identity = dict(task_id=task, class_names=list(spec.classes),
                                checkpoint=checkpoint, preprocessing=transform.metadata(),
                                manifest=manifest_identity, implementation=implementation,
                                full_spatial=full_spatial,
                                run_kind="smoke" if smoke_sources else "full")
                run_id = fingerprint(identity)
                directory = output_root / task / checkpoint["checkpoint_sha256"][:16] / profile / run_id[:16]
                directory.mkdir(parents=True, exist_ok=True)
                write_json(directory / "run_manifest.json", dict(identity=identity, environment=environment()))
                features = extract_features(manifests, model, transform, directory / "cache", identity, full_spatial)
                # An information-free image is a diagnostic, not a demanded class label.
                blank = model.extract_conv3(transform(Image.new("L", (256, 256), 127)).to(device))
                blank_summaries = blank.summaries()
                # CPU-only readout jobs can inspect blank-input predictions
                # without importing Torch or rerunning the vision network.
                np.savez_compressed(directory / "gray_control_features.npz", **{
                    name: values.cpu().numpy() for name, values in blank_summaries.items()})
                write_json(directory / "gray_control.json", dict(
                    dog_active=int(torch.count_nonzero(transform.dog(Image.new("L", (256, 256), 127)))),
                    event_count=int(blank.events.sum()),
                    potential_max=float(blank.potentials.max()),
                    note="A deterministic class on a blank input alone does not prove visual class bias"))
                for representation in REPRESENTATIONS:
                    report_dir = directory / "reports" / fingerprint(report_identity)[:12] / representation
                    write_json(report_dir / "report_identity.json", report_identity)
                    write_json(report_dir / "channel_diagnostics.json",
                               _channel_diagnostics(features[representation], manifests, spec.classes))
                    if evaluate:
                        print(f"Fitting linear diagnostic probes: {task}/{profile}/{representation}", flush=True)
                        report = evaluate_representation(
                            features[representation]["train_clean"],
                            np.array([s.label for s in manifests["train_clean"]]),
                            {split: (features[representation][split], np.array([s.label for s in manifests[split]]),
                                     np.array([s.noise_level for s in manifests[split]]))
                             for split in ("test_clean", "test_noisy")},
                            list(spec.classes), report_dir,
                            np.array([s.source_id for s in manifests["train_clean"]]),
                            run_label=identity["run_kind"],
                            representation_name=f"{task} / {profile} / {representation}", **options)
                        paired_changes(report, manifests, report_dir)
                        write_json(report_dir / "historical_baseline_check.json", baseline_comparison(
                            task, profile, representation, report, identity["run_kind"]))
                        import joblib
                        blank_predictions = {}
                        for probe, item in report["probes"].items():
                            if item["status"] != "validated":
                                continue
                            predictor = joblib.load(report_dir / probe / "model.joblib")
                            vector = blank_summaries[representation].cpu().numpy().reshape(1, -1)
                            blank_predictions[probe] = dict(label=spec.classes[int(predictor.predict(vector)[0])],
                                decision_scores=np.asarray(predictor.decision_function(vector)).tolist())
                        write_json(report_dir / "gray_control_predictions.json", blank_predictions)
                        for probe, item in report["probes"].items():
                            row = dict(task=task, profile=profile, representation=representation,
                                       probe=probe, status=item["status"], run_kind=identity["run_kind"],
                                       checkpoint_kind=spec.checkpoint_kind, report=str(report_dir / "report.json"))
                            for split in ("test_clean", "test_noisy"):
                                row[split] = item.get("evaluations", {}).get(split, {}).get("accuracy")
                            rows.append(row)
                    else:
                        rows.append(dict(task=task, profile=profile, representation=representation,
                                         status="extracted_only", run_kind=identity["run_kind"], report=str(report_dir)))
                del blank, blank_summaries, features, model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        except Exception as exc:
            error_path = output_root / task / "failure.txt"
            error_path.parent.mkdir(parents=True, exist_ok=True)
            error_path.write_text(traceback.format_exc(), encoding="utf-8")
            rows.append(dict(task=task, status="failed", error=f"{type(exc).__name__}: {exc}",
                             report=str(error_path)))
            print(f"{task} FAILED: {type(exc).__name__}: {exc}", flush=True)
        write_json(output_root / "summary.json", rows)
    keys = sorted({k for r in rows for k in r})
    with (output_root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    return rows
