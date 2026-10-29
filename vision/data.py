"""Ordered image manifests, source-image grouping and noise metadata.

This module deliberately does not import Torch. Manifest validation can run
before loading weights or allocating image/spike tensors.
"""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
import math
import os
import re
from typing import Any, Iterable, Optional, Sequence

from .config import EVAL_NOISE_LEVELS, SPLITS, TaskSpec


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}
_NOISE_SUFFIX = re.compile(r"-(?P<level>\d+\.\d+)$")


@dataclass(frozen=True)
class Sample:
    path: str
    relative_path: str
    label: int
    class_name: str
    source_id: str
    noise_level: float
    split: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _stem(path: Any) -> str:
    # Metadata saved on Windows must also be interpretable on a Linux runner.
    return PurePosixPath(os.fspath(path).replace("\\", "/")).stem


def _noise_suffix(path: Any) -> tuple[Optional[re.Match], str]:
    stem = _stem(path)
    match = _NOISE_SUFFIX.search(stem)
    if match is not None:
        value = float(match.group("level"))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Noise suffix must be a fraction in [0, 1]: {path}")
    return match, stem


def parse_noise_level(path: Any, default: float = 0.0) -> float:
    """Read only a final decimal fraction, preserving integer viewpoint suffixes."""
    match, _ = _noise_suffix(path)
    return float(match.group("level")) if match is not None else float(default)


def source_image_id(path: Any, class_name: str) -> str:
    """Group one view and its noise derivatives, not all views of one object."""
    match, stem = _noise_suffix(path)
    clean_stem = stem[: match.start()] if match is not None else stem
    return f"{class_name}/{clean_stem}"


def build_manifest(root: Any, classes: Sequence[str], split: str) -> list[Sample]:
    """Build rows in torchvision ImageFolder's class/directory/filename order."""
    root = Path(root).expanduser().resolve()
    classes = tuple(classes)
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected {SPLITS}")
    if not classes or len(set(classes)) != len(classes) or tuple(sorted(classes)) != classes:
        raise ValueError("classes must be unique and in ImageFolder's sorted class order")
    if not root.is_dir():
        raise FileNotFoundError(f"Missing {split} directory: {root}")
    actual = {p.name for p in root.iterdir() if p.is_dir()}
    if actual != set(classes):
        raise ValueError(
            f"Class directories for {split} do not match {classes}: {sorted(actual)} at {root}"
        )

    samples = []
    for label, class_name in enumerate(classes):
        before = len(samples)
        # ImageFolder visits files in a directory before child directories.
        # Sorting all relative file paths instead would change that row order.
        for directory, _, filenames in sorted(os.walk(root / class_name, followlinks=True)):
            for filename in sorted(filenames):
                path = Path(directory) / filename
                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                level = parse_noise_level(path)
                if split == "test_noisy" and level <= 0.0:
                    raise ValueError(f"Noisy TEST requires a nonzero decimal noise suffix: {path}")
                if split != "test_noisy" and level != 0.0:
                    raise ValueError(f"A clean split contains a noisy image: {path}")
                samples.append(
                    Sample(
                        path=str(path.resolve()),
                        relative_path=path.relative_to(root).as_posix(),
                        label=label,
                        class_name=class_name,
                        source_id=source_image_id(path, class_name),
                        noise_level=level,
                        split=split,
                    )
                )
        if len(samples) == before:
            raise ValueError(f"No supported images for {class_name!r} in {split}: {root}")
    return samples


def validate_manifests(
    spec: TaskSpec,
    manifests: dict[str, list[Sample]],
    strict_counts: bool = True,
) -> None:
    """Check counts, labels and source pairs without reading image pixels.

    ``strict_counts=False`` permits smaller debugging datasets, but does not
    relax split separation, class mapping or clean/noisy pairing checks.
    """
    if set(manifests) != set(SPLITS):
        raise ValueError(f"Expected exactly these split names: {SPLITS}")
    classes = spec.classes
    for split in SPLITS:
        rows = manifests[split]
        if not rows:
            raise ValueError(f"Empty split: {split}")
        for row in rows:
            if row.split != split:
                raise ValueError(f"Sample split mismatch: {row.relative_path}")
            if not 0 <= row.label < len(classes) or classes[row.label] != row.class_name:
                raise ValueError(f"Sample class/label mismatch: {row.relative_path}")
            if not math.isfinite(row.noise_level):
                raise ValueError(f"Nonfinite noise level: {row.relative_path}")
            if split != "test_noisy" and row.noise_level != 0.0:
                raise ValueError(f"Nonzero noise in clean split: {row.relative_path}")
        counts = Counter(row.class_name for row in rows)
        if set(counts) != set(classes):
            raise ValueError(f"Missing or unexpected classes in {split}: {dict(counts)}")
        if strict_counts:
            expected = spec.expected_counts[split]
            if len(rows) != expected:
                raise ValueError(f"{spec.task_id}/{split}: expected {expected} images, got {len(rows)}")
            per_class = expected // len(classes)
            if expected % len(classes) or any(counts[c] != per_class for c in classes):
                raise ValueError(f"Unbalanced {spec.task_id}/{split}: {dict(counts)}")

    for split in ("train_clean", "test_clean"):
        sources = [s.source_id for s in manifests[split]]
        if len(sources) != len(set(sources)):
            raise ValueError(f"Duplicate clean source image in {split}")

    train_sources = {s.source_id for s in manifests["train_clean"]}
    clean_sources = {s.source_id for s in manifests["test_clean"]}
    noisy_sources = {s.source_id for s in manifests["test_noisy"]}
    overlap = train_sources & (clean_sources | noisy_sources)
    if overlap:
        raise ValueError(f"TRAIN/TEST source-image overlap: {sorted(overlap)[:5]}")
    if noisy_sources != clean_sources:
        raise ValueError(
            "Clean/noisy TEST source images differ: "
            f"missing noisy={sorted(clean_sources - noisy_sources)[:5]}, "
            f"extra noisy={sorted(noisy_sources - clean_sources)[:5]}"
        )

    grouped = defaultdict(list)
    for row in manifests["test_noisy"]:
        grouped[row.source_id].append(row.noise_level)
    for source_id, levels in grouped.items():
        observed = sorted(levels)
        if len(observed) != len(EVAL_NOISE_LEVELS) or not all(
            math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9)
            for a, b in zip(observed, EVAL_NOISE_LEVELS)
        ):
            raise ValueError(
                f"Expected one image at each noise level {EVAL_NOISE_LEVELS} for "
                f"{source_id}, got {observed}"
            )


def task_manifests(
    spec: TaskSpec, data_root: Any, strict_counts: bool = True
) -> dict[str, list[Sample]]:
    """Resolve clean/noisy folders explicitly; never reinterpret a noisy toggle."""
    base = Path(data_root).expanduser().resolve() / spec.data_subdir
    manifests = {
        "train_clean": build_manifest(base / "train", spec.classes, "train_clean"),
        "test_clean": build_manifest(base / "test", spec.classes, "test_clean"),
        "test_noisy": build_manifest(base / "test_noisy", spec.classes, "test_noisy"),
    }
    validate_manifests(spec, manifests, strict_counts=strict_counts)
    return manifests


def _ordered_entries(dataset: Any, seen: set[int]) -> list[Any]:
    ident = id(dataset)
    if ident in seen:
        raise ValueError("Circular dataset wrapper while resolving sample order")
    seen.add(ident)
    try:
        # Subset must take precedence over a convenience `.samples` attribute.
        if hasattr(dataset, "indices") and hasattr(dataset, "dataset"):
            base = _ordered_entries(dataset.dataset, seen)
            return [base[int(index)] for index in dataset.indices]
        if hasattr(dataset, "samples"):
            return list(dataset.samples)
        if isinstance(dataset, (list, tuple)):
            return list(dataset)
        for attribute in ("dataset", "base_imagefolder", "imagefolder", "base_dataset"):
            child = getattr(dataset, attribute, None)
            if child is not None and child is not dataset:
                return _ordered_entries(child, seen)
        raise TypeError(f"Cannot resolve sample paths from {type(dataset).__name__}")
    finally:
        seen.remove(ident)


def get_noise_levels_from_dataset(dataset_like: Any):
    """Return a NumPy array aligned to wrapped dataset row order.

    Supports ImageFolder-style ``samples``, nested CacheDataset/Subset wrappers
    and lists of manifest ``Sample`` records. Clean images are always zero,
    including both unsuffixed names and explicitly suffixed ``-0.00`` names.
    """
    import numpy as np

    levels = []
    for entry in _ordered_entries(dataset_like, set()):
        if isinstance(entry, Sample):
            levels.append(entry.noise_level)
        elif isinstance(entry, (list, tuple)):
            levels.append(parse_noise_level(entry[0]))
        else:
            levels.append(parse_noise_level(entry))
    return np.asarray(levels, dtype=np.float64)
