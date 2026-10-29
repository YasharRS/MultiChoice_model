"""Task definitions and explicit dataset-root resolution for vision experiments."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union


EVAL_NOISE_LEVELS = (0.68, 0.74, 0.80, 0.86, 0.92)
SPLITS = ("train_clean", "test_clean", "test_noisy")
PathLike = Union[str, Path]


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    classes: tuple[str, ...]
    data_subdir: str
    expected_counts: dict[str, int]
    checkpoint_relative: str
    checkpoint_kind: str
    marker_required: bool


TASKS = {
    "3class": TaskSpec(
        task_id="3class",
        classes=("cow", "dog", "horse"),
        data_subdir="3-class_sim/3-class_sim",
        expected_counts={"train_clean": 1122, "test_clean": 108, "test_noisy": 540},
        checkpoint_relative=(
            "gray_noise_robust_3-class/gray_noise_robust_3-class/"
            "gray_noise_robust_v9_fresh_aggressive/checkpoints/saved_l3_robust.net"
        ),
        checkpoint_kind="gray_noise_robust",
        marker_required=True,
    ),
    "4class": TaskSpec(
        task_id="4class",
        classes=("car", "cow", "cup", "pear"),
        data_subdir="4-class/4-class",
        expected_counts={"train_clean": 1496, "test_clean": 144, "test_noisy": 720},
        checkpoint_relative="W_4-class_V1/saved_l3.net",
        checkpoint_kind="legacy_W_4_class_V1",
        marker_required=False,
    ),
}


def get_task(task_id: str) -> TaskSpec:
    try:
        return TASKS[task_id]
    except KeyError as exc:
        raise ValueError(f"Unknown task {task_id!r}; choose from {tuple(TASKS)}") from exc


def _resolve_root(explicit: Optional[PathLike], candidates: tuple[Path, ...], name: str) -> Path:
    if explicit is not None:
        root = Path(explicit).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Explicit {name} does not exist or is not a directory: {root}")
        return root

    # Resolve aliases before testing ambiguity: two symlinks to the same mount
    # identify one source, not two competing dataset versions.
    existing = sorted({p.resolve() for p in candidates if p.is_dir()})
    if len(existing) == 1:
        return existing[0]
    if len(existing) > 1:
        raise ValueError(
            f"More than one {name} is available. Set its path explicitly to choose the "
            f"intended dataset version: {[str(p) for p in existing]}"
        )
    raise FileNotFoundError(
        f"No {name} found. Attach the corresponding Kaggle dataset or pass its root "
        f"explicitly. Checked: {[str(p) for p in candidates]}"
    )


def resolve_roots(
    data_root: Optional[PathLike] = None,
    weights_root: Optional[PathLike] = None,
) -> tuple[Path, Path]:
    """Return ``(eth_animal_root, multi_choice_root)`` without changing mounts.

    Explicit arguments always take precedence. Ambiguous automatic discovery is
    an error rather than a silent choice between mounted dataset versions.
    """
    data = _resolve_root(
        data_root,
        (
            Path("/kaggle/input/datasets/yasharrs/eth-animal"),
            Path("/kaggle/input/eth-animal"),
        ),
        "data_root",
    )
    weights = _resolve_root(
        weights_root,
        (
            Path("/kaggle/input/datasets/yasharrs/multi-choice"),
            Path("/kaggle/input/multi-choice"),
        ),
        "weights_root",
    )
    return data, weights
