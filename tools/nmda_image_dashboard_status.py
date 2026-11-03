"""Read a hash-bound terminal pilot review, never infer a new accepted fit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _read(path):
    path = Path(path)
    if path.stat().st_size > 2 * 1024**2:
        raise ValueError("Oversize dashboard record")
    return json.loads(path.read_text(encoding="utf-8"))


def _bound(spec):
    path = Path(spec["path"])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError("Dashboard review hash mismatch")
    return _read(path)


def verified_review(root, run_id):
    try:
        proof = _read(Path(root) / "research/NMDA_CHARGE_IMAGE_RESULT_20261103_v29.json")
        expected = (Path(root).parent / "work/kaggle_parallel_vision" / run_id
                    / "verified_01/comparison.json").resolve()
        if (proof.get("status") != "verified_limited_K3_TRAIN_gain_confidence_worse"
                or proof.get("run_id") != run_id
                or Path(proof["native_bank"]["path"]).resolve() != expected
                or not proof.get("all_current_native_jobs_terminal")
                or proof.get("best_replaced") is not False
                or proof.get("held_human_outcomes_used") is not False):
            return None
        for name in ("native_bank", "choice_TRAIN_review", "observer_TRAIN_review",
                     "all_published_rehash"):
            if _bound(proof[name]).get("status") != "verified":
                return None
        return proof
    except (OSError, ValueError, TypeError, KeyError):
        return None


def stage_label(proof):
    gain = 100 * proof["K3_paired_TRAIN"]["relative_joint_improvement"]
    return (f"Goal29: K3 source_0 TRAIN pilot reviewed: joint error -{gain:.2f}%; "
            "choices/time better, confidence worse; best not promoted, full Goal unmet")


def progress_rows(proof):
    return [dict(task="3class", stage="Protected-fit refinement / matched native NMDA R3",
        status="TRAIN_pilot_independently_verified_not_held_evaluated",
        phase=stage_label(proof), outer_folds_total=1, outer_folds_complete=1,
        calibrations_total=1, calibrations_complete=1, reused_reference_maps=1,
        fit_complete=True, independent_review_verified=True, full_context_coverage=False,
        full_human_fit_acceptance_met=False, process_liveness_verified=False,
        new_native_paths=405, reused_reference_paths=405, complete_prior_block_paths=1725,
        full_model_or_R10_promotion=False)]
