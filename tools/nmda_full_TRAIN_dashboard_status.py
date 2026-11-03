"""Show only the exact hash-bound full-TRAIN terminal scientific review."""
from pathlib import Path
from tools.nmda_image_dashboard_status import _read, _bound


def verified_review(root, run_id):
    try:
        proof = _read(Path(root) / "research/NMDA_FULL_TRAIN_RESULT_20261103_v29.json")
        expected = (Path(root).parent / "work/kaggle_parallel_vision" / run_id
                    / "full_TRAIN_verified_01/comparison.json").resolve()
        if (proof.get("status") != "verified_choice_improvement_bias_guard_failed"
                or proof.get("run_id") != run_id
                or Path(proof["native_bank"]["path"]).resolve() != expected
                or proof.get("all_current_native_jobs_terminal") is not True
                or proof.get("best_replaced") is not False
                or proof.get("held_human_outcomes_used") is not False
                or proof.get("new_DT_RT_confidence_scores") is not False
                or proof.get("new_joint_score_computed") is not False):
            return None
        for name in ("native_bank", "choice_TRAIN_review", "observer_TRAIN_review",
                     "all_published_rehash"):
            if _bound(proof[name]).get("status") != "verified":
                return None
        return proof
    except (OSError, ValueError, TypeError, KeyError):
        return None


def stage_label(proof):
    ref, cand = proof["reference"], proof["candidate"]
    return (f"Goal29: K3 full420-image TRAIN R3 reviewed: JSD {ref['choice_jsd']:.4f}"
            f"->{cand['choice_jsd']:.4f}; horse bias {100*ref['max_response_bias']:.2f}"
            f"->{100*cand['max_response_bias']:.2f}pp fails guard; no new time/confidence fit; best retained")


def progress_rows(proof):
    return [dict(task="3class", stage="Full ownTRAIN native NMDA confirmation / R3",
        status="TRAIN_reviewed_bias_guard_failed", phase=stage_label(proof),
        independent_review_verified=True, new_reporter_fits=0, process_liveness_verified=False,
        full_context_coverage=False, full_human_fit_acceptance_met=False,
        new_native_paths=1710, reused_reference_paths=810, final_R10=False)]
