"""Seal the Goal 47 timing extraction result before a native comparison."""
from pathlib import Path

import numpy as np

from tools.build_goal47_regional_s1 import ROOT, WORK
from tools.compare_goal38_sensory_reporting import save_new
from tools.protected_kinetic_api import bind, read
from tools.validate_goal38_reporting_folds import checked, require


def review():
    work = WORK / "pooled_human_fit_20261113_v47"
    run = WORK / "kaggle_parallel_vision" / (work / "extract_run_id_02.txt").read_text().strip()
    cold = bind(run / "cold_preflight.json")
    state = bind(run / "deployment.json")
    preflight = read(checked(cold))
    failed = read(checked(preflight["recovered_from"]))
    results = {}
    for task in ("3class", "4class"):
        feature_receipt = bind(work / f"features_{task}.json")
        item = read(checked(feature_receipt))
        require(item["panel"] == preflight["registration"] and item["jobs"] == preflight["jobs"]
                and item["status"] == "verified" and item["s1_support_and_bin_budgets_preserved"]
                and item["weights_unchanged"] and item["exact_original_jpeg_and_regional_counts"]
                and item["verified_blank_zero"], "Feature review needs a completely verified task")
        with np.load(checked(item["features"]), allow_pickle=False) as bank:
            pair = [bank[key] for key in ("reference_coarse", "regional_coarse")]
            all_counts = [int(array.sum()) for array in pair]
            early_counts = [int(array[:, :5].sum()) for array in pair]
            require(all_counts[1] - all_counts[0]
                    == item["downstream_Conv3"]["full_first_event_added"]["total"]
                    - item["downstream_Conv3"]["full_first_event_removed"]["total"], "Event counts do not reconcile")
        results[task] = dict(feature_receipt=feature_receipt, feature_bank=item["features"],
            images=item["images"], changed_conv3_images=item["changed_conv3_images"],
            first_five_Conv3_events=early_counts, total_Conv3_events=all_counts,
            downstream_Conv3=item["downstream_Conv3"], device_shards=item["device_shards"])
    require(all(data["downstream_Conv3"][key]["changed_images"] == 0 for data in results.values()
                for key in ("final_raw_changes", "final_threshold_changes")),
            "Different final raw state would require separate cause assessment")
    return save_new(ROOT / "research/GOAL47_REGIONAL_S1_EXTRACTION_REVIEW_20261113.json", dict(
        schema="goal47_regional_s1_extraction_review_v1", status="verified_original_train_features",
        cold_preflight=cold, exact_terminal_state=state, failed_guard_preservation=preflight["recovered_from"],
        panel=preflight["registration"], source=bind(__file__), tasks=results,
        successful_worker_wall_seconds=sum(s["worker_wall_seconds"] for task in results.values()
                                           for s in task["device_shards"]),
        failed_worker_wall_seconds=sum(item["worker_wall_seconds"] for item in failed["attempts"]),
        scientific_scope="Only S1 timing was altered. S1 final support, exact per-bin budget, and frozen SNN were preserved. "
                         "Conv3 final potentials and final threshold flags were exactly equal on all images. Full latched "
                         "first-event support changed slightly because early crossings changed. This explains the failed "
                         "overly strict worker guard. Original JPEG and reference feature hashes matched on every image.",
        runtime_cost_scope="Per-notebook wall seconds measured by the worker. Account quota accounting is separate.",
        no_human_outcomes_read=True, native_paths=0, no_behavioral_fit=True))


if __name__ == "__main__":
    print(review())
