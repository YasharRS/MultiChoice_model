"""Seal independently redecoded joint R3 results, without new fitting or selection."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

BASE = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project")
REPO = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart")
OUT = BASE / "output/filtered_wang_fit_20261118_01"
IND = BASE / "output/filtered_wang_fit_20261118_01_independent"

def read(path):
    return json.loads(Path(path).read_bytes())

def pin(path):
    path = Path(path)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}

def main():
    inputs = {
        "3class": (IND / "actual_K3_jointLP02_exploratory_intrinsic_R3_03_review.json", "22c8e78a166759d203f5056d4edd5d0150665ae027f005968fde7822ccd43d87", 10785, 540),
        "4class": (IND / "actual_W0_jointLP02_intrinsic_R3_02_review.json", "20d81a44967a8a0279a67c5b7b5d9919d47bfd6b68c9b91c96b60a465a5dff48", 14324, 720),
    }
    records = {}
    for task, (path, expected, observations, images) in inputs.items():
        assert pin(path)["sha256"] == expected
        review = read(path)
        science = review["scientific"]
        assert review["status"] == "passed" and not review["accepted"]
        assert science["human_rows"] == observations and science["participants"] == 20
        assert science["human_cells"] == int(task[0]) * 5 and science["fixed_slope"] == 1
        reference, candidate = science["records"]
        assert all(r["actual_paths"] == images * 3 and r["repeat_ids"] == [0, 1, 2] for r in (reference, candidate))
        within = candidate["metrics"]["accuracy_mae"] <= science["margins"]["accuracy"] and candidate["metrics"]["DT_mean_mae_s"] <= science["margins"]["DT"]
        records[task] = dict(
            independent_review=pin(path), verified_bank=review["verified_bank"],
            actual_advance=review["actual_advance"], terminal_inventory=review["terminal_inventory"],
            images=images, observations=observations, actual_repetitions=3,
            fixed_DT_offset_s=science["fixed_offset_s"], fixed_DT_slope=1,
            margins=science["margins"], reference=reference, candidate=candidate,
            J_reduction_percent=100 * (reference["J"] - candidate["J"]) / reference["J"],
            accuracy_error_reference_pp=100 * reference["metrics"]["accuracy_mae"],
            accuracy_error_candidate_pp=100 * candidate["metrics"]["accuracy_mae"],
            DT_error_reference_ms=1000 * reference["metrics"]["DT_mean_mae_s"],
            DT_error_candidate_ms=1000 * candidate["metrics"]["DT_mean_mae_s"],
            candidate_accuracy_error_above_HH_percent=100 * (candidate["metrics"]["accuracy_mae"] / science["margins"]["accuracy"] - 1),
            both_HH_components_within_bounds=within, cost=review["cost"],
            accepted=False, final_identity_locked=False, final_R10=False,
        )
        if task == "3class":
            records[task].update(
                head_noninferiority_qualified=False,
                dual_reference_guards={k: v["guards_passed"] for k, v in science["dual_reference_paired_independent"].items()},
                comparison_to_prior_tauI_R3=science["comparison_to_old_tauI"],
                sampling_note=science["sampling_note"],
                finding="Joint R3 matches the earlier tauI-only R3 objective; JSD and ties worsen. No stronger accepted fit.",
            )
        else:
            records[task].update(
                all_five_guards_nonworse=science["all_five_guards_nonworse"],
                descriptive_mean_plus_SEM_resolved=science["descriptive_mean_plus_SEM_resolved"],
                sampling_note=science["sampling_note"],
                finding="Accuracy/J improve in all three measured slot rotations; maximum response bias worsens and HH accuracy bound fails.",
            )
    doc = dict(
        schema="independently_reviewed_filtered_native_joint_R3_results_v1",
        recorded_at=datetime.now(timezone.utc).isoformat(), source=pin(__file__),
        scope="Selected DT3+C1 same-cohort descriptive native Wang reconstruction",
        original_observations_preserved=25200, selected_observations=25109,
        target="Native choices and fixed-offset mean DT; no probabilistic choice decoder or free DT regression",
        studies=records, confidence_not_in_cost_or_selection=True,
        original_human_data_or_credential_changes=0, new_native_runs_for_this_seal=0,
        authoritative_Kaggle_billed_wall_time_not_inferred=True,
        global_goal_active=True, global_goal_achieved=False,
        next_step="Score and independently review the already measured shared connector experiment after exact post-print ERROR recovery; preserve these negative/limited confirmations and do not rerun them unchanged.",
    )
    destination = REPO / "research/FILTERED_NATIVE_JOINT_R3_RESULTS_20261118.json"
    with destination.open("x", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"result": pin(destination), "J_reduction_percent": {k: v["J_reduction_percent"] for k, v in records.items()}}))

if __name__ == "__main__":
    main()
