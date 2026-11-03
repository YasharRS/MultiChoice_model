"""Seal already independently reviewed native outputs; no fitting or selection."""
from __future__ import annotations

import hashlib
import json
import difflib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "work/pooled_human_fit_20261103_v29"
RUN_ID = "20261031t201300z-nmda-images-20261103t163027z"
RUN = ROOT.parent / "work/kaggle_parallel_vision" / RUN_ID


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def meta(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write_new(path, data):
    path = Path(path)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def update_json_preserving_unchanged_line_bytes(path, data):
    path = Path(path)
    original = path.read_bytes().splitlines(keepends=True)
    replacement = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode("utf-8").splitlines(keepends=True)
    matcher = difflib.SequenceMatcher(a=[x.rstrip(b"\r\n") for x in original],
        b=[x.rstrip(b"\r\n") for x in replacement], autojunk=False)
    result = []
    for tag, i, j, a, b in matcher.get_opcodes():
        result.extend(original[i:j] if tag == "equal" else replacement[a:b])
    path.write_bytes(b"".join(result))


def main():
    now = datetime.now(timezone.utc).isoformat()
    bank = read(RUN / "verified_01/comparison.json")
    choice = read(BASE / "nmda_charge_choice_TRAIN_review_01.json")
    observer = read(BASE / "nmda_charge_observers_TRAIN_review_01.json")
    rehash = read(RUN / "all_published_rehash_01.json")
    ledger = read(BASE / "nmda_charge_observers_01/outer_ledger.json")
    plots = read(BASE / "nmda_charge_report_02/manifest.json")
    terminal = read(RUN / "terminal_deployment_01.json")
    assert all(d["status"] == "verified" for d in (bank, choice, observer, rehash))
    assert bank["native_data_paths"] == 1725 and choice["qualified"] == 1
    assert sum(len(job["files"]) for job in rehash["jobs"]) == 2368
    assert sum(f["bytes"] for job in rehash["jobs"] for f in job["files"]) == 133308852
    assert len(terminal["jobs"]) == 4
    assert all(j["status"] == "COMPLETE" and j["version_number"] == 1
               for j in terminal["jobs"].values())
    assert ledger["status"] == "TRAIN_attempts_terminal" and not ledger["unfinished_workers"]
    comparison, = [c for c in observer["comparisons"]
                   if c["cell"] == "K3_H75" and c["status"] == "verified"]
    assert comparison["cell"] == "K3_H75"
    candidate, reference = comparison["candidate"], comparison["reference"]
    improvement = 1 - candidate["components"]["total"] / reference["components"]["total"]
    assert 0.0563 < improvement < 0.0564
    assert candidate["raw"]["C_mean_mae"] > reference["raw"]["C_mean_mae"]
    protected = meta(BASE / "incumbent_registry_01.json")
    assert protected["sha256"] == "743ec1fdb0542df14e4e2e3def265be5ee04c21f74813bf54037a32b27a2fc17"
    for artifact in plots["artifacts"]:
        assert meta(artifact["path"]) == artifact
    # Visual inspection of all three corrected PNGs was performed by the agent.
    qa_path = BASE / "nmda_charge_report_02/visual_QA.json"
    write_new(qa_path, dict(status="passed", recorded_at=now,
        manifest=meta(BASE / "nmda_charge_report_02/manifest.json"),
        inspected_pngs=[a for a in plots["artifacts"] if a["path"].endswith(".png")],
        checks=["All DT/RT values visible with shared zero-based axes and headroom",
                "Accuracy/confidence and confusion scales are 0 to 100",
                "TRAIN scope, R3, no held evaluation and no accepted-fit claim visible",
                "NMDA time constants labelled distinctly from human or neural decision time"],
        preserved_failed_export=str(BASE / "nmda_charge_report_01/visual_QA.json")))
    cost_records = []
    for relative in ("nmda_charge_observers_TRAIN_review_01.json",
                     "nmda_charge_report_01/manifest.json", "nmda_charge_report_02/manifest.json"):
        data = read(BASE / relative)
        cost_records.append(dict(artifact=meta(BASE / relative),
            actual_process_seconds=data["actual_process_seconds"], wall_seconds=data["wall_seconds"]))
    fit_cost = ledger["actual_process_seconds_lower_bound"]
    costs_path = BASE / "nmda_charge_image_review_costs_01.json"
    write_new(costs_path, dict(schema="native_NMDA_image_reporting_and_plot_costs_v29",
        recorded_at=now, previous=meta(BASE / "nmda_charge_image_terminal_costs_01.json"),
        fit_ledger=meta(BASE / "nmda_charge_observers_01/outer_ledger.json"),
        fitter_actual_process_seconds_lower_bound=fit_cost, records=cost_records,
        additional_actual_process_seconds_lower_bound=fit_cost+sum(r["actual_process_seconds"] for r in cost_records),
        all_prior_costs_retained=True, failed_plot_export_retained_and_charged=True,
        bookkeeping_imports_tests_process_costs="Unmeasured, not zero; no numerical budget reset"))
    result_path = ROOT / "research/NMDA_CHARGE_IMAGE_RESULT_20261103_v29.json"
    result = dict(schema="independently_sealed_native_NMDA_image_human_TRAIN_result_v29",
        recorded_at=now, status="verified_limited_K3_TRAIN_gain_confidence_worse", run_id=RUN_ID,
        design=meta(ROOT / "research/NMDA_CHARGE_IMAGE_DESIGN_20261103_v29.json"),
        policy=meta(ROOT / "research/NMDA_CHARGE_IMAGE_BEHAVIOR_POLICY_20261103_v29.json"),
        native_bank=meta(RUN / "verified_01/comparison.json"),
        terminal_state=meta(RUN / "terminal_deployment_01.json"),
        all_published_rehash=meta(RUN / "all_published_rehash_01.json"),
        choice_TRAIN_review=meta(BASE / "nmda_charge_choice_TRAIN_review_01.json"),
        observer_TRAIN_review=meta(BASE / "nmda_charge_observers_TRAIN_review_01.json"),
        published_files=2368, published_bytes=133308852, new_native_paths=1725,
        all_current_native_jobs_terminal=True, all_available_outputs_preserved=True,
        physical_CPU_CUDA_anchor_slot_and_overlap_checks_passed=True,
        candidate_comparisons=choice["checked"], K3_paired_TRAIN=dict(
            context="source_0", sources=27, images=135, people=20, observations=2700,
            actual_repeats=3, candidate=candidate, reference=reference,
            relative_joint_improvement=improvement, confidence_improved=False,
            absolute_human_choice_acceptance=False),
        remaining_bias="This pilot over-responds cow; horse remains under-responded. No blanket current horse-overbias claim.",
        remaining_confidence="Cow confidence has the wrong noise slope; aggregate confidence error increased.",
        K4_status="Original max-response-bias guard fails; no new reporter fitted; original R10 retained",
        visual_K3_status="Accuracy and response-bias guards fail; no new reporter fitted",
        report=meta(BASE / "nmda_charge_report_02/manifest.json"), visual_QA=meta(qa_path),
        protected_incumbents=protected, local_costs=meta(costs_path),
        GPU_costs=meta(BASE / "account_costs_after_nmda_charge_images_01.json"),
        next_action="Register a paired full source_0 ownTRAIN K3 confirmation on the same fixed positive head and NMDA100/75. Reuse measured paths, add only unmeasured complement, then matched full-support reporters. No held or global promotion yet.",
        best_replaced=False, held_human_outcomes_used=False, new_SNN_training=False,
        true_recurrence_ablation_complete=False, Wang_added_value_established=False,
        human_fit_accepted=False, goal_complete=False)
    write_new(result_path, result)
    refinement_path = ROOT / "research/BEST_FIT_REFINEMENT_STATUS_20261103_v29_03.json"
    write_new(refinement_path, dict(schema="protected_best_refinement_current_status_v29",
        recorded_at=now, status="reviewed_K3_pilot_gain_requires_full_TRAIN_confirmation",
        incumbent=protected, result=meta(result_path), best_fit_replaced=False,
        active_direct_human_fitters=0, active_GPU_image_jobs=0,
        relative_pilot_joint_improvement=improvement, confidence_improved=False,
        next_step=result["next_action"], human_fit_accepted=False, goal_complete=False))
    runtime_path = ROOT / "research/GOAL_EXECUTION_20261103_v29.json"
    runtime = read(runtime_path)
    write_new(BASE / "runtime_before_nmda_image_closure_01.json", runtime)
    old_method = ROOT / "research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r38.json"
    method = dict(read(old_method), method_revision=39, recorded_at=now,
        prior_method_declaration=meta(old_method), active_GPU_jobs=0, active_CPU_fitters=0,
        physical_method="Completed paired native NMDA100/75 image comparison; independently reviewed ownTRAIN choices and equal-freedom reporter calibration, no held scoring",
        actual_current_native_results_unverified=False, new_human_fits=1,
        current_native_result=meta(result_path), protected_best_refinement=meta(refinement_path),
        protected_best_improvement="K3 working descendant has independently verified 5.636% TRAIN-pilot joint gain; confidence worse; full protected best not replaced.",
        unique_finite_controller=dict(path=str(RUN / "image_controller.json"), pid=13792,
            session=98280, status="terminal_image_bank_verified"),
        current_local_costs=meta(costs_path),
        latest_completed_GPU_costs=result["GPU_costs"], current_GPU_charges="All four exact-v1 attempts terminal and charged once",
        next_action=result["next_action"])
    method_path = ROOT / "research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r39.json"
    write_new(method_path, method)
    runtime.update(updated_at=now, status="goal3_active_reviewed_NMDA_TRAIN_pilot_gain_confirmation_next",
        active_jobs=[], active_fitting_processes=[], next_action=result["next_action"],
        current_NMDA_image_result=meta(result_path), current_best_refinement=meta(refinement_path),
        current_incumbent_refinement_status=method["protected_best_improvement"],
        latest_GPU_cost_ledger=result["GPU_costs"], current_local_costs=meta(costs_path),
        current_methods=meta(method_path), current_GPU_inflight_costs=dict(attempts=[], charges_unfinished_not_zero=False,
            all_previous_attempts_closed_in=result["GPU_costs"]),
        finite_controller_pid=None, finite_controller_exec_session=None,
        native_controller_pid=None, native_controller_exec_session=None, source_upload_exec_session=None,
        finite_controller=dict(path=str(RUN / "image_controller.json"), historical_pid=13792,
            historical_exec_session=98280, status="terminal_image_bank_verified"),
        native_controller=dict(path=str(RUN / "image_controller.json"), historical_pid=13792,
            historical_exec_session=98280, status="terminal_image_bank_verified"))
    update_json_preserving_unchanged_line_bytes(runtime_path, runtime)
    print(json.dumps(dict(result=meta(result_path), methods=meta(method_path),
        runtime=meta(runtime_path), best_replaced=False, relative_pilot_gain=improvement), ensure_ascii=False))


if __name__ == "__main__":
    main()
