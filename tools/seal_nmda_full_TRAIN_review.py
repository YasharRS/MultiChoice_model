"""Seal terminal native/choice proofs without fitting or changing acceptance."""
from datetime import datetime, timezone
from pathlib import Path
import json

from tools.seal_nmda_charge_image_review import (
    read, meta, write_new, update_json_preserving_unchanged_line_bytes,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "work/pooled_human_fit_20261103_v29"
RUN_ID = "20261031t201300z-nmda-fulltrain-20261103t173607z"
RUN = ROOT.parent / "work/kaggle_parallel_vision" / RUN_ID


def main():
    now = datetime.now(timezone.utc).isoformat()
    bank = read(RUN / "full_TRAIN_verified_01/comparison.json")
    choice = read(BASE / "nmda_fullTRAIN_choices_TRAIN_review_01.json")
    observer = read(BASE / "nmda_fullTRAIN_observers_TRAIN_review_01.json")
    rehash = read(RUN / "all_published_rehash_01.json")
    terminal = read(RUN / "terminal_deployment_01.json")
    ledger = read(BASE / "nmda_fullTRAIN_observers_01/outer_ledger.json")
    controller = read(RUN / "confirmation_controller.json")
    plot = read(BASE / "nmda_fullTRAIN_choice_report_02/manifest.json")
    policy = read(ROOT / "research/NMDA_FULL_TRAIN_BEHAVIOR_POLICY_20261103_v29.json")
    assert all(d["status"] == "verified" for d in (bank, choice, observer, rehash))
    assert bank["native_data_paths"] == 2520
    assert bank["new_native_paths"] == 1710 and bank["reused_cached_paths"] == 810
    assert len(bank["candidates"]) == 2
    assert all(c["native_paths"] == 1260 and len(c["image_indices"]) == 420
               and c["readout_eligible"] for c in bank["candidates"])
    assert len(terminal["jobs"]) == 3
    assert all(j["status"] == "COMPLETE" and j["version_number"] == 1
               for j in terminal["jobs"].values())
    assert controller["status"] == "full_TRAIN_bank_verified"
    assert rehash["published_files"] == 1969 and rehash["published_bytes"] == 127590061
    assert rehash["all_available_files_preserved"] is True
    assert choice["producer_report"] == meta(BASE / "nmda_fullTRAIN_choices_01.json")
    assert choice["qualified"] == 0 and choice["held_human_outcomes_read"] is False
    checked, = choice["checked"]
    assert checked["choice_guards"] == dict(choice_jsd=True, accuracy_mae=True,
        max_response_bias=False, tie_fraction=True, timeout_fraction=True)
    assert ledger["status"] == "TRAIN_no_choice_qualified_candidates"
    assert ledger["attempts"] == ledger["unfinished_workers"] == []
    assert observer["choice_review"] == meta(BASE / "nmda_fullTRAIN_choices_TRAIN_review_01.json")
    assert not observer["verified_cells"]
    assert observer["comparisons"] == [dict(cell="K3_H75",
        status="choice_or_control_failure_no_new_observer_fit")]
    protected = meta(BASE / "incumbent_registry_01.json")
    assert protected["sha256"] == "743ec1fdb0542df14e4e2e3def265be5ee04c21f74813bf54037a32b27a2fc17"
    # Verify the immutable prospective acceptance and completed worker sources.
    for name, digest in policy["source_sha256"].items():
        assert meta(ROOT / name)["sha256"] == digest, name
    for item in plot["artifacts"]:
        assert meta(item["path"]) == item
    ref = choice["all_cells"]["K3_H100"]
    cand = choice["all_cells"]["K3_H75"]

    failed_qa = BASE / "nmda_fullTRAIN_choice_report_01/visual_QA.json"
    write_new(failed_qa, dict(status="failed_layout", recorded_at=now,
        manifest=meta(failed_qa.parent / "manifest.json"),
        finding="Colorbar overlaps the final confusion matrix response columns.",
        numerical_data_changed=False, preserved=True))
    qa = BASE / "nmda_fullTRAIN_choice_report_02/visual_QA.json"
    write_new(qa, dict(status="passed", recorded_at=now,
        manifest=meta(qa.parent / "manifest.json"),
        inspected_pngs=[a for a in plot["artifacts"] if a["path"].endswith(".png")],
        checks=["Both PNGs visually inspected; no clipped or overlapped data",
                "Bars start at zero; confusion matrices share a 0-100 percent scale",
                "All ties/omissions retained and training/R3 scope explicit",
                "No fresh time/confidence, held validation or final-R10 result implied"],
        preserved_failed_export=meta(failed_qa)))
    records = []
    for name in ("nmda_fullTRAIN_observers_TRAIN_review_01.json",
                 "nmda_fullTRAIN_choice_report_01/manifest.json",
                 "nmda_fullTRAIN_choice_report_02/manifest.json",
                 "true_recurrence_ablation_CPU_01/report.json"):
        p = BASE / name
        d = read(p)
        records.append(dict(artifact=meta(p), actual_process_seconds=d["actual_process_seconds"],
            wall_seconds=d["wall_seconds"],
            scope="CPU technical producer, independent review pending" if name.startswith("true_")
                  else "Terminal result review/export; no new fitting"))
    costs_path = BASE / "nmda_fullTRAIN_finalization_costs_01.json"
    write_new(costs_path, dict(schema="NMDA_full_TRAIN_terminal_and_CPU_control_costs_v29",
        recorded_at=now, previous=meta(BASE / "nmda_fulltrain_terminal_costs_01.json"),
        records=records, additional_actual_process_seconds_lower_bound=sum(
            r["actual_process_seconds"] for r in records),
        all_prior_costs_retained=True, new_full_TRAIN_reporter_fits=0,
        zero_reporter_workers_confirmed=True,
        other_API_bookkeeping_import_test_CPU="Unmeasured, not zero",
        GPU_costs=meta(BASE / "account_costs_after_nmda_fulltrain_01.json")))
    result_path = ROOT / "research/NMDA_FULL_TRAIN_RESULT_20261103_v29.json"
    result = dict(schema="independently_reviewed_full_ownTRAIN_NMDA_result_v29",
        status="verified_choice_improvement_bias_guard_failed", recorded_at=now, run_id=RUN_ID,
        all_current_native_jobs_terminal=True, active_GPU_jobs=0, active_CPU_fitters=0,
        native_bank=meta(RUN / "full_TRAIN_verified_01/comparison.json"),
        complementary_bank=meta(RUN / "verified_01/comparison.json"),
        choice_TRAIN_review=meta(BASE / "nmda_fullTRAIN_choices_TRAIN_review_01.json"),
        observer_TRAIN_review=meta(BASE / "nmda_fullTRAIN_observers_TRAIN_review_01.json"),
        all_published_rehash=meta(RUN / "all_published_rehash_01.json"),
        published_files=1969, published_bytes=127590061, all_available_files_preserved=True,
        native_paths=2520, new_native_paths=1710, reused_native_paths=810,
        support=dict(task="3class", context="source_0", sources=84, images=420,
                     human_rows=8400, people=20, actual_neural_repeats=3),
        contract="Same fixed positive human-TRAIN connector and SNN; NMDA100/gamma1 versus NMDA75/gamma1.3294215237444917. No new SNN or connector training.",
        reference=ref, candidate=cand, choice_guards=checked["choice_guards"],
        relative_choice_JSD_reduction=1-cand["choice_jsd"]/ref["choice_jsd"],
        largest_bias_class="horse", largest_bias_direction="over-response",
        horse_choices=dict(reference=508, candidate=510, native_paths_per_point=1260),
        scope_caution="Finite R3 point estimates; the small bias increase is not a significance claim. Full source_0 TRAIN support is not all stimuli or held validation.",
        decision="Not eligible for matched reporter calibration or promotion under the unchanged five-choice guards.",
        new_DT_RT_confidence_fits=0, new_DT_RT_confidence_scores=False,
        new_joint_score_computed=False, pilot_joint_score_not_reused=True,
        original_human_human_choice_acceptance_met=False,
        independent_figure_QA=meta(qa), figures=plot["artifacts"],
        retained_GPU_costs=meta(BASE / "account_costs_after_nmda_fulltrain_01.json"),
        retained_local_costs=meta(costs_path), protected_incumbents=protected,
        K4_prior_separate_review=meta(ROOT / "research/NMDA_K4_BIAS_REVIEW_20261103_v29.json"),
        held_human_outcomes_used=False, best_replaced=False, human_fit_accepted=False,
        Wang_added_value_established=False, final_R10_confirmation=False, goal_complete=False)
    write_new(result_path, result)
    best_path = ROOT / "research/BEST_FIT_REFINEMENT_STATUS_20261103_v29_05.json"
    write_new(best_path, dict(schema="protected_best_refinement_current_status_v29",
        recorded_at=now, status="full_ownTRAIN_confirmation_terminal_bias_guard_failed",
        previous=meta(ROOT / "research/BEST_FIT_REFINEMENT_STATUS_20261103_v29_04.json"),
        incumbent=protected, review=meta(result_path), active_GPU_image_jobs=0,
        active_direct_human_fitters=0, full_confirmation_result_exists=True,
        best_fit_replaced=False, human_fit_accepted=False, goal_complete=False))
    next_action = ("Independently review the new true recurrence-off CPU proof, then register a fair native contribution test only if technical gates pass. Preserve the full-TRAIN bias rejection; no unchanged retry or reporter fitting to rescue choices. Continue failure-directed Wang/connector optimization with ownTRAIN only.")
    old_method = ROOT / "research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r40.json"
    method = read(old_method)
    method.update(method_revision=41, recorded_at=now, prior_method_declaration=meta(old_method),
        physical_method="Paired full source_0 TRAIN NMDA100/75 native comparison is terminal, preserved and independently reviewed; no active GPU or human fitting process.",
        active_GPU_jobs=0, active_CPU_fitters=0, actual_current_native_results_unverified=False,
        unique_finite_controller=dict(path=str(RUN / "confirmation_controller.json"),
            pid=14032, session=24506, status="terminal_full_TRAIN_bank_verified", process_live=False),
        current_GPU_charges="All three terminal exact-v1 wall charges closed once; historical costs retained.",
        current_local_costs=meta(costs_path), latest_completed_GPU_costs=result["retained_GPU_costs"],
        current_native_result=meta(result_path), protected_best_refinement=meta(best_path),
        protected_best_improvement="Full420-image choice-JSD/accuracy error improved; horse bias slightly worsened and failed the original relative guard. No full-support joint/time/confidence fit; protected incumbent unchanged.",
        next_action=next_action,
        true_recurrence_ablation_CPU=dict(producer=meta(BASE / "true_recurrence_ablation_CPU_01/report.json"),
            status="CPU_producer_passed_independent_review_pending", new_GPU_jobs=0,
            behavioral_or_recurrence_necessity_established=False))
    method_path = ROOT / "research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r41.json"
    write_new(method_path, method)
    execution_path = ROOT / "research/GOAL_EXECUTION_20261103_v29.json"
    execution = read(execution_path)
    execution.update(status="goal3_active_full_TRAIN_result_reviewed_bias_guard_failed", updated_at=now,
        active_jobs=[], active_fitting_processes=[], next_action=next_action,
        native_GPU_stage="All3 exact-v1 full-TRAIN jobs COMPLETE;1969files preserved;2520actualR3 paths verified. Choice-bias guard failed; no new human reporting fit.",
        current_methods=meta(method_path), current_optimization_methods=meta(method_path),
        current_best_refinement=meta(best_path), current_full_TRAIN_result=meta(result_path),
        current_local_costs=meta(costs_path), latest_local_cost_closure=meta(costs_path),
        latest_GPU_cost_ledger=result["retained_GPU_costs"],
        native_controller_status="terminal_full_TRAIN_bank_verified", finite_controller_status="terminal_full_TRAIN_bank_verified",
        next_local_stage=dict(status="independent_true_recurrence_CPU_review_pending_no_active_fitter"),
        readonly_dashboard_process=dict(parent_pid=18156, python_pid=17176,
            status="visible_readonly_dashboard", scientific_processes_stopped=False),
        completed_current_jobs=[dict(job=k,ref=v["ref"],version_number=1,status="COMPLETE")
            for k,v in terminal["jobs"].items()],
        last_goal_turn_classification="reviewed_scientific_negative_with_partial_choice_improvement")
    for key in ("native_controller", "finite_controller"):
        execution[key] = dict(path=str(RUN / "confirmation_controller.json"), pid=14032,
            exec_session=24506, status="terminal_full_TRAIN_bank_verified", process_live=False)
    update_json_preserving_unchanged_line_bytes(execution_path, execution)
    continuation_path = ROOT.parent / "work/iterative_human_fit/20261031t201300z/continuation.json"
    continuation = read(continuation_path)
    current = continuation["current_pooled_human_fit_goal_20261101"]
    current.update(active_jobs=[],active_fitting_processes=[], active_cpu_fit_session=None,
        active_stage="Goal29 stage3: full source0 TRAIN native/choice review terminal; bias guard failed; recurrence-off CPU independent review next.",
        current_next_action=next_action, next_action=next_action,
        current_execution=meta(execution_path), current_full_review=meta(result_path),
        latest_local_ledger=meta(costs_path), native_account_costs=result["retained_GPU_costs"],
        updated_at=now, human_fit_accepted=False, goal_complete=False,
        current_native_controller=execution["native_controller"],
        finite_stage_controller=execution["finite_controller"],recurring_scheduler_status="PAUSED")
    continuation["updated_at"] = now
    update_json_preserving_unchanged_line_bytes(continuation_path, continuation)
    with (ROOT / "research/CODE_CHANGELOG.txt").open("ab") as stream:
        stream.write(("\n"+now+" | Goal29 full source0 TRAIN NMDA confirmation CLOSED: all3private exactv1 jobs COMPLETE;1969files/127590061bytes plus frozenweights independently preserved;1710new+810cached=2520actualR3paths,420images/84sources/8400humanTRAINrows. K3NMDA75 JSD.0264411->.0234489,accuracyMAE.1168651->.1128968,omissions8->3/1260; horse maxresponsebias.0417460->.0433333 fails unchangednonworseguard. Zero newreporterfits, no freshDT/RT/confidence/fulljoint/heldscores, no incumbentpromotion or finalR10/acceptedhumanfit. All terminalGPUcharges+localcosts retained; two corrected zero-based/shared-scale figureexports visuallyverified, first colorbar-overlap export preserved. Separate true-recurrence-off full2000-neuron CPUproducer passed, independentreview stillpending; no GPUablation or recurrence-necessityclaim. Runtime/methodr41/dashboard terminal; oldrecurringschedulerPAUSED, Goalstage3active/unachieved.\n").encode("utf-8"))
    print(json.dumps(dict(status=result["status"], published_files=1969, native_paths=2520,
        new_reporter_fits=0, method_revision=41, best_replaced=False)))


if __name__ == "__main__":
    main()
