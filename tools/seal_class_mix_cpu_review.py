"""Seal the already verified, mixed-result ownTRAIN class-mix pilot; no fitting."""
from datetime import datetime, timezone
from pathlib import Path

from tools.seal_nmda_charge_image_review import (
    meta, read, update_json_preserving_unchanged_line_bytes, write_new,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "work/pooled_human_fit_20261103_v29"


def main():
    now = datetime.now(timezone.utc).isoformat()
    reg_path = ROOT / "research/POST_RELU_CLASS_MIX_CPU_20261103_v29.json"
    review_path = BASE / "K4_class_mix_CPU_TRAIN_review_01.json"
    reg, review = read(reg_path), read(review_path)
    producer_path = Path(reg["output"]) / "result.json"
    producer = read(producer_path)
    assert review["status"] == "verified_CPU_proposal_only"
    assert review["registration"] == meta(reg_path)
    assert review["producer"] == meta(producer_path)
    assert review["matrix"] == meta(Path(reg["output"]) / "matrix.npz")
    assert review["all11200ownTRAIN_rows_and_innerpartitions_rebuilt"]
    assert len(review["accepted_inner_fits"]) == 9
    assert review["selected_alpha"] == producer["alpha"] == 0.01
    assert review["proposal_gate_passed"]
    assert not review["held_human_outcomes_used"] and not review["Wang_simulated"]
    assert review["actual_native_choice_effect_unknown"]
    old, new = review["diagnostic_only_original"], review["diagnostic_only_mixed"]
    assert new["choice_jsd"] < old["choice_jsd"]
    assert new["accuracy_mae"] > old["accuracy_mae"]
    assert new["argmax_balanced_accuracy"] < old["argmax_balanced_accuracy"]
    for name, digest in reg["source_sha256"].items():
        assert meta(ROOT / name)["sha256"] == digest
    incumbent = meta(BASE / "incumbent_registry_01.json")
    assert incumbent["sha256"] == "743ec1fdb0542df14e4e2e3def265be5ee04c21f74813bf54037a32b27a2fc17"

    costs_path = BASE / "class_mix_CPU_pilot_review_costs_01.json"
    records = [dict(artifact=meta(p), actual_process_seconds=d["actual_process_seconds"],
                    wall_seconds=d["wall_seconds"])
               for p, d in ((producer_path, producer), (review_path, review))]
    write_new(costs_path, dict(schema="class_mix_CPU_pilot_and_independent_review_costs_v29",
        recorded_at=now, previous=meta(BASE / "recurrence_argument_IO_repair_costs_01.json"),
        records=records, additional_actual_process_seconds_lower_bound=sum(
            r["actual_process_seconds"] for r in records), all_prior_costs_retained=True,
        numerical_attempts_repeated=False,
        bookkeeping_and_source_checks_CPU="Unmeasured, not zero; no allowance reset",
        current_native_GPU_attempts_charges_pending_not_zero=True))

    result_path = ROOT / "research/POST_RELU_CLASS_MIX_CPU_RESULT_20261103_v29.json"
    result = dict(schema="sealed_K4_ownTRAIN_post_ReLU_class_mix_CPU_result_v29",
        recorded_at=now, status="verified_numerics_mixed_CPU_diagnostics_native_effect_unknown",
        registration=meta(reg_path), producer=meta(producer_path), independent_TRAIN_review=meta(review_path),
        independent_reviewer=meta(ROOT / "tools/review_class_mix_bridge.py"),
        task="4class", context="source_0", people=20, human_TRAIN_rows=11200,
        inner_source_folds=3, accepted_inner_fits=9, accepted_final_fits=1,
        selected_alpha=review["selected_alpha"],
        reference_inner_crossentropy=review["reference_inner_crossentropy"],
        selected_inner_crossentropy=review["selected_inner_crossentropy"],
        relative_inner_crossentropy_reduction=review["relative_inner_crossentropy_reduction"],
        diagnostic_only={"original": {k: old[k] for k in
                         ("choice_jsd", "accuracy_mae", "argmax_balanced_accuracy", "recall")},
                         "mixed": {k: new[k] for k in
                         ("choice_jsd", "accuracy_mae", "argmax_balanced_accuracy", "recall")}},
        interpretation="The registered CE proposal gate passed; full ownTRAIN CPU distribution error improves while accuracy-pattern error worsens. This is not an accepted native model or held validation. No relaxation of native choice/bias/omission guards.",
        connector="12-free-parameter nonnegative4x4 row-stochastic global matrix, post-ReLU e(t)@M",
        total_activity_preserved=True, no_image_specific_normalization=True,
        supervision="Explicit human ownTRAIN fractional choices; numerical learning, not STDP/R-STDP",
        held_human_outcomes_used=False, SNN_retrained=False, Wang_simulated=False,
        new_human_time_confidence_fit=False, other_outer_contexts_completed=False,
        protected_incumbents=incumbent, best_replaced=False,
        local_costs=meta(costs_path), human_fit_accepted=False,
        Wang_added_value_established=False, goal_complete=False,
        next_action="Preserve the mixed result. A preregistered paired full-Wang pilot and unchanged native choice guards are required before any promotion or observer fitting; complete the live recurrence technical gates without duplicate controllers.")
    write_new(result_path, result)

    prior_path = ROOT / "research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r43.json"
    method = dict(read(prior_path), method_revision=44, recorded_at=now,
        prior_method_declaration=meta(prior_path), current_local_costs=meta(costs_path),
        current_class_mix_CPU_result=meta(result_path), active_CPU_fitters=0,
        protected_best_improvement="Full420-image NMDA confirmation is closed with worsened horse bias; K4 class-mix is independently verified CPU-only with mixed diagnostics. No protected-best promotion or new native behavioral fit.",
        next_action=result["next_action"])
    method_path = ROOT / "research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r44.json"
    write_new(method_path, method)
    runtime_path = ROOT / "research/GOAL_EXECUTION_20261103_v29.json"
    runtime = read(runtime_path)
    write_new(BASE / "runtime_before_class_mix_CPU_seal_01.json", runtime)
    runtime.update(updated_at=now, current_methods=meta(method_path),
        current_local_costs=meta(costs_path), current_class_mix_CPU_result=meta(result_path),
        active_fitting_processes=[], next_action=result["next_action"],
        current_incumbent_refinement_status=method["protected_best_improvement"],
        goal_complete=False, human_fit_accepted=False)
    update_json_preserving_unchanged_line_bytes(runtime_path, runtime)
    continuation_path = ROOT.parent / "work/iterative_human_fit/20261031t201300z/continuation.json"
    continuation = read(continuation_path)
    write_new(BASE / "continuation_before_class_mix_CPU_seal_01.json", continuation)
    continuation.update(updated_at=now, current_methods=meta(method_path),
        current_local_costs=meta(costs_path), current_class_mix_CPU_result=meta(result_path),
        next_action=result["next_action"], goal_complete=False, human_fit_accepted=False)
    update_json_preserving_unchanged_line_bytes(continuation_path, continuation)
    with (ROOT / "research/CODE_CHANGELOG.txt").open("ab") as stream:
        stream.write(("\n" + now + " | Goal29 K4 human-ownTRAIN class-mix CPU pilot sealed: "
            "same frozen SNN/RFF/visual-head/q95,12free global post-ReLU matrix parameters,"
            "all11200source0TRAIN rows and3inner-source partitions independently rebuilt."
            "Nine inner and one final SLSQP fits pass independent scalar objective/gradient/"
            "KKT/feasibility/start guards; alpha.01 selected. InnerCE1.440796->.696463;"
            "diagnostic JSD.032850->.024659 improves but accuracy-patternMAE.076334->.105648"
            "worsens,argmax94.464->93.929percent. Mixed CPU result retained without native "
            "or DT/RT/confidence gain,held evaluation,incumbent promotion or criterion relaxation."
            "Raw e(t)@M preserves zero,total activity and time order; no classifier probabilities "
            "sent to Wang. Human supervision explicit. All costs chained; existing recurrence "
            "controller4888/session44660 remains unique/live,submitted sources unchanged."
            "Methods r44,Goalstage3active/unachieved,old recurring schedulerPAUSED.\n").encode("utf-8"))
    print(result_path)


if __name__ == "__main__":
    main()
