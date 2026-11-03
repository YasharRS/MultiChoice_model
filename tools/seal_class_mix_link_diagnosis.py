"""Seal a new TRAIN diagnostic and its costs without promoting any model."""
from datetime import datetime,timezone
from pathlib import Path
import json
from tools.seal_nmda_charge_image_review import read,meta,write_new,update_json_preserving_unchanged_line_bytes

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'


def main():
    now=datetime.now(timezone.utc).isoformat()
    path=BASE/'class_mix_native_link_TRAIN_review_02.json';proof=read(path)
    if proof['status']!='verified' or proof['models_fitted'] or proof['held_human_outcomes_read']:
        raise ValueError('Independent TRAIN-only scalar review required')
    producer=read(proof['producer']['path'])
    if meta(proof['producer']['path'])!=proof['producer']:raise ValueError('Producer changed')
    cost_path=BASE/'class_mix_link_diagnosis_costs_02.json'
    write_new(cost_path,dict(schema='chained_class_mix_native_link_diagnosis_costs_v29',recorded_at=now,
        previous=meta(BASE/'class_mix_native_finalization_costs_01.json'),
        failed_local_attempt=meta(BASE/'class_mix_link_diagnostic_failure_01/failure.json'),
        producer=proof['producer'],independent_review=meta(path),
        additional_actual_process_seconds_lower_bound=producer['actual_process_seconds']+proof['actual_process_seconds'],
        additional_observed_wall_seconds=producer['wall_seconds']+proof['wall_seconds']+2.6976159,
        unmeasured_failed_CPU_tests_and_bookkeeping='Not measured, not zero; original failed wall/source/registration preserved.',
        all_prior_costs_retained=True,new_fits=0,new_native_paths=0))
    seal_path=ROOT/'research/CLASS_MIX_NATIVE_LINK_RESULT_20261103_v29.json'
    seal=dict(schema='sealed_class_mix_native_link_diagnosis_v29',status='independently_verified_TRAIN_diagnostic_only',
        recorded_at=now,independent_review=meta(path),results=proof['results'],
        scope=producer['scope'],costs=meta(cost_path),new_fits=0,new_native_paths=0,
        interpretation='New matrix expresses the human pear-to-cup fraction in the CPU evidence but not in actual full-Wang decisions; most unique decisions occur after about9of30bins. This quantifies a proxy/native-link mismatch for this identity, not proof of missing SNN information, an input-truncation bug or a new causal discovery for the whole project.',
        previous_related_diagnostics='Older visual and other human-head temporal/contrast branches remain closed; do not re-run their negative settings. This diagnosis concerns the newly tested post-ReLU matrix.',
        next_action='Bounded actual-native matrix-step/sensory-contrast initial points on the exact same source0 TRAIN support, pairedR3; preserve all guards and incumbent. No unchangedM1 retry or posterior held selection.',
        best_replaced=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_new(seal_path,seal)
    prior=ROOT/'research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r50.json'
    method_path=ROOT/'research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r51.json'
    method=dict(schema='current_optimization_methods_v29',method_revision=51,recorded_at=now,goal_revision=29,
        prior_method_declaration=meta(prior),status='verified_native_link_mismatch_preparing_bounded_native_search',
        current_TRAIN_diagnostic=meta(seal_path),current_local_costs=meta(cost_path),
        latest_completed_GPU_costs=read(prior)['latest_completed_GPU_costs'],
        physical_method='No new native measurement yet. Preparing3fixedSobol initial points in global matrix strength and sensory contrast; full2000-neuron dynamics/SNN/gain/q95/readout unchanged. This is a scientific new model block, not a technical retry.',
        active_jobs=[],active_fitting_processes=[],recurring_scheduler='PAUSED',
        protected_incumbents=read(prior)['protected_incumbents'],best_replaced=False,
        human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False,next_action=seal['next_action'])
    write_new(method_path,method)
    runtime_path=ROOT/'research/GOAL_EXECUTION_20261103_v29.json';runtime=read(runtime_path)
    runtime.update(updated_at=now,current_optimization_methods=meta(method_path),current_local_costs=meta(cost_path),
        latest_local_cost_closure=meta(cost_path),status='goal3_active_verified_link_mismatch_preparing_native_step_search',
        last_goal_turn_classification='progress',current_class_mix_link_diagnosis=meta(seal_path),
        next_action=seal['next_action'],next_local_stage=dict(status='preparing_bounded_native_initial_points_no_active_fitter'))
    update_json_preserving_unchanged_line_bytes(runtime_path,runtime)
    with (ROOT/'research/CODE_CHANGELOG.txt').open('a',encoding='utf-8') as stream:
        stream.write('\n'+now+' | New class-mix ownTRAIN scalar diagnosis: native decisions follow early evidence winner99.5%, median latency294.85ms/9bins; pear-to-cup human11%, evidence12.34%, native0%. No new fit or promotion. Preserved local mean-metadata mismatch failure; v2 strictly distinguishes exact tick-weighted reference means from equal-bin new endpoint metadata. Actual inputs/spikes unchanged. Costs chained; bounded native2D step/contrast proposal preparation only.\n')
    print(json.dumps(dict(status=seal['status'],next_action=seal['next_action'])))


if __name__=='__main__':main()
