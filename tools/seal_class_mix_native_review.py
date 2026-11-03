"""Preserve the negative paired native result, costs and unchanged incumbents."""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from tools.seal_nmda_charge_image_review import (
    read, meta, write_new, update_json_preserving_unchanged_line_bytes,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / 'work/pooled_human_fit_20261103_v29'
RUN_ID = '20261031t201300z-class-mix-20261103t193209z'
WORK = ROOT.parent / 'work/kaggle_parallel_vision' / RUN_ID


def main():
    now = datetime.now(timezone.utc).isoformat()
    bank_path = WORK/'verified_01/comparison.json'; bank = read(bank_path)
    review_path = BASE/'class_mix_native_choice_TRAIN_review_01.json'; review = read(review_path)
    choices_path = BASE/'class_mix_native_choice_screen_01.json'; choices = read(choices_path)
    assert bank['status'] == review['status'] == 'verified'
    assert bank['native_data_paths'] == 600 and review['native_bank'] == meta(bank_path)
    assert review['producer'] == meta(choices_path)
    assert not review['eligible_for_matched_TRAIN_observer_calibration']
    assert review['choice_guards'] == dict(choice_jsd=False, accuracy_mae=False,
        max_response_bias=True, tie_fraction=True, timeout_fraction=False)
    assert all(c['readout_eligible'] for c in bank['candidates'])
    terminal_path = WORK/'terminal_deployment_01.json'; terminal = read(terminal_path)
    assert all(j['status'] == 'COMPLETE' and j['version_number'] == 1 for j in terminal['jobs'].values())
    publication = []
    for entry in bank['jobs']:
        assert meta(entry['inventory']['path']) == entry['inventory']
        inv = read(entry['inventory']['path'])
        assert inv['backup_complete'] and all(f['backup_status'] in ('downloaded','verified') for f in inv['files'])
        publication.append(dict(ref=inv['ref'], version=1, files=len(inv['files']),
            bytes=sum(f['downloaded_bytes'] for f in inv['files']), inventory=entry['inventory']))
    assert sum(p['files'] for p in publication) == 1088
    preservation_path = WORK/'all_published_preservation_review_01.json'
    write_new(preservation_path, dict(status='verified_all_published_hashes',
        verification='Every exact terminal artifact rehashed by WindowsArtifactInventory during the completed independent native collector',
        completed_collector=meta(bank_path), inventories=publication,
        files=1088, bytes=sum(p['bytes'] for p in publication), missing_available_files=0))
    gpu_prior = BASE/'account_costs_after_recurrence_IO_canary_01.json'
    gpu = deepcopy(read(gpu_prior)); gpu['previous_ledger'] = meta(gpu_prior)
    gpu.update(schema='account_costs_after_class_mix_native_pilot_v29', recorded_at=now)
    for entry in terminal['jobs'].values():
        account = gpu['accounts'][entry['account']]
        assert not any(a['ref'] == entry['ref'] and a.get('version') == 1 for a in account['attempts'])
        seconds = (datetime.fromisoformat(entry['checked_at']) - datetime.fromisoformat(entry['submitted_at'])).total_seconds()
        account['attempts'].append(dict(ref=entry['ref'], version=1, status='COMPLETE', wall_seconds=seconds,
            conservative_submission_to_observed_terminal=True, measured_GPU_quota_seconds=False,
            actual_execution_and_compilation_confirmed=True, native_image_paths=300,
            all_published_outputs_preserved=True, budget_round=RUN_ID))
        account['used_seconds'] += seconds
    gpu_path = BASE/'account_costs_after_class_mix_native_01.json'; write_new(gpu_path, gpu)
    plots_path = BASE/'class_mix_native_choice_figures_01/manifest.json'; plots = read(plots_path)
    for artifact in plots['artifacts']: assert meta(artifact['path']) == artifact
    qa_path = plots_path.parent/'visual_QA.json'
    write_new(qa_path, dict(status='passed', recorded_at=now, manifest=meta(plots_path), png_inspected=True,
        checks=['Accuracy/confusion0to100percent', 'Bias axis symmetric around0 in percentage points',
            'Omission axis labelled and0based', 'No clipped matrix labels/legends/colorbar',
            'TRAIN-only200images/20people/R3 and2of5relativeguards explicit', 'No invented DT/RT/confidence curves']))
    costs_path = BASE/'class_mix_native_finalization_costs_01.json'; records = []
    for path in (bank_path, choices_path, review_path, plots_path):
        d = read(path); records.append(dict(artifact=meta(path),
            actual_process_seconds=d['actual_process_seconds'], wall_seconds=d['wall_seconds']))
    write_new(costs_path, dict(schema='class_mix_native_collection_choice_review_and_plot_costs_v29',
        recorded_at=now, previous=meta(BASE/'class_mix_observer_preparation_costs_01.json'), records=records,
        additional_actual_process_seconds_lower_bound=sum(r['actual_process_seconds'] for r in records),
        all_prior_costs_retained=True, new_observer_fits=0,
        API_tests_plot_QA_sealing_bookkeeping_CPU='Unmeasured,notzero'))
    incumbent = meta(BASE/'incumbent_registry_01.json')
    assert incumbent['sha256'] == '743ec1fdb0542df14e4e2e3def265be5ee04c21f74813bf54037a32b27a2fc17'
    result_path = ROOT/'research/POST_RELU_CLASS_MIX_NATIVE_RESULT_20261103_v29.json'
    result = dict(schema='sealed_K4_class_mix_native_ownTRAIN_result_v29', recorded_at=now,
        status='scientific_negative_independently_verified', run_id=RUN_ID,
        design=meta(ROOT/'research/POST_RELU_CLASS_MIX_NATIVE_20261103_v29.json'),
        native_bank=meta(bank_path), choice_TRAIN_review=meta(review_path), choices=meta(choices_path),
        CPU_proposal=meta(ROOT/'research/POST_RELU_CLASS_MIX_CPU_RESULT_20261103_v29.json'),
        terminal_state=meta(terminal_path), preservation=meta(preservation_path),
        published_files=1088, published_bytes=sum(p['bytes'] for p in publication),
        full_neuron_CPU_CUDA_old_anchor_and_physical_overlap_passed=True,
        source0_TRAIN_people=20, sources=40, noisy_images=200, human_rows=4000, actual_native_repeats=3,
        native_paths=600, independent_metrics=review['independent_metrics'], choice_guards=review['choice_guards'],
        native_controls_eligible=True, eligible_for_new_observers=False, new_observer_fits=0,
        held_human_outcomes_used=False, SNN_trained=False, Wang_parameters_changed=False,
        interpretation='A12parameter human-TRAIN global post-ReLU matrix reduces marginal response bias but worsens actual full-Wang response-distribution and accuracy-pattern errors; timeouts rise1to6of600. CPU probability loss improvement did not transfer to the native behavioral objective. Do not calibrate time/confidence to rescue this failed choice result.',
        no_new_DT_RT_confidence_or_joint_score=True, protected_incumbents=incumbent, best_replaced=False,
        all_available_outputs_preserved=True, report=meta(plots_path), visual_QA=meta(qa_path),
        local_costs=meta(costs_path), GPU_costs=meta(gpu_path), human_fit_accepted=False,
        Wang_added_value_established=False, goal_complete=False,
        next_action='Preserve this negative native result and diagnose the mismatch between CPU evidence-fraction supervision and the full-Wang decision link on ownTRAIN. Any new connector/input optimization must be justified by actual native choice behavior, preserve original guards, and get a fresh immutable registration; no unchanged matrix retry or SNN retraining without bottleneck evidence.')
    write_new(result_path, result)
    prior_path = ROOT/'research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r48.json'
    method = dict(read(prior_path), method_revision=49, recorded_at=now, prior_method_declaration=meta(prior_path),
        active_GPU_jobs=0, active_CPU_fitters=0, current_class_mix_native_result=meta(result_path),
        current_local_costs=meta(costs_path), latest_completed_GPU_costs=meta(gpu_path),
        current_GPU_charges='All registered attempts terminal and charged once; no current GPU attempt in flight',
        unique_finite_controller=dict(path=str(WORK/'class_mix_controller.json'), historical_pid=11004,
            historical_session=2046, status='terminal_class_mix_bank_verified'),
        actual_current_native_results_unverified=False, current_native_results_unverified=False,
        new_human_fits=0, current_class_mix_observer_stage='not_run_native_choice_failure',
        next_action=result['next_action'])
    method_path = ROOT/'research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r49.json'; write_new(method_path, method)
    runtime_path = ROOT/'research/GOAL_EXECUTION_20261103_v29.json'; runtime = read(runtime_path)
    write_new(BASE/'runtime_before_class_mix_native_closure_01.json', runtime)
    runtime.update(updated_at=now, status='goal3_active_class_mix_native_negative_reviewed_next_native_objective_diagnosis',
        current_methods=meta(method_path), current_class_mix_native_result=meta(result_path),
        current_local_costs=meta(costs_path), latest_GPU_cost_ledger=meta(gpu_path),
        active_jobs=[], active_fitting_processes=[], parallel_controllers=[],
        finite_controller_pid=None, finite_controller_exec_session=None,
        native_controller_pid=None, native_controller_exec_session=None,
        finite_controller=method['unique_finite_controller'], native_controller=method['unique_finite_controller'],
        current_GPU_inflight_costs=dict(previous_attempts_closed_in=meta(gpu_path), attempts=[], charges_unfinished_not_zero=False),
        next_action=result['next_action'], current_goal_turn_classification='progress: full600nativepaths/1088files and ownTRAIN4000row choice comparison independently verified; negative result preserved without observer rescue or best promotion',
        goal_complete=False, human_fit_accepted=False)
    for branch in runtime.get('native_branches', []):
        if branch.get('run_id') == RUN_ID:
            branch.update(status='scientific_choice_failure_independently_verified', controller_terminal=True,
                verified_bank=meta(bank_path), choice_review=meta(review_path), native_paths_verified=600)
    update_json_preserving_unchanged_line_bytes(runtime_path, runtime)
    continuation_path = ROOT.parent/'work/iterative_human_fit/20261031t201300z/continuation.json'
    cont = read(continuation_path); write_new(BASE/'continuation_before_class_mix_native_closure_01.json', cont)
    cont.update(updated_at=now, current_methods=meta(method_path), current_class_mix_native_result=meta(result_path),
        current_local_costs=meta(costs_path), latest_GPU_cost_ledger=meta(gpu_path),
        parallel_native_controllers=[], next_action=result['next_action'], goal_complete=False, human_fit_accepted=False)
    update_json_preserving_unchanged_line_bytes(continuation_path, cont)
    with (ROOT/'research/CODE_CHANGELOG.txt').open('ab') as f:
        f.write(('\n'+now+' | Goal29 K4 class-mix native pilot CLOSED: both exactprivatev1 COMPLETE;1088publishedfiles '
            'preserved/hashed,600actual full2000-neuron pairedR3 paths and all CPU-CUDA/old-raster/concurrent controls verified. '
            'Independent scalar4000row source0TRAIN choices: JSD.071308->.078425,accuracyMAE.107500->.111667 worse; '
            'maxresponsebias.042667->.026000 better; ties0both,timeouts1->6of600. Only2of5originalguards pass. '
            'No new time/confidence reporters or jointscore; prepared observer adapter remains UNUSED, no scientific retry '
            'or bestpromotion. All20subjects/5noises/40balanced TRAINsources intact; no heldhuman scoring, SNN training, '
            'Wangparameter change, classifier probabilities as sensory input or extra normalization. '
            'Negative psychometric/bias/confusion plotsPNG/PDF/SVG visuallychecked; missing humanPear-to-Cup errors '
            'remain in this pilot. Allpastcosts chained and both terminalGPUcharges deduplicated. '
            'Oldcontroller11004 terminal; no activeGPU/fitter. Next ownTRAIN diagnosis targets CPU-proxy/native-link '
            'mismatch under the original objective and guards, not repeated unchanged M or blind SNN retraining. '
            'Methodsr49, Goalstage3active/unachieved, old recurring schedulerPAUSED.\n').encode('utf-8'))
    print(result_path)


if __name__ == '__main__':
    main()
