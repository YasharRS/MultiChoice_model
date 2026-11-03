"""Seal the completed physical canary and separate label-free readout control."""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import json

from tools.seal_nmda_charge_image_review import (
    read, meta, write_new, update_json_preserving_unchanged_line_bytes,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / 'work/pooled_human_fit_20261103_v29'
RUN_ID = '20261031t201300z-recurrence-iofix-20261103t191024z'
WORK = ROOT.parent / 'work/kaggle_parallel_vision' / RUN_ID


def main():
    now = datetime.now(timezone.utc).isoformat()
    bank_path = WORK / 'verified_02/comparison.json'; bank = read(bank_path)
    assert bank['status'] == 'verified' and bank['all84argument_receipts_independently_verified']
    assert sum(c['verified_receipts'] for c in bank['runtime_argument_readback']) == 84
    assert bank['new_native_control_paths'] == 400 and bank['new_native_image_paths'] == 0
    terminal_path = WORK / 'terminal_deployment_01.json'; terminal = read(terminal_path)
    assert all(j['status'] == 'COMPLETE' and j['version_number'] == 1 for j in terminal['jobs'].values())
    publication = []
    for row in bank['jobs']:
        assert meta(row['inventory']['path']) == row['inventory']
        inv = read(row['inventory']['path'])
        assert inv['backup_complete'] and len(inv['files']) == 531
        assert all(f['backup_status'] in ('downloaded', 'verified') for f in inv['files'])
        publication.append(dict(ref=row['ref'], version=1, inventory=row['inventory'],
            files=len(inv['files']), bytes=sum(f['downloaded_bytes'] for f in inv['files'])))
    preservation_path = WORK / 'all_published_preservation_review_01.json'
    write_new(preservation_path, dict(status='verified_all_published_hashes',
        completed_collector=meta(bank_path), inventories=publication,
        verification='Each current terminal payload was rehashed by WindowsArtifactInventory during the completed v2 collector; exact inventory hashes also match the earlier physical review.',
        verifier_source=meta(ROOT / 'tools/windows_artifact_inventory.py'),
        files=sum(p['files'] for p in publication), bytes=sum(p['bytes'] for p in publication),
        all_published_files_preserved=True, missing_available_files=0))

    prior_gpu_path = BASE / 'account_costs_after_recurrence_failure_01.json'
    gpu = deepcopy(read(prior_gpu_path)); gpu['previous_ledger'] = meta(prior_gpu_path)
    gpu.update(schema='account_costs_after_recurrence_IO_canary_v29', recorded_at=now)
    for job in terminal['jobs'].values():
        entry = gpu['accounts'][job['account']]
        assert not any(a['ref'] == job['ref'] and a.get('version') == 1 for a in entry['attempts'])
        seconds = (datetime.fromisoformat(job['checked_at']) - datetime.fromisoformat(job['submitted_at'])).total_seconds()
        charge = dict(ref=job['ref'], version=1, status='COMPLETE', wall_seconds=seconds,
            conservative_full_budget=False, conservative_submission_to_observed_terminal=True,
            measured_GPU_quota_seconds=False, actual_execution_and_compilation_confirmed=True,
            native_control_paths=200, native_image_paths=0, all_published_outputs_preserved=True,
            budget_round=RUN_ID)
        entry['attempts'].append(charge); entry['used_seconds'] += seconds
    gpu_path = BASE / 'account_costs_after_recurrence_IO_canary_01.json'
    write_new(gpu_path, gpu)

    readout_path = BASE / 'recurrence_nominal_readout_TRAINfree_review_02.json'
    readout = read(readout_path)
    assert readout['status'] == 'verified_control_only' and readout['native_bank'] == meta(bank_path)
    assert len(readout['cases']) == 4 and readout['actual_readout_path_views'] == 2800
    assert all(c['selected'] and c['selected']['background_crossings'] == 0 for c in readout['cases'])
    plots_path = BASE / 'recurrence_nominal_figures_01/manifest.json'; plots = read(plots_path)
    for artifact in plots['artifacts']: assert meta(artifact['path']) == artifact
    qa_path = plots_path.parent / 'visual_QA.json'
    write_new(qa_path, dict(status='passed', recorded_at=now, manifest=meta(plots_path),
        png_inspected=True, checks=['Full0to100percent scales visible', 'Thresholds/gains and ON/OFF policies labelled',
            'No clipped legends/labels', 'Explicit nominal-only/no-human-fit scope and unchanged primary policy']))
    costs_path = BASE / 'recurrence_IO_terminal_and_readout_costs_01.json'
    record_paths = [WORK / 'verified_01/original_physics_review.json', bank_path,
        BASE / 'recurrence_nominal_readout_control_01/report.json', readout_path, plots_path]
    records = []
    for path in record_paths:
        d = read(path); records.append(dict(artifact=meta(path), actual_process_seconds=d['actual_process_seconds'], wall_seconds=d['wall_seconds']))
    write_new(costs_path, dict(schema='recurrence_terminal_review_and_fair_readout_control_costs_v29',
        recorded_at=now, previous=meta(BASE / 'class_mix_native_preparation_costs_01.json'),
        records=records, additional_actual_process_seconds_lower_bound=sum(r['actual_process_seconds'] for r in records),
        original_physics_review_cost_charged_once_not_rerun=True, all_prior_costs_retained=True,
        failed_readout_review_diagnostic_tests_and_bookkeeping_CPU='Unmeasured, not zero; first failed sources/logs retained',
        current_two_class_mix_GPU_attempts_pending_not_zero=True))
    result_path = ROOT / 'research/TRUE_RECURRENCE_NOMINAL_RESULT_20261103_v29.json'
    result = dict(schema='sealed_true_recurrence_nominal_control_and_fair_readout_v29',
        recorded_at=now, status='verified_physical_canary_label_free_control_only', run_id=RUN_ID,
        native_bank=meta(bank_path), original_physics_review=bank['original_neural_physics_review'],
        local_collector_repair=meta(ROOT / 'research/RECURRENCE_READBACK_COLLECTOR_REPAIR_20261103_v29.json'),
        terminal_state=meta(terminal_path), preservation=meta(preservation_path),
        published_files=1062, published_bytes=sum(p['bytes'] for p in publication),
        full_neurons_per_replica=2000, replicas_per_device=20, actual_physical_GPUs_per_task=2,
        CPU_CUDA_and_old_default_and_concurrent_spikes_verified=True,
        all84actual_argument_and_sensory_payloads_verified=True,
        original20Hz_background=dict(on_crossings_per_task=0, off_crossings_per_task=20, circuits_per_arm_task=20),
        label_free_readout_review=meta(readout_path), label_free_calibrations=readout['cases'],
        interpretation='Both off arms fail the unchanged20Hz background guard. Symmetric label-free threshold selection restores0/20 background crossings at35Hz; off circuits then respond at stronger drives but lose weak-drive sensitivity. This is not human-fit evidence or proof that recurrence is necessary.',
        primary_model_readouts_changed=False, human_or_image_outcomes_used=False,
        new_native_control_paths=400, new_native_image_paths=0, new_human_fits=0,
        next_required_contribution_step='A genuinely matched ownTRAIN native image comparison and fair input/reporting tuning for both ON/OFF arms, followed by original behavioral endpoints, remains mandatory. Do not reject recurrence OFF solely from the untuned20Hz failure.',
        report=meta(plots_path), visual_QA=meta(qa_path), local_costs=meta(costs_path), GPU_costs=meta(gpu_path),
        all_available_outputs_preserved=True, best_replaced=False, human_fit_accepted=False,
        Wang_added_value_established=False, goal_complete=False)
    write_new(result_path, result)

    prior_path = ROOT / 'research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r45.json'
    method = dict(read(prior_path), method_revision=46, recorded_at=now, prior_method_declaration=meta(prior_path),
        active_GPU_jobs=2, active_CPU_fitters=0, current_recurrence_nominal_result=meta(result_path),
        current_local_costs=meta(costs_path), latest_completed_GPU_costs=meta(gpu_path),
        current_GPU_charges='Both recurrence attempts terminal and charged once; two separate class-mix native attempts remain in flight, not zero',
        parallel_finite_controller=dict(path=str(WORK / 'recurrence_controller.json'), historical_pid=4888,
            historical_session=44660, status='terminal_original_collector_issue_resolved_by_separate_verified02',
            verified_bank=meta(bank_path)),
        next_action='Monitor only the existing class-mix PID11004/session2046 controller. After all600nativepaths are independently verified, apply preregistered paired source0TRAIN choice guards before matched observers. Preserve the completed recurrence canary and label-free readout proof; fair ownTRAIN behavioral contribution comparison still remains, no unchanged rerun.')
    method_path = ROOT / 'research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r46.json'; write_new(method_path, method)
    runtime_path = ROOT / 'research/GOAL_EXECUTION_20261103_v29.json'; runtime = read(runtime_path)
    write_new(BASE / 'runtime_before_recurrence_nominal_closure_01.json', runtime)
    runtime.update(updated_at=now, current_methods=meta(method_path), current_recurrence_nominal_result=meta(result_path),
        current_local_costs=meta(costs_path), latest_GPU_cost_ledger=meta(gpu_path),
        active_jobs=[j for j in runtime['active_jobs'] if j['account'] not in ('yasharrs', 'yasharrshahir')],
        parallel_controllers=[c for c in runtime.get('parallel_controllers', []) if c.get('pid') != 4888],
        completed_recurrence_controller=method['parallel_finite_controller'], next_action=method['next_action'],
        current_goal_turn_classification='progress: native400controls/all84argumentreadbacks sealed, symmetric label-free threshold calibration independently replayed, two fresh class-mix native jobs still active',
        goal_complete=False, human_fit_accepted=False)
    update_json_preserving_unchanged_line_bytes(runtime_path, runtime)
    continuation_path = ROOT.parent / 'work/iterative_human_fit/20261031t201300z/continuation.json'
    cont = read(continuation_path)
    write_new(BASE / 'continuation_before_recurrence_nominal_closure_01.json', cont)
    cont.update(updated_at=now, current_methods=meta(method_path), current_recurrence_nominal_result=meta(result_path),
        current_local_costs=meta(costs_path), latest_GPU_cost_ledger=meta(gpu_path),
        parallel_native_controllers=runtime['parallel_controllers'], next_action=method['next_action'],
        goal_complete=False, human_fit_accepted=False)
    update_json_preserving_unchanged_line_bytes(continuation_path, cont)
    with (ROOT / 'research/CODE_CHANGELOG.txt').open('ab') as f:
        f.write(('\n' + now + ' | Goal29 true-recurrence on/off canary CLOSED: both exactv1 COMPLETE;1062files '
            'preserved/hashed,400actualnominalpaths and84actualargument/sensoryreceipts independentlyverified. '
            'Original good full-neuron CPU-CUDA/default-raster/concurrent review reused; local verifier alone '
            'incorrectly expected uniform2400HzEbackground instead of original2392Hz selective/2400Hz nonselective; '
            'new v2 checker retains1e-13/bytes/physics criteria, no GPUrerun or neuralchange. '
            'Unchanged20Hz: off20/20 spontaneousdecisions vs on0/20 per task. One registered symmetric7threshold '
            'label-free readout control reuses400paths; independent contiguous-run/rational-count review passes2800views. '
            'Selected on15HzK3/on10HzK4/off35Hzboth; all0/20 background. At weakgain1 preferredaccuracy '
            'on86.67/75.00percent vs off6.67/0; gain4/16/64 both100percent. No human-fit/necessity claim, '
            'primary20Hz policies unchanged; fair ownTRAIN image tuning remains required. '
            'First independent-review mean-only float64 last-bit mismatch preserved; all decisions exact, '
            'aggregate roundoff<=1e-15 and rational selection replayed, no scientific gate relaxed. '
            'FiguresPNG/PDF/SVG visuallychecked, allcosts chained and terminalGPUcharges deduplicated. '
            'Old controller4888 terminal; class-mix11004/session2046 remains active, no new reporterfits or bestpromotion. '
            'Methods r46, Goalstage3 active/unachieved, old recurring schedulerPAUSED.\n').encode('utf-8'))
    print(result_path)


if __name__ == '__main__':
    main()
