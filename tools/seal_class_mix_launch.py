"""Seal verified native launch and provenance, without behavioral fitting."""
from datetime import datetime, timezone
from pathlib import Path
import json
import subprocess
import time

import numpy as np

from tools.seal_nmda_charge_image_review import (
    read, meta, write_new, update_json_preserving_unchanged_line_bytes,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / 'work/pooled_human_fit_20261103_v29'
RUN_ID = '20261031t201300z-class-mix-20261103t193209z'
WORK = ROOT.parent / 'work/kaggle_parallel_vision' / RUN_ID


def main():
    cpu, tick = time.process_time(), time.monotonic()
    now = datetime.now(timezone.utc).isoformat()
    jobs_path = ROOT / 'dist/kaggle_parallel_vision' / RUN_ID / 'jobs_manifest.json'
    jobs = read(jobs_path); deployment = read(WORK / 'deployment.json')
    pre = read(WORK / 'independent_input_preflight_01.json')
    server = read(WORK / 'server_submission_validation_01.json')
    assert pre['status'] == 'verified_not_submitted' and pre['native_data_paths_planned'] == 600
    assert server['status'] == 'verified' and server['jobs_manifest'] == meta(jobs_path)
    assert read(WORK / 'source_upload_controller.json')['status'] == 'ready'
    proof_path = BASE / 'K4_class_mix_CPU_TRAIN_review_01.json'; proof = read(proof_path)
    assert meta(proof['matrix']['path']) == proof['matrix']
    with np.load(proof['matrix']['path'], allow_pickle=False) as z:
        accepted = z['matrix'].copy()
    actual = np.load(WORK / '4class_portable/class_mix_evidence/matrix.npy', allow_pickle=False)
    np.testing.assert_array_equal(actual, accepted)
    for job in jobs['jobs']:
        entry = deployment['jobs'][job['job']]
        assert entry['ref'] == job['kernel_slug'] and entry['version_number'] == 1
        assert entry['status'] in ('RUNNING', 'QUEUED', 'COMPLETE')
        assert job['current_class_mix_image_v29'] and not job['snn_training']
        assert not job['recurrent_fitting'] and not job['human_data_uploaded']
    reg_path = ROOT / 'research/POST_RELU_CLASS_MIX_CONTROLLER_20261103_v29.json'
    reg = read(reg_path)
    old_reg_path = ROOT / 'research/TRUE_RECURRENCE_IO_CONTROLLER_20261103_v29.json'
    old_reg = read(old_reg_path)
    for registration in (reg, old_reg):
        for name, digest in registration['source_sha256'].items():
            assert meta(ROOT / name)['sha256'] == digest, name
    ps = "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and ($_.ProcessId -eq 11004 -or $_.ProcessId -eq 4888) } | Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Depth 3"
    reply = subprocess.run(['powershell.exe', '-NoProfile', '-Command', ps], check=True,
                           capture_output=True, text=True, encoding='utf-8', timeout=30)
    processes = json.loads(reply.stdout)
    if isinstance(processes, dict): processes = [processes]
    processes = {p['ProcessId']: p for p in processes}
    assert 'tools.monitor_class_mix_images' in processes[11004]['CommandLine']
    assert 'tools.monitor_recurrence_nominal_iofix' in processes[4888]['CommandLine']
    assert RUN_ID in processes[11004]['CommandLine']
    live_path = WORK / 'controllers_actual_processes_01.json'
    write_new(live_path, dict(recorded_at=now, processes=list(processes.values()),
        observation='Actual Win32 process commands, not lock-file inference'))
    incumbent = meta(BASE / 'incumbent_registry_01.json')
    assert incumbent['sha256'] == '743ec1fdb0542df14e4e2e3def265be5ee04c21f74813bf54037a32b27a2fc17'
    costs_path = BASE / 'class_mix_native_preparation_costs_01.json'
    records = []
    for path in (WORK / 'preparation.json', WORK / 'independent_input_preflight_01.json'):
        d = read(path); records.append(dict(artifact=meta(path),
            actual_process_seconds=d['actual_process_seconds'], wall_seconds=d['wall_seconds']))
    write_new(costs_path, dict(schema='class_mix_native_preparation_and_launch_costs_v29',
        recorded_at=now, previous=meta(BASE / 'class_mix_CPU_pilot_review_costs_01.json'),
        records=records, additional_actual_process_seconds_lower_bound=sum(r['actual_process_seconds'] for r in records),
        all_prior_costs_retained=True, source_upload_API_tests_and_bookkeeping_CPU='Unmeasured, not zero',
        last_closed_GPU_ledger=meta(BASE / 'account_costs_after_recurrence_failure_01.json'),
        current_four_GPU_attempts_pending_not_zero=True))
    launch_path = ROOT / 'research/POST_RELU_CLASS_MIX_LAUNCH_REVIEW_20261103_v29.json'
    launch = dict(schema='independent_class_mix_native_launch_review_v29', recorded_at=now,
        status='verified_private_v1_launch_native_result_pending', run_id=RUN_ID,
        design=meta(ROOT / 'research/POST_RELU_CLASS_MIX_NATIVE_20261103_v29.json'),
        jobs_manifest=meta(jobs_path), state_path=str(WORK / 'deployment.json'),
        server_submission_validation=meta(WORK / 'server_submission_validation_01.json'),
        actual_input_preflight=meta(WORK / 'independent_input_preflight_01.json'),
        exact_independently_fitted_matrix_replayed=True, matrix=meta(WORK / '4class_portable/class_mix_evidence/matrix.npy'),
        CPU_review=meta(proof_path), actual_process_liveness=meta(live_path),
        unique_native_controller=dict(pid=11004, exec_session=2046, path=str(WORK / 'class_mix_controller.json')),
        parallel_recurrence_controller=dict(pid=4888, exec_session=44660,
            path=str(Path(old_reg['state_path']).parent / 'recurrence_controller.json')),
        two_disjoint_TRAIN_shards=True, native_image_paths_planned=600, canonical_batches=52,
        scope='200source0TRAINimages,all5noises,40balanced sources,actualR3; othercontexts/held/finalR10 notdone',
        original_Wang_parameters_unchanged=True, no_SNN_training=True,
        human_supervision_explicit=True, raw_human_records_uploaded=False,
        native_GPU_utilization_requires_fresh_exact_worker_telemetry=True,
        observer_fitting_started=False, current_native_results_independently_verified=False,
        protected_incumbents=incumbent, best_replaced=False,
        local_costs=meta(costs_path), tests=meta(BASE / 'class_mix_input_UI_tests_01.xml'),
        tests_passed=8, human_fit_accepted=False, Wang_added_value_established=False, goal_complete=False)
    write_new(launch_path, launch)
    prior_path = ROOT / 'research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r44.json'
    next_action = ('Monitor only the existing PID11004/session2046 class-mix controller and '
        'PID4888/session44660 recurrence controller, preserving all files. After independent '
        '600-path native verification, enforce unchanged paired source0 TRAIN choice/bias/tie/timeout '
        'guards before matched observation fitting. Keep all closed negatives/protected bests; '
        'no CPU probability score is a native fit, no source0 R3 pilot is finalR10.')
    method = dict(read(prior_path), method_revision=45, recorded_at=now,
        prior_method_declaration=meta(prior_path), jobs_manifest=meta(jobs_path),
        state_path=str(WORK / 'deployment.json'), server_validation=launch['server_submission_validation'],
        active_GPU_jobs=4, active_CPU_fitters=0, current_class_mix_native_launch=meta(launch_path),
        physical_method='New12parameter human-TRAIN class-mix connector through fixed full Wang; two disjoint R3 shards. Original recurrence on/off I/O-corrective canaries continue independently. No new observer fit.',
        unique_finite_controller=dict(path=str(WORK / 'class_mix_controller.json'), pid=11004,
            session=2046, status='running_actual_command_verified'),
        parallel_finite_controller=dict(path=launch['parallel_recurrence_controller']['path'],
            pid=4888, session=44660, status='running_actual_command_verified'),
        current_local_costs=meta(costs_path), tests=launch['tests'], tests_passed=8,
        next_action=next_action)
    method_path = ROOT / 'research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r45.json'
    write_new(method_path, method)
    runtime_path = ROOT / 'research/GOAL_EXECUTION_20261103_v29.json'; runtime = read(runtime_path)
    write_new(BASE / 'runtime_before_class_mix_native_launch_01.json', runtime)
    old_state = read(old_reg['state_path']); active = []
    for state in (old_state, deployment):
        for j in state['jobs'].values():
            if j.get('status') in ('RUNNING', 'QUEUED'):
                active.append({k: j[k] for k in ('job', 'account', 'ref', 'version_number', 'status')})
    controller = dict(path=str(WORK / 'class_mix_controller.json'), pid=11004,
                      exec_session=2046, status='running', process_live_verified=True)
    runtime.update(updated_at=now, status='goal3_active_K4_class_mix_native_and_true_recurrence_controls',
        run_id=RUN_ID, jobs_manifest=meta(jobs_path), state_path=str(WORK / 'deployment.json'),
        current_methods=meta(method_path), current_local_costs=meta(costs_path),
        current_class_mix_native_launch=meta(launch_path), current_stage=3,
        active_jobs=active, active_fitting_processes=[], next_action=next_action,
        finite_controller_pid=11004, finite_controller_exec_session=2046,
        native_controller_pid=11004, native_controller_exec_session=2046,
        finite_controller=controller, native_controller=controller,
        parallel_controllers=[controller, dict(path=launch['parallel_recurrence_controller']['path'],
            pid=4888, exec_session=44660, status='running', process_live_verified=True)],
        current_goal_turn_classification='progress: new independent raw-matrix/source/600-input proof, two private exactv1 native submissions and preserved controllers; no human-fit acceptance',
        goal_complete=False, human_fit_accepted=False)
    runtime.setdefault('native_branches', []).append(dict(name='K4_post_ReLU_human_ownTRAIN_class_mix',
        run_id=RUN_ID, jobs_manifest=meta(jobs_path), state_path=str(WORK / 'deployment.json'),
        controller_pid=11004, controller_exec_session=2046, planned_native_paths=600,
        status='submitted_native_verification_pending', controller_terminal=False))
    update_json_preserving_unchanged_line_bytes(runtime_path, runtime)
    cont_path = ROOT.parent / 'work/iterative_human_fit/20261031t201300z/continuation.json'
    cont = read(cont_path); write_new(BASE / 'continuation_before_class_mix_native_launch_01.json', cont)
    cont.update(updated_at=now, current_methods=meta(method_path), current_local_costs=meta(costs_path),
        current_class_mix_native_launch=meta(launch_path), next_action=next_action,
        parallel_native_controllers=runtime['parallel_controllers'], goal_complete=False, human_fit_accepted=False)
    update_json_preserving_unchanged_line_bytes(cont_path, cont)
    timing_path = WORK / 'launch_seal_process_cost_01.json'
    write_new(timing_path, dict(actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick,
        outside_numerical_search=True, not_a_zero_compute_claim=True))
    with (ROOT / 'research/CODE_CHANGELOG.txt').open('ab') as f:
        f.write(('\n' + now + ' | Goal29 prospective K4 post-ReLU class-mix native pilot: '
            'independent fitted-M byte equality, original protocol/source0 ownership, all52actual schedules '
            'and600pairedR3 seed/slot/image paths verified; explicit human supervision, no probability inputs, '
            'no rawhumans/SNNweights uploaded. Fixed SNN/visualhead/q95/gain8/c1/1000ms and full2000-neuron '
            'Wang20replicas/device/twoT4s; unchanged NMDA CPU-CUDA/oldnative rawspike/serial-concurrent gates. '
            'Eight input/UI testsPASS; initial display-patch newline-anchor mismatch preserved before anysourcewrite, '
            'corrected only read-only discovery/display, submittedmanifest bytes unchanged. '
            'Two private exactv1 jobs on ibrainbytes/barekati77; official source/privacy/T4 requests verified. '
            'Actual quotas16.27/26.21h atpreflight; storage1.578GBforecast vs3.752GBfree. '
            'Unique new controller11004/session2046, original recurrence4888/session44660 remains separately live; '
            'no duplicate monitoring/download/fitting, rawhuman upload, new observer score or bestpromotion. '
            'Original five choice guards/all original margins/folds/finalidentityR10 preserved; source0TRAINpilot '
            'does not prove finalfit or Wangnecessity. All priorcosts retained, four GPUcharges in flight; '
            'methodr45, Goalstage3 active/unachieved, old recurring schedulerPAUSED.\n').encode('utf-8'))
    print(launch_path)


if __name__ == '__main__':
    main()
