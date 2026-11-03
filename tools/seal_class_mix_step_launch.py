"""Seal exact new native attempts, actual controller liveness and carried costs."""
from datetime import datetime,timezone
from pathlib import Path
import json
import subprocess
from tools.seal_nmda_charge_image_review import read,meta,write_new,update_json_preserving_unchanged_line_bytes

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'
RUN_ID='20261031t201300z-mix-native-search-20261103t202829z'
WORK=ROOT.parent/'work/kaggle_parallel_vision'/RUN_ID


def main():
    now=datetime.now(timezone.utc).isoformat();jobs_path=ROOT/'dist/kaggle_parallel_vision'/RUN_ID/'jobs_manifest.json'
    jobs=read(jobs_path);state=read(WORK/'deployment.json');pre=read(WORK/'independent_input_preflight_01.json')
    server=read(WORK/'server_submission_validation_01.json')
    if (pre['status']!='verified_not_submitted' or pre['native_data_paths_planned']!=1800
            or server['status']!='verified' or server['jobs_manifest']!=meta(jobs_path)
            or read(WORK/'source_upload_controller.json')['status']!='ready'):
        raise ValueError('Complete independent source/input/private-v1 launch checks required')
    registration_path=ROOT/'research/CLASS_MIX_NATIVE_STEP_CONTROLLER_20261103_v29.json';reg=read(registration_path)
    for name,digest in reg['source_sha256'].items():
        if meta(ROOT/name)['sha256']!=digest:raise ValueError('Bound live controller/collection/scoring source changed')
    ps="Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*-m tools.run_class_mix_step_stage*' } | Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Depth 3"
    response=subprocess.run(['powershell.exe','-NoProfile','-Command',ps],check=True,capture_output=True,text=True,encoding='utf-8',timeout=30)
    processes=json.loads(response.stdout)
    if isinstance(processes,dict):processes=[processes]
    controller=read(WORK/'class_mix_step_controller.json')
    if (len(processes)!=1 or RUN_ID not in processes[0]['CommandLine']
            or processes[0]['ProcessId']!=controller['pid'] or controller['status']!='running'):
        raise ValueError('One actually live exact-command controller required; never infer from a lock')
    live_path=WORK/'actual_controller_process_01.json'
    write_new(live_path,dict(recorded_at=now,processes=processes,observation='Fresh Win32 exact-process identity',exec_session=88403))
    attempts=[]
    for job in jobs['jobs']:
        entry=state['jobs'][job['job']]
        if entry['version_number']!=1 or entry['ref']!=job['kernel_slug'] or entry['status'] not in ('QUEUED','RUNNING','COMPLETE'):
            raise ValueError('Exact active/completedv1 state required')
        attempts.append(dict(account=job['account'],profile=job['profile'],ref=entry['ref'],version=1,
            submitted_at=entry['submitted_at'],status_at_recording=entry['status'],observed_at=now,
            costs_in_flight=True,contractual_software_cap=None,actual_quota_and_platform_limits_apply=True))
    costs_path=BASE/'class_mix_step_preparation_costs_01.json'
    preparation=read(WORK/'preparation.json')
    write_new(costs_path,dict(schema='chained_native_mix_step_preparation_costs_v29',recorded_at=now,
        previous=meta(BASE/'class_mix_link_diagnosis_costs_02.json'),
        records=[dict(artifact=meta(WORK/name),actual_process_seconds=d['actual_process_seconds'],wall_seconds=d['wall_seconds'])
            for name,d in (('preparation.json',preparation),('independent_input_preflight_01.json',pre))],
        additional_actual_process_seconds_lower_bound=preparation['actual_process_seconds']+pre['actual_process_seconds'],
        API_upload_tests_and_bookkeeping_CPU='Unmeasured, not zero',all_prior_costs_retained=True,new_human_fits=0))
    inflight_path=BASE/'class_mix_step_GPU_inflight_01.json'
    write_new(inflight_path,dict(schema='pending_native_mix_step_GPU_charges_v29',recorded_at=now,
        previous_closed_ledger=meta(BASE/'account_costs_after_class_mix_native_01.json'),attempts=attempts,
        actual_costs_not_zero_or_final=True,quota_is_official_account_measurement_not_this_wall_ledger=True))
    launch_path=ROOT/'research/CLASS_MIX_NATIVE_STEP_LAUNCH_REVIEW_20261103_v29.json'
    incumbent=meta(BASE/'incumbent_registry_01.json')
    if incumbent['sha256']!='743ec1fdb0542df14e4e2e3def265be5ee04c21f74813bf54037a32b27a2fc17':
        raise ValueError('Protected best models changed')
    launch=dict(schema='independent_actual_native_mix_step_launch_review_v29',status='verified_private_v1_native_results_pending',
        recorded_at=now,run_id=RUN_ID,jobs_manifest=meta(jobs_path),state_path=str(WORK/'deployment.json'),
        independent_input_preflight=meta(WORK/'independent_input_preflight_01.json'),
        official_server_source_privacy_and_version=meta(WORK/'server_submission_validation_01.json'),
        independent_link_diagnosis=meta(ROOT/'research/CLASS_MIX_NATIVE_LINK_RESULT_20261103_v29.json'),
        design=meta(ROOT/'research/CLASS_MIX_NATIVE_STEP_SEARCH_20261103_v29.json'),
        source_bundle=meta(jobs['jobs'][0]['bundle_path']),raw_human_upload=False,
        native_paths_planned=1800,ownTRAIN_images=200,ownTRAIN_human_rows=4000,actual_repeats_planned=3,
        unique_native_controller=dict(pid=controller['pid'],exec_session=88403,path=str(WORK/'class_mix_step_controller.json')),
        actual_controller_liveness=meta(live_path),protected_incumbents=incumbent,
        local_costs=meta(costs_path),pending_GPU_costs=meta(inflight_path),
        runtime_native_GPU_gates_pending=True,assigned_hardware_or_RUNNING_not_numerical_progress=True,
        best_replaced=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_new(launch_path,launch)
    method_path=ROOT/'research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r52.json'
    method=dict(schema='current_optimization_methods_v29',method_revision=52,goal_revision=29,recorded_at=now,
        prior_method_declaration=meta(ROOT/'research/CURRENT_OPTIMIZATION_METHODS_20261103_v29_r51.json'),
        status='three_actual_native_initial_points_live_private_exactv1',current_launch=meta(launch_path),
        physical_method='Three independently preparedSobol initial points on global human-TRAIN mixing strength and mean-preserving sensory contrast; full2000neurons/20isolatedreplicas/device/two physical GPUs requested per account. SNN/intrinsic Wang/gain/q95/readout unchanged. Actual native observations precede any GP update or fit claim.',
        current_local_costs=meta(costs_path),pending_GPU_costs=meta(inflight_path),
        active_jobs=attempts,active_fitting_processes=[],unique_finite_controller=launch['unique_native_controller'],
        protected_incumbents=incumbent,best_replaced=False,new_human_observer_fits=0,
        recurring_scheduler='PAUSED',human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False,
        tests=meta(BASE/'native_mix_stage_tests_01.xml'),tests_passed=8,
        next_action='Monitor the existing controller, preserve all available exactv1 artifacts, independently verify raw native paths/choices. Only choice-qualified points receive matched ownTRAIN time/confidence reports; then assess originalJ/constraints and a specifically justified GP proposal. Other contexts/R10/true-recurrence image comparison remain unfinished.')
    write_new(method_path,method)
    runtime_path=ROOT/'research/GOAL_EXECUTION_20261103_v29.json';runtime=read(runtime_path)
    runtime.update(updated_at=now,status='goal3_active_actual_native_mix_step_initial_three_accounts',
        run_id=RUN_ID,jobs_manifest=meta(jobs_path),state_path=str(WORK/'deployment.json'),
        current_optimization_methods=meta(method_path),current_native_execution=meta(registration_path),
        current_class_mix_step_launch=meta(launch_path),active_jobs=attempts,active_fitting_processes=[],
        native_controller=launch['unique_native_controller'],finite_controller=launch['unique_native_controller'],
        finite_controller_pid=controller['pid'],finite_controller_exec_session=88403,
        finite_controller_terminal=False,native_controller_status='running_exact_command_verified',
        all_current_native_jobs_terminal=False,actual_current_native_results_unverified=True,
        current_native_results_unverified=True,parallel_finite_controllers=[],
        native_GPU_stage='Three new exactv1 native optimizer initial points are RUNNING/QUEUED; CUDA gates/compile/data batches still require worker proof. No new accepted behavioral fit.',
        source_upload_exec_session=None,uploader_terminal=True,
        input_preflight=launch['independent_input_preflight'],server_submission_validation=launch['official_server_source_privacy_and_version'],
        current_local_costs=meta(costs_path),latest_local_cost_closure=meta(costs_path),
        current_GPU_inflight_costs=meta(inflight_path),new_remote_submissions=3,
        readonly_dashboard_process=read(WORK/'dashboard_viewer_refresh_01.json'),
        latest_dashboard_snapshot=meta(WORK/'dashboard_snapshot_01.txt'),
        next_action=method['next_action'],next_local_stage=dict(status='awaiting_verified_native_bank_and_choice_guards_no_active_fitter'),
        last_goal_turn_classification='progress',user_requested_pause=False,human_fit_accepted=False,goal_complete=False)
    runtime.setdefault('native_branches',[]).append(dict(run_id=RUN_ID,jobs_manifest=meta(jobs_path),
        registration=meta(registration_path),state_path=str(WORK/'deployment.json'),controller_terminal=False,
        controller=launch['unique_native_controller'],scope='source0TRAIN200images/3initialpoints/actualR3',human_fit_accepted=False))
    update_json_preserving_unchanged_line_bytes(runtime_path,runtime)
    with (ROOT/'research/CODE_CHANGELOG.txt').open('a',encoding='utf-8') as stream:
        stream.write('\n'+now+' | Goal29 native optimization continuation:3privateexactv1 K4 Sobol initial points on yasharrshahir/personal,ibrainbytes,barekati77;1800pairedR3 paths on same200source0TRAINimages. Actual global matrix step and contrast; SNN/full2000-neuron intrinsic dynamics/gain/q95/readout unchanged. Independent141input programs,oldrawanchor,privacy/source/version preflights passed; runtimeCUDA gates/results pending. One actual controllerPID'+str(controller['pid'])+'/session88403; old recurring scheduler remainsPAUSED. Protected best unchanged; all prior costs chained. Read-only dashboard adds explicit point labels and fixes unrelated-job truthy fallback.\n')
    print(json.dumps(dict(status=launch['status'],controller_pid=controller['pid'],native_points=3,goal_complete=False)))


if __name__=='__main__':main()
