"""Seal exact six-account launch and the one actually live finite controller."""
from datetime import datetime,timezone
from pathlib import Path
import json
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.population_gain_api import read,bind,BASE
from tools.kaggle_parallel_vision import write_json


def seal():
    run='goal30-population-gain-20261104t141500z';work=ROOT.parent/'work/kaggle_parallel_vision'/run
    jobs=ROOT/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json';manifest=read(jobs)
    audit=work/'server_submission_validation_01.json';review=read(audit)
    state=work/'deployment.json';deployment=read(state)
    control=work/'population_gain_controller.json';controller=read(control)
    if review['status']!='verified' or review['jobs_manifest']!=bind(jobs) or len(review['jobs'])!=6:
        raise ValueError('Official six exact privatev1 source audits required')
    for r in review['jobs']:
        if not r['is_private'] or not r['enable_gpu'] or r['version']!=1:raise ValueError('Private GPUv1 required')
    if controller['status']!='running' or controller['jobs_manifest_sha256']!=bind(jobs)['sha256']:
        raise ValueError('Actual unique controller must be live')
    command=f"Get-CimInstance Win32_Process -Filter 'ProcessId = {int(controller['pid'])}' | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
    result=subprocess.run(['powershell.exe','-NoProfile','-Command',command],capture_output=True,text=True,check=True)
    live=json.loads(result.stdout)
    if live['ProcessId']!=controller['pid'] or 'tools/monitor_population_gain.py' not in live['CommandLine']:
        raise ValueError('Controller PID no longer owns the registered command')
    current=[]
    for job in manifest['jobs']:
        item=deployment['jobs'][job['job']]
        if item['ref']!=job['kernel_slug'] or item['version_number']!=1:raise ValueError('Submitted identity differs')
        current.append(dict(job=job['job'],ref=item['ref'],version=1,account=job['account'],profile=job['profile'],
                            status_at_seal=item['status'],gain_fraction=job['population_gain_design']['gain_fraction']))
    path=ROOT/'research/POPULATION_COMMON_GAIN_LAUNCH_20261104_v30.json'
    if path.exists():raise FileExistsError('Preserve launch seal')
    value=dict(schema='sealed_six_account_persistent_population_gain_launch_v30',status='exact_private_submissions_verified',
        recorded_at=datetime.now(timezone.utc).isoformat(),jobs_manifest=bind(jobs),server_submission_audit=bind(audit),
        registration=bind(ROOT/'research/POPULATION_COMMON_GAIN_EXECUTION_20261104_v30.json'),
        controller_record=str(control),controller_pid=controller['pid'],controller_session=12212,actual_process_command_verified=live,
        jobs=current,planned_actual_neural_paths=3150,cached_reference_paths_reused=1050,
        native_model_neurons=2000,new_population_size_experiment=False,
        GPU_access_requires_worker_gate=True,live_utilization_requires_fresh_exact_version_samples=True,
        actual_costs_in_flight_not_zero_or_final=True,current_best_replaced=False,human_fit_accepted=False,goal_complete=False)
    write_json(path,value)
    runtime_path=ROOT/'research/GOAL_EXECUTION_20261104_v30.json';runtime=read(runtime_path)
    runtime.update(updated_at=value['recorded_at'],stage='six_account_persistent_population_gain_components_running',
        previous_goal_turn_classification='progress: ordinalconfidence40fits/120starts independently reviewed, stable participant-consistency independently established; no blocker or duplicate refits.',
        current_new_GPU_jobs=current,current_fitting_processes=[],
        current_finite_controllers=[dict(pid=controller['pid'],session=12212,record=str(control),bound_source='tools/monitor_population_gain.py')],
        current_run_id=run,current_jobs_manifest=bind(jobs),current_state=str(state),
        current_population_gain_execution=value['registration'],current_population_gain_launch=bind(path),
        new_GPU_submissions=runtime.get('new_GPU_submissions',0)+6,planned_native_image_paths=3150,
        recurring_scheduler_status='paused',current_wait='one_verified_live_finite_controller',
        next_actions=['Preserve and independently verify every native component/control/old-image replay from all six exactv1 jobs.',
                      'Fit the preregistered mean-preserving population weight on ownTRAIN inner source folds; real native component choices only, original five separate guards.',
                      'No confidence/time calibration rescue, best replacement, fullR10 or human-fit acceptance from this pilot. Keep original endpoint/protocol/margin requirements.'])
    write_json(runtime_path,runtime)
    return value


if __name__=='__main__':
    result=seal();print(json.dumps(dict(status=result['status'],controller_pid=result['controller_pid'],jobs=len(result['jobs']))))
