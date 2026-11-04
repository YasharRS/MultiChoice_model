"""Seal the completed physics result and retain its qualified/negative cases."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json
from tools.vision_artifacts import sha256_file


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha256_file(p))


def run():
    base=ROOT.parent/'work/pooled_human_fit_20261104_v30'
    folder=ROOT.parent/'work/kaggle_parallel_vision/goal30-synapse-path-20261104t103100z'
    output=ROOT/'research/SYNAPTIC_PRECISION_NOMINAL_RESULT_20261104_v30.json'
    if output.exists():raise FileExistsError('Preserve the prior completed physical result')
    controller=read(folder/'synaptic_controller.json');bank_path=folder/'verified_01/comparison.json';bank=read(bank_path)
    costs_path=base/'account_costs_after_synaptic_nominal_01.json';costs=read(costs_path)
    if controller['status']!='synaptic_nominal_bank_verified' or bank['status']!='verified' or bank['new_native_control_paths']!=160:
        raise ValueError('Complete independently reviewed terminal native bank required')
    if costs['independent_published_rehash']['files']!=858 or len(costs['additional_deduplicated_terminal_attempts'])!=2:
        raise ValueError('All terminal outputs and both current costs required')
    rows=[];readbacks=0;arrays=0
    for job in bank['jobs']:
        if job['status']!='verified' or len(job['physical_devices'])!=2 or job['physical_overlap_seconds']<=0:
            raise ValueError('Both physical devices, parity and actual overlap required')
        if not all(v['passed'] for v in job['replay_checks'].values()):raise ValueError('Original/default/native replay failed')
        inv=read(job['inventory']['path'])
        if bind(job['inventory']['path'])!=job['inventory'] or not inv['backup_complete']:
            raise ValueError('Full preserved exact-version inventory changed')
        for item in inv['files']:
            if item['name'].endswith('_arguments.json') or item['name'].endswith('/arguments.json'):
                record=read(item['local_path'])
                if record['status']!='device_run_completed_readback_verified' or not all(v['passed'] for v in record['parameter_readback']):
                    raise ValueError('An actual compiled argument did not reach its neuron array')
                readbacks+=1;arrays+=len(record['parameter_readback'])
        for c in job['cases']:
            rows.append(dict(task=job['task'],parameters=c['parameters'],background_crossings=c['background_crossings'],
                preferred=c['preferred_control'],eligible=c['nominal_control_eligible']))
    qualified=[r for r in rows if r['eligible']]
    rejected=[r for r in rows if not r['eligible']]
    if (len(qualified)!=2 or any(r['parameters']['sensory_event_scale']!=2.5 or r['background_crossings'] for r in qualified)
            or len(rejected)!=2 or any(r['background_crossings']!=20 for r in rejected) or readbacks!=44):
        raise ValueError('Observed prospective physical control result differs')
    result=dict(schema='sealed_full_Wang_synaptic_precision_control_v30',recorded_at=datetime.now(timezone.utc).isoformat(),
        status='verified_physics_sensory_precision_qualified_joint_tauI_GABA_point_ineligible',
        native_bank=bind(bank_path),terminal_state=bank['terminal_state'],costs=bind(costs_path),
        published_files=858,published_bytes=costs['independent_published_rehash']['bytes'],
        actual_parameter_loads_verified=readbacks,actual_parameter_arrays_verified=arrays,
        full_neurons_per_replica=2000,replicas_per_device=20,actual_devices_per_task=2,
        default_original_and_CPU_CUDA_and_concurrency_passed=True,
        nominal_control_paths=160,qualified=qualified,rejected_joint_points=rejected,
        interpretation='The pure sensory-event a2.5 control passed nominal gates in both tasks. Joint tauI16/GABA8 caused20/20background crossings in both and is not promoted. This does not reject every possible inhibitory timescale or establish human-fit improvement.',
        next='Measure a1.5/a2.5 on frozen protected-input source0TRAIN images, plus matched true-OFF control. Then actual ownTRAIN joint objective and constrained noise-aware GP where valid.',
        new_SNN_training=False,new_human_fits=0,new_image_paths=0,held_outcomes_read=False,
        protected_best_changed=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_json(output,result)
    runtime=ROOT/'research/GOAL_EXECUTION_20261104_v30.json';state=read(runtime)
    state.update(stage='qualified_native_image_pilot_preparation',updated_at=datetime.now(timezone.utc).isoformat(),
        current_new_GPU_jobs=[],current_finite_controllers=[],current_synaptic_nominal_result=bind(output),
        latest_GPU_cost_ledger=bind(costs_path),new_native_control_paths=160,current_fitting_processes=[])
    write_json(runtime,state)
    print(json.dumps(dict(status=result['status'],published_files=858,actual_parameter_loads=readbacks,qualified_cases=len(qualified))))
    return result


if __name__=='__main__':run()
