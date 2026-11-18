"""Preserve an exact pre-native GPU allocation failure, including empty listings."""
from datetime import datetime,timezone
import hashlib,json,shutil
from pathlib import Path
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01'
D=B/'work/W0_native_feedback_R1_owner03/mehrdaddolatabadi/w0-feedback-29c00ce7f5d8/deployment.json'
P=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def main():
    doc=read(D);watch=read(D.with_name('watch.json'))
    controller=O/'W0_native_feedback_observer_01/controller.json';state=read(controller)
    assert state['pid']==20336 and state['observation_attempts']>=2 and state['task_status']==watch['status']=='ERROR'
    inventory=Path(watch['inventory']);inv=read(inventory)
    assert inv['session_status']=='ERROR' and inv['available_files']==inv['downloaded_files']==0 and inv['errors']==[]
    log=next(D.parent.rglob('published-kernel.log'))
    text=''.join(x['data'] for x in read(log))
    assert "FileNotFoundError: [Errno 2] No such file or directory: 'nvidia-smi'" in text
    assert 'WANG_PROGRESS ' not in text and 'VISION_GPU ' not in text
    prior=B/'work/W0_post_R3_GP_n1/mehrdaddolatabadi/w0-intrinsic-766c46f2a75a'
    priorlog=next(prior.rglob('published-kernel.log'));priortext=''.join(x['data'] for x in read(priorlog))
    assert 'FileNotFoundError' in priortext and 'nvidia-smi' in priortext
    attestation=read(D.with_name('official_start_attestation.json'))
    assert attestation['enable_gpu'] is True and attestation['enable_tpu'] is False and attestation['is_private'] is True
    out=O/'W0_native_feedback_failed_owner_review_01';out.mkdir(exist_ok=False)
    sources=[D,D.with_name('official_start_attestation.json'),inventory,log,priorlog,controller,
             O/'W0_native_feedback_finalizer_01/runtime.json',D.with_name('watch.json')]
    copies=[]
    for i,path in enumerate(sources):
        target=out/(str(i).zfill(2)+'_'+path.name);shutil.copyfile(path,target)
        assert target.read_bytes()==path.read_bytes();copies.append(dict(source=pin(path),preserved=pin(target)))
    record=dict(schema='independent_pre_native_GPU_unavailable_failure_review_v1',status='failure_preserved_before_native_simulation',
        checked_at=datetime.now(timezone.utc).isoformat(),ref=doc['job']['kernel_slug'],version=1,account='mehrdaddolatabadi',
        actual_terminal_status='ERROR',requested_private_T4_GPU_metadata_confirmed=True,
        actual_failure="nvidia-smi binary absent before CUDA setup and before the native worker",
        same_account_prior_run_has_same_missing_GPU_tool_failure=True,
        source_or_model_parameter_failure_demonstrated=False,fresh_native_DATA_paths=0,
        measured_native_GPU_device_seconds=0.,authoritative_billed_wall_seconds=None,
        original_inventory_backup_complete_remains_false=True,available_published_working_files=0,
        all_available_published_logs_preserved=True,two_exact_terminal_observations_confirmed=True,
        original_frozen_capsule_and_all_previous_neural_results_retained=True,
        additional_prior_cost_ledger=read(P/'native_study_registration_03.json')['additional_prior_cost_ledger'],
        artifacts=copies,
        next_action='Exclude this owner from automatic GPU work pending a demonstrated runtime fix. Transfer the unchanged point to the runtime-verified YPK owner, with a new immutable ref and private source readback. Never remove the GPU check or run on CPU.',
        local_waiters_safe_to_stop=dict(observer_pid=20336,CPU_waiter_pid=17024,CPU_launcher_pid=16896,no_numerical_stage_started=True),
        accepted=False,new_GPU_submissions=0)
    with (out/'report.json').open('x',encoding='utf8',newline='\n') as f:json.dump(record,f,indent=2);f.write('\n')
    print(json.dumps(dict(report=pin(out/'report.json'),status=record['status'],published_files=0)))
if __name__=='__main__':main()
