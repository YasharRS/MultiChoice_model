"""Seal one independently reviewed native-feedback proposal and prepare it locally."""
from datetime import datetime,timezone
import hashlib,json,os
from pathlib import Path
import sys,time
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
A=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_approved_c119e37')
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01';P=Path(__file__).resolve().parent
sys.path.insert(0,str(R))
from tools import w0_native_feedback_contract as native
from tools import w0_native_feedback_gpu as gpu

def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def checked(r):assert pin(r['path'])['sha256']==r['sha256'];return read(r['path'])
def put(p,value):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2);f.write('\n')
    return pin(p)

def main():
    start,cpu=time.monotonic(),time.process_time()
    review_path=O/'W0_native_feedback_independent_review_01/report.json';review=read(review_path)
    assert pin(review_path)['sha256']==native.PROPOSAL_REVIEW_SHA256 and review['status']=='passed'
    assert review['class_log_gains']==native.candidate_spec()['class_log_gains']
    prepared=pin(O/'prepared.json');original=checked(prepared)
    bridge_pin=pin(O/'W0_intrinsic_head_lock_01/bridge_lock.json');bridge=checked(bridge_pin)
    baseline=checked(bridge['original_baseline_bank']);base=checked(baseline['registration'])['tasks']['4class']
    target=checked(bridge['target']);reference,candidate=native.parameter_pair()
    assert bridge['current_intrinsic_parameters']==reference and review['proposed_intrinsic_parameters']==candidate
    trials=[dict(id='reference-selected-head',parameters=reference,repeat_ids=[0],threshold_hz=25.,thresholds_hz=[25.],class_gain_spec=native.zero_gain_spec(4)),
            dict(id='candidate-native-feedback-NMDA-Cow',parameters=candidate,repeat_ids=[0],threshold_hz=25.,thresholds_hz=[25.],class_gain_spec=native.candidate_spec())]
    request=dict(schema=native.REQUEST_SCHEMA,task='4class',phase='all',trials=trials,
        registration=baseline['registration'],paired_plan_sha256=baseline['paired_plan']['sha256'],
        filtered_target_sha256=target['target_sha256'],filtered_target_file_sha256=bridge['target']['sha256'],
        base_bridge_sha256=base['sensory']['mapping_sha256'],base_evidence_sha256=base['sensory']['evidence_sha256'],
        baseline_bank_sha256=bridge['original_baseline_bank']['sha256'],scope=original['scope'],
        bridge_lock_sha256=bridge_pin['sha256'],selected_head_sha256=bridge['selected_head_sha256'],
        selected_reference_bank_sha256=bridge['selected_reference_bank']['sha256'],
        feedback_proposal_review_sha256=pin(review_path)['sha256'])
    native.validate_trials(request,reference,bridge['selected_class_gain_spec'],bridge['mode'])
    envelope=dict(schema='W0_native_feedback_next_request_v1',task='4class',scope=original['scope'],
        native_request=request,bridge_lock=bridge_pin,accepted=False,final_identity_locked=False,
        actual_native_measurements_required=True,remote_submissions=0)
    request_pin=put(O/'W0_native_feedback_request_01.json',envelope)
    registration=dict(schema='W0_native_feedback_study_registration_v1',registered_at=datetime.now(timezone.utc).isoformat(),
        prepared=prepared,request=request_pin,bridge_lock=bridge_pin,proposal_review=pin(review_path),
        actual_reference_native_bank=bridge['selected_reference_bank'],
        additional_prior_cost_ledger=read(O/'W0_post_bottleneck_GP_finalizer_01/native_review_01/verified_bank.json')['cost_ledger'],
        source_pins=[pin(R/'tools'/x) for x in gpu.NEW_FILES],
        owner='aahm18766',full_images_per_arm=720,actual_repeats=1,total_DATA_paths=1440,
        native_parameters_and_shared_gains=request['trials'],original_anchor_constructor_unchanged=True,
        validation='Unchanged worker with fresh original CPU/CUDA/dual-device/old-raster/isolation gates. Both physical parameter sets already have independently preserved full native banks. New per-role parameters/gains must match raw arguments; reference raw arrays must replay the retained W0 R0 exactly.',
        no_structural_CUDA_or_SNN_change=True,no_head_qualification_or_history_relabeling=True,
        no_new_human_or_target_upload=True,legacy_private_aggregate_capsule_members_skipped_by_existing_bootstrap=True,
        predicted_gain_is_not_native_result=True,minimum_R3_and_final_R10_requirements_unchanged=True,
        accepted=False,remote_submissions=0)
    registration_pin=put(P/'native_study_registration_01.json',registration)
    active=B/'work/K3_gain24_R1_01/yasharkhiabanian/t11-gain24-7f6d2b8da15b/deployment.json'
    result=gpu.prepare(A,Path(prepared['path']),Path(request_pin['path']),Path(registration_pin['path']),
                       B/'work/W0_native_feedback_R1_01','aahm18766',parent_banks=(),active_deployments=[active])
    receipt=dict(schema='W0_native_feedback_preparation_receipt_v1',registration=registration_pin,result=result,
        process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,
        submissions=0,accepted=False)
    put(P/'native_preparation_receipt_01.json',receipt)
    print(json.dumps(receipt))

if __name__=='__main__':main()
