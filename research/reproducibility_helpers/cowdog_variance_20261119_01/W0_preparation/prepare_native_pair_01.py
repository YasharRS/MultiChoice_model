"""Prepare one reviewed variance sensitivity experiment; never submit here."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,sys,time
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
R=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart')
A=R.parent/'Multichoice_goal38_approved_c119e37'
B=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01'
P=Path(__file__).resolve().parent
sys.path.insert(0,str(R))
from tools import w0_sensory_variance_contract as native,w0_sensory_variance_gpu as packet


def pin(p):
    p=Path(p).resolve();data=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))


def read(p):return json.loads(Path(p).read_bytes())


def checked(receipt):
    assert pin(receipt['path'])['sha256']==receipt['sha256']
    return read(receipt['path'])


def save(p,value):
    with Path(p).open('x',encoding='utf8',newline='\n') as stream:
        json.dump(value,stream,indent=2);stream.write('\n')
    return pin(p)


def main():
    cpu,wall=time.process_time(),time.monotonic()
    review_path=O/'W0_sensory_variance_proposal_review_03/report.json'
    review=read(review_path);assert pin(review_path)['sha256']==native.PROPOSAL_REVIEW_SHA256 and review['status']=='passed'
    assert review['class_log_gains']==native.candidate_spec()['class_log_gains']
    prepared_pin=pin(O/'prepared.json');prepared=checked(prepared_pin)
    bridge_pin=pin(O/'W0_intrinsic_head_lock_01/bridge_lock.json');bridge=checked(bridge_pin)
    baseline=checked(bridge['original_baseline_bank']);base=checked(baseline['registration'])['tasks']['4class']
    target=checked(bridge['target']);reference,candidate=native.parameter_pair()
    assert bridge['current_intrinsic_parameters']==reference
    assert review['reference_parameters']==reference and review['proposed_intrinsic_parameters']==candidate
    private=B/'work/W0_trust_feedback_01/YPK_W0_private_input_01.json'
    assert read(private)['status']=='verified_private_v1' and read(private)['plan']['account']=='yasharkhiabanian'
    trials=[dict(id=name,parameters=params,repeat_ids=[0],threshold_hz=25.,thresholds_hz=[25.],class_gain_spec=native.zero_gain_spec(4))
        for name,params in [('reference-selected-head',reference),('candidate-sensory-variance-a1p5',candidate)]]
    request=dict(schema=native.REQUEST_SCHEMA,task='4class',phase='all',trials=trials,
        registration=baseline['registration'],paired_plan_sha256=baseline['paired_plan']['sha256'],
        filtered_target_sha256=target['target_sha256'],filtered_target_file_sha256=bridge['target']['sha256'],
        base_bridge_sha256=base['sensory']['mapping_sha256'],base_evidence_sha256=base['sensory']['evidence_sha256'],
        baseline_bank_sha256=bridge['original_baseline_bank']['sha256'],scope=prepared['scope'],
        bridge_lock_sha256=bridge_pin['sha256'],selected_head_sha256=bridge['selected_head_sha256'],
        selected_reference_bank_sha256=bridge['selected_reference_bank']['sha256'],
        sensory_variance_proposal_review_sha256=pin(review_path)['sha256'])
    native.validate_trials(request,reference,bridge['selected_class_gain_spec'],bridge['mode'])
    request_pin=save(O/'W0_sensory_variance_request_01.json',dict(schema='W0_sensory_variance_next_request_v1',
        task='4class',scope=prepared['scope'],native_request=request,bridge_lock=bridge_pin,accepted=False,
        final_identity_locked=False,actual_native_measurements_required=True,remote_submissions=0))
    registration=dict(schema='W0_sensory_variance_study_registration_v1',registered_at=datetime.now(timezone.utc).isoformat(),
        prepared=prepared_pin,request=request_pin,bridge_lock=bridge_pin,proposal_review=pin(review_path),
        scientific_probe_plan=pin(P/'scientific_probe_plan_01.json'),
        CPU_validation_receipt=pin(O/'W0_sensory_variance_CPU_fixture_01/technical_receipt.json'),
        actual_reference_native_bank=bridge['selected_reference_bank'],
        additional_prior_cost_ledger=read(O/'W0_native_feedback_finalizer_02/native_review_01/verified_bank.json')['cost_ledger'],
        source_pins=[pin(R/'tools'/name) for name in (*packet.NEW_FILES,'w0_sensory_variance_fixture.py')],
        owner='yasharkhiabanian',exact_private_input_route=pin(private),full_images_per_arm=720,actual_repeats=1,total_DATA_paths=1440,
        native_parameters_and_shared_gains=trials,original_anchor_constructor_unchanged=True,
        validation='All original gates plus actual reference/candidate/pair 4000-neuron CPU/CUDA cases, saved CPU isolation, exact original-anchor raster replay and exact selected W0 R0 arrays. The separate physical rate/event dose test preserves the signal mean.',
        no_structural_CUDA_or_SNN_change=True,only_technical_fixture_expanded=True,
        no_head_qualification_or_history_relabeling=True,no_new_human_or_target_upload=True,
        legacy_private_aggregate_capsule_members_skipped_by_existing_bootstrap=True,
        one_new_variance_sensitivity_point_not_a_measured_improvement=True,
        minimum_R3_and_final_R10_requirements_unchanged=True,accepted=False,remote_submissions=0)
    regpin=save(P/'native_study_registration_01.json',registration)
    result=packet.prepare(A,Path(prepared_pin['path']),Path(request_pin['path']),Path(regpin['path']),
        B/'work/W0_sensory_variance_R1_01','yasharkhiabanian',parent_banks=(),active_deployments=[])
    assert result['execution_binding']['fresh_data_batches']==72 and result['cache_parent_ancestry']==[]
    receipt=save(P/'native_preparation_receipt_01.json',dict(schema='W0_sensory_variance_packet_preparation_receipt_v1',
        registration=regpin,result=result,process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,
        submissions=0,accepted=False))
    print(json.dumps(dict(receipt=receipt,deployment=result['deployment'],submissions=0)))


if __name__=='__main__':main()
