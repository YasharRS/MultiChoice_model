"""Bind one prespecified input-strength correction and prepare its private packet."""
import hashlib,json,sys,time
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime,timezone
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent';P=Path(__file__).resolve().parent
sys.path.insert(0,str(R));sys.dont_write_bytecode=True
from tools import prepare_shared_half_cowdog24p as builder,shared_half_cowdog24p_native as native
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def put(p,v):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,indent=2);f.write('\n')
    return pin(p)
def main():
    old=B/'work/K3_half_timing_native_preparation_01';parent=json.loads((old/'study_registration_01.json').read_bytes())
    cpu=O/'K3_gain24_CPU_fixture_01/technical_receipt.json';receipt=json.loads(cpu.read_bytes());assert receipt['CPU_fixture_passed']
    study=dict(schema='fixed_half_K3_cowdog24p_native_study_v1',registered_at=datetime.now(timezone.utc).isoformat(),authority=parent['authority'],
        correction_proposal=pin(R/'research/K3_COW_DOG_IDENTIFICATION_PROPOSAL_20261119.json'),
        parent_tau24_independent_review=pin(O/'K3_half_tau24_independent_review_02/report.json'),
        parent_R3_independent_review=parent['parent_R3_independent_review'],timing_independent_review=parent['timing_independent_review'],
        research_head_qualified=False,parent_failure_retained='Original half-head neutral-reference tie SEM unresolved; tau24 R1 additionally failed four point guards. Neither is accepted/final.',
        local_diagnostic=parent['local_diagnostic'],
        first_native_comparison=dict(expected_owner='yasharkhiabanian',task='3class',full_images=540,actual_paths=1080,repeats=[0],seed=2026110201,
            role_inputs='Identical unscaled frozen half-head evidence; declared shared post-ReLU/contrast class strengths differ once. Canonical base identity is not the full effective model identity.',
            technical_anchor='Unchanged original capsule theta0/zero gains; original raster/count replay on both physical T4 GPUs.',
            controls='Unchanged nominal constructor per actual role spec; exact cached tau24 reference DATA replay required offline.'),
        parameters_by_role=native.parameters_by_role(),class_gain_spec_by_role=native.class_gain_specs(),
        CPU_validation_receipt=pin(cpu),required_CPU_CUDA_cases=['default','mixed_ab','mixed_ba','target_tau24_ab','target_tau24_ba','target_tau24_pair'],
        actual_GPU_controls_pending=True,
        input_manifest=parent['input_manifest'],
        scalar_rate_encoding='Use canonical K-1 log coordinates and dependent last=-sum(v). Original proposal last-log rounding may differ below1e-15; actual exp(u) multipliers must be bit-identical.',
        supervision_scope='One independent Cow/Dog input-response identification point after the measured negative Cow/Horse direction; no gradient or improvement claim. Numerical feedback, not STDP/R-STDP. Original frozen human-TRAIN half-head provenance unchanged.',
        scoring=parent['scoring'],comparisons=['Fresh paired tau24 old-strength reference','Frozen same-half theta20 R0','Original neutral R0'],
        fitness_acceptance='All original separate accuracy/DT HH margins and five point/paired guards retained; R3/R10/true zero-DATA/C1 required before final success.',
        private_input_policy='Existing owned private source with historical aggregates skipped by bootstrap; no new human rows/targets/IDs/diagnostic probabilities uploaded.',
        reference_replay_scope='Require27batches and all13stored physical input/count/readout arrays against prior actual tau24 R0. DATA neuron rasters are unavailable; original technical raster gates remain.',
        companion_negative_native_review=pin(O/'K3_gain24_independent_review_01/report.json'),
        technical_retry=True,cause_verified_before_retry=pin(P/'portable_gain_cause_review_01.json'),
        registered_gain_registry=pin(P/'registered_cowdog24_gains.json'),exact_failed_attempt_class_gain_values_preserved=True,
        local_CPU_fixture_reused_without_new_simulation=True,
        new_fits=0,parameter_grid=False,remote_submissions=0,accepted=False,final_identity_locked=False)
    sp=P/'study_registration_02.json';put(sp,study)
    args=SimpleNamespace(prepared=O/'prepared.json',study=sp,input_manifest=O/'shared_K3_rank_one_half_preparation_01/inputs/export_manifest.json',
        private_input=old/'YPK_cached_private_input_route_01.json',base_repo=R.parent/'Multichoice_goal38_approved_c119e37',
        output=B/'work/K3_cowdog24p_R1_01',half_support=I/'half_rank_one_preparation_01/half_rank_one_support_01.py',active_deployment=[Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project/work/W0_native_feedback_R1_owner04/yasharkhiabanian/w0-feedback-49a5b95f7961/deployment.json')])
    cpu_start,wall=time.process_time(),time.monotonic();result=builder.prepare(args)
    receipt=dict(schema='K3_shared_cowdog24p_local_preparation_receipt_v1',study=pin(sp),result=result,
        process_CPU_seconds=time.process_time()-cpu_start,wall_seconds=time.monotonic()-wall,new_fits=0,remote_submissions=0,accepted=False)
    put(P/'preparation_receipt_02.json',receipt);print(json.dumps(receipt))
if __name__=='__main__':main()
