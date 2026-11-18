"""Prepare the explicitly requested extra queue hedge; no submission or API."""
import copy, hashlib, json, os, sys, time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01'
P=Path(__file__).resolve().parent
I=B/'output/filtered_wang_fit_20261118_01_independent'
sys.path.insert(0,str(R));sys.dont_write_bytecode=True
from tools import prepare_fixed_half_head_timing as builder

def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def read(p):return json.loads(Path(p).read_bytes())
def put(p,v):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,indent=2,ensure_ascii=False);f.write('\n')
    return pin(p)

def main():
    cpu,wall=time.process_time(),time.monotonic()
    auth=P/'YPK_queue_hedge_authorization_01.json'
    authority=dict(schema='explicit_K3_same_seed_queue_hedge_authorization_v1',recorded_at=datetime.now(timezone.utc).isoformat(),
        user_instruction_fa=['ولش کن. روی بقیه اکانت ها دوباره اجرا بفرست','بفرست برای yashar khiabanian'],
        exact_account='yasharkhiabanian',previous_ref='arminarabi/t11-half-time-3506f7696cec',
        supersession='Latest explicit user direction authorizes one additional identical run on this owner while the previous queued run remains. This supersedes the earlier cancellation-before-reroute condition for this hedge only.',
        permitted_additional_submissions=1,predecessor_cancel_required=False,prior_remote_run_not_stopped=True,
        no_same_ref_resubmission_or_unknown_intent_retry=True,
        statistical_repetition_policy='Same identity/image/role/masterseed/slot are duplicate technical measurements, NOT new repetitions or independent observations. Retain all costs and compare duplicate outputs.',
        inputs_and_scientific_acceptance_unchanged=True,accepted=False)
    authpin=put(auth,authority)
    prior=B/'work/ypc_k3/yasharkhiabanian/t11-adaptive-class-1e30557a8f31/remote_preflight.json'
    actual=read(prior)['private_inputs']
    assert actual['remote']==dict(dataset='yasharkhiabanian/t11-wang-v50-ea1d9ea97b32',version=1,is_private=True,pages=1,files=1)
    route=read(O/'preferred_private_inputs_migration_hmohammadi03_cached_01/3class.json')
    route.pop('recent_metadata_and_quota',None)
    route['plan'].update(account='yasharkhiabanian',profile='yasharkhiabanian',dataset=actual['remote']['dataset'])
    route.update(remote=actual['remote'],readback=actual['readback'],historical_full_readback=pin(prior),
        fresh_full_readback_still_pending=True,scope='Local preparation from the actual existing private-v1 readback. Live same-owner source/quota checks still required before submission.')
    routepath=P/'YPK_cached_private_input_route_01.json';put(routepath,route)
    study=copy.deepcopy(read(P/'study_registration_01.json'))
    study['recorded_at']=datetime.now(timezone.utc).isoformat()
    study['first_native_comparison']['expected_owner']='yasharkhiabanian'
    study['status']='registered_user_requested_same_seed_queue_hedge_pending_live_admission'
    study['execution_hedge']=dict(authorization=authpin,one_extra_exact_owner=True,prior_ref=authority['previous_ref'],prior_cancel_required=False,duplicates_are_not_extra_repetitions=True)
    studypath=P/'study_YPK_queue_hedge_01.json';put(studypath,study)
    args=SimpleNamespace(prepared=O/'prepared.json',study=studypath,input_manifest=O/'shared_K3_rank_one_half_preparation_01/inputs/export_manifest.json',
        private_input=routepath,base_repo=R.parent/'Multichoice_goal38_approved_c119e37',output=B/'work/K3_half_tau24_R1_YPK_01',
        half_support=I/'half_rank_one_preparation_01/half_rank_one_support_01.py',
        active_deployment=[B/'work/K3_half_tau24_R1_01/arminarabi/t11-half-time-3506f7696cec/deployment.json'])
    result=builder.prepare(args)
    receipt=dict(schema='YPK_K3_hedge_preparation_receipt_v1',authorization=authpin,study=pin(studypath),result=result,
        process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,remote_submissions=0,new_fits=0,accepted=False)
    put(P/'YPK_hedge_preparation_receipt_01.json',receipt)
    print(json.dumps(receipt))
if __name__=='__main__':main()
