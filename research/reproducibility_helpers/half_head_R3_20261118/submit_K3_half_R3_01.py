"""Submit one preregistered unchanged half-head paired R3 confirmation."""
import hashlib,json,shutil
from datetime import datetime,timezone
from pathlib import Path
from tools import deploy_wang_accuracy_dt as deploy
from tools.deploy_sized_wang_hosted_resume import exact_kernel
BASE=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
OUT=BASE/'output/filtered_wang_fit_20261118_01'
IND=BASE/'output/filtered_wang_fit_20261118_01_independent'
DEP=BASE/'work/k3_half_R3_01/arminarabi/t11-half-r3-d94875f42809/deployment.json'
def pin(p):
    p=Path(p).resolve();b=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
def save(p,body):
    with Path(p).open('x',encoding='utf8') as f:json.dump(body,f,indent=2);f.write('\n')
def main():
    review=IND/'concrete_K3_half_R3_packet_review_01.json'
    assert pin(review)['sha256']=='f7ceb57c8426ced0ba6abeb729f85d64968004994de52d7a38a45fad9776e538'
    assert pin(DEP)['sha256']=='855f476c98f2084378c5159cd57cfd9a8d54dea440feeb9c32116040bfef0d0e'
    doc=json.loads(DEP.read_bytes());prep=json.loads(DEP.with_name('local_preparation.json').read_bytes())
    assert doc['request']['repeat_ids']==[0,1,2] and prep['fresh_data_batches']==162 and doc['parents']==[]
    required=prep['future_execution_output_forecast_bytes']+prep['storage']['active_remaining_forecast_bytes']+512*2**20
    free=shutil.disk_usage(DEP.parent).free;assert free>=required
    before=DEP.with_name('prepared_deployment_before_submission_01.json')
    with before.open('xb') as f:f.write(DEP.read_bytes())
    registration=dict(schema='same_half_K3_head_native_R3_execution_v1',recorded_at=datetime.now(timezone.utc).isoformat(),status='authorized_unique_submission_pending',study=prep['study'],concrete_prelaunch_review=pin(review),prepared_deployment=pin(before),input_manifest=prep['candidate_input'],owner='arminarabi',ref=doc['job']['kernel_slug'],version=1,repeat_ids=[0,1,2],fresh_DATA_batches=162,native_paths=3240,quote_GPU_seconds=20000,quote_is_actual_charge=False,required_output_and_reserve_bytes=required,free_bytes=free,source=pin(__file__),same_head_parameters_and_clock=True,repeat0_replay_not_extra_observation=True,raw_human_uploaded=False,accepted=False)
    save(REPO/'research/SHARED_K3_HALF_R3_EXECUTION_20261118.json',registration)
    old=deploy.remote_preflight
    def check(doc):
        result=old(doc);assert result['gpu_seconds_remaining']>=20000,'Insufficient real quota for conservative full R3 quote';return result
    deploy.remote_preflight=check
    result=deploy.submit(DEP)
    with deploy.kaggle.account_client(result['job'],timeout=(10,30)) as client:metadata,fp=exact_kernel(client,result['job']['kernel_slug'],1)
    assert fp==result['source_fingerprint']
    proof=dict(ref=result['job']['kernel_slug'],version_number=1,source_fingerprint=fp,is_private=metadata.is_private,enable_gpu=metadata.enable_gpu,enable_tpu=metadata.enable_tpu,machine_shape=metadata.machine_shape,checked_at=datetime.now(timezone.utc).isoformat())
    save(DEP.with_name('official_start_attestation.json'),proof)
    save(DEP.with_name('submitted_exact_v1_01.json'),dict(deployment=pin(DEP),submission=result['submission'],official_start_attestation=pin(DEP.with_name('official_start_attestation.json')),accepted=False))
    print(json.dumps(dict(ref=result['job']['kernel_slug'],status=result['submission']['status'],version=1,deployment=pin(DEP))))
if __name__=='__main__':main()
