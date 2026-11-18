"""Submit the admitted single private timing comparison once, with intent locks."""
import hashlib,json,shutil
from pathlib import Path
from datetime import datetime,timezone
from tools import deploy_wang_accuracy_dt as deploy
from tools.deploy_sized_wang_hosted_resume import exact_kernel
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
D=B/'work/K3_half_tau24_R1_01/arminarabi/t11-half-time-3506f7696cec/deployment.json'
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def new(p,v):
    with p.open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
    return pin(p)
def main():
    doc=read(D);assert doc['status']=='prepared_local' and 'submission' not in doc
    assert doc['job']['account']==doc['job']['profile']=='arminarabi' and doc['job']['credential_store']=='os_keychain'
    review_path=B/'output/filtered_wang_fit_20261118_01_independent/K3_half_timing_packet_review_01.json';review=read(review_path)
    assert review['status']=='passed_local_packet_only' and review['deployment']==pin(D)
    admission=D.with_name('fresh_account_admission_03.json');proof=read(admission)
    assert proof['deployment']==pin(D) and proof['exact_ref_absence'] and proof['previous_empty_list_version_fields_not_used_as_idle_proof']
    assert (datetime.now(timezone.utc)-datetime.fromisoformat(proof['checked_at'])).total_seconds()<900
    old=read(proof['previous_readback_quota']['path']);assert old['real_quota_passed'] and old['remote_private_readback_and_quota']['gpu_seconds_remaining']>=7000
    prep=read(D.with_name('local_preparation.json'));assert shutil.disk_usage(D.parent).free>=prep['required_total_storage_bytes']
    book,_,fingerprint=deploy.kaggle.prepare_job(doc['job'])
    assert book['is_private'] and book['enable_gpu'] and book['machine_shape']=='NvidiaTeslaT4' and fingerprint==doc['source_fingerprint']
    saved=D.with_name('prepared_deployment_before_submission_01.json')
    with saved.open('xb') as f:f.write(D.read_bytes())
    before=pin(D)
    try:result=deploy.submit(D)
    except Exception as error:
        failure=dict(schema='one_timing_submission_reconciliation_required_v1',prepared=before,current=pin(D),
            error=deploy.kaggle.error_info(error),remote_state_must_be_reconciled_before_retry=True,automatic_resubmission=False,accepted=False)
        new(D.with_name('submission_failure_01.json'),failure)
        print(json.dumps(dict(status='requires_reconciliation',error=failure['error'])));raise SystemExit(1)
    assert result['status']=='exact_private_v1' and result['submission']['version_number']==1
    with deploy.kaggle.account_client(result['job'],timeout=(10,30)) as client:
        metadata,official_fp=exact_kernel(client,result['job']['kernel_slug'],1)
        assert official_fp==result['source_fingerprint'] and metadata.enable_gpu and metadata.is_private and metadata.machine_shape=='NvidiaTeslaT4'
    attestation=dict(schema='exact_private_timing_native_start_attestation_v1',checked_at=datetime.now(timezone.utc).isoformat(),
        ref=result['job']['kernel_slug'],version_number=1,source_fingerprint=official_fp,is_private=True,enable_gpu=True,
        machine_shape='NvidiaTeslaT4',task_status=result['submission']['status'],runtime_GPU_controls_and_DATA_pending=True,
        independent_packet_review=pin(review_path),fresh_account_admission=pin(admission),prepared_deployment=pin(saved),submitted_deployment=pin(D),
        accepted=False)
    receipt=new(D.with_name('official_start_attestation.json'),attestation)
    print(json.dumps(dict(ref=attestation['ref'],version=1,status=result['submission']['status'],attestation=receipt)))
if __name__=='__main__':main()
