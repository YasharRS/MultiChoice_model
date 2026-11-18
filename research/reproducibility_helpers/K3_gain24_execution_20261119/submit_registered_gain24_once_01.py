"""One expressly authorized private same-seed hedge. Never resubmit an intent."""
import hashlib,json,os,shutil,time
from pathlib import Path
from datetime import datetime,timezone
from tools import deploy_wang_accuracy_dt as deploy
from tools.deploy_sized_wang_hosted_resume import exact_kernel
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest,ApiListKernelsRequest
from kagglesdk.kernels.types.kernels_enums import KernelsListViewType
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
P=Path(__file__).resolve().parent
O=B/'output/filtered_wang_fit_20261118_01'
D=B/'work/K3_gain24_R1_01/yasharkhiabanian/t11-gain24-7f6d2b8da15b/deployment.json'

def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def put(p,v):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,indent=2);f.write('\n')
    return pin(p)
def save(p,v):
    tmp=Path(str(p)+'.pending');tmp.write_text(json.dumps(v,indent=2)+'\n',encoding='utf8');os.replace(tmp,p)

def absence(client,job):
    q=ApiGetKernelRequest();q.user_name,q.kernel_slug=job['kernel_slug'].split('/')
    try:client.kernels.kernels_api_client.get_kernel(q)
    except Exception as error:
        code=deploy.kaggle.http_code(error)
        if code==404:return dict(method='Authenticated exact GetKernel404')
        if code!=403:raise
        query=ApiListKernelsRequest();query.group=KernelsListViewType.PROFILE;query.user=job['account']
        query.language=query.kernel_type=query.output_type='all';query.page_size=100;query.page=1
        signatures=set();tokens=set();pages=0;count=0
        while True:
            response=client.kernels.kernels_api_client.list_kernels(query);items=list(response.kernels or []);pages+=1
            refs=[x.ref.strip('/').removeprefix('code/') for x in items];count+=len(refs)
            assert all(ref.startswith(job['account']+'/') for ref in refs)
            assert job['kernel_slug'] not in refs,'Existing exact new ref requires reconciliation'
            signature=tuple(refs);assert not signature or signature not in signatures
            signatures.add(signature);token=response.next_page_token
            if token:assert token not in tokens;tokens.add(token);query.page_token=token
            elif len(items)==100:query.page+=1
            else:break
            assert pages<20
        return dict(method='Authenticated complete owner listing; next-token and legacy pages honored',pages=pages,notebooks=count)
    else:raise RuntimeError('Do not overwrite/resubmit existing new notebook')

def main():
    out=O/'K3_gain24_dispatch_01';out.mkdir(exist_ok=False)
    statepath=out/'runtime.json'
    state=dict(schema='registered_K3_gain24_dispatch_v1',pid=os.getpid(),source=pin(__file__),started_at=datetime.now(timezone.utc).isoformat(),
        status='validating_local_packet_then_waiting_for_real_API_cooldown',deployment=pin(D),submissions=0,accepted=False)
    save(statepath,state)
    try:
        with deploy.kaggle.state_lock(out/'dispatch'):
            doc=read(D);job=doc['job'];assert doc['status']=='prepared_local' and 'submission' not in doc
            assert job['account']==job['profile']=='yasharkhiabanian' and job['credential_store']=='os_keychain'
            authpath=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart/research/K3_TAU24_SHARED_GAIN_PROPOSAL_20261119.json');auth=read(authpath)
            assert pin(authpath)['sha256']=='de1d80ce1923d6ce7ab4b731ee26cb14318780d86c7234e516a24da595f6bba1' and auth['preferred_owner']=='yasharkhiabanian'
            reviewpath=B/'output/filtered_wang_fit_20261118_01_independent/K3_gain24_packet_review_01.json'
            review=read(reviewpath);assert review['status']=='passed_local_packet_only' and review['deployment']==pin(D)
            assert not (D.parent/'submission_intents'/(job['job']+'.json')).exists(),'A prior intent must be reconciled'
            metadata,_,fingerprint=deploy.kaggle.prepare_job(job)
            assert metadata['is_private'] and metadata['enable_gpu'] and metadata['machine_shape']=='NvidiaTeslaT4' and fingerprint==doc['source_fingerprint']
            prep=read(D.with_name('local_preparation.json'));required=prep['required_total_storage_bytes']
            assert shutil.disk_usage(D.parent).free>=required
            state.update(status='fresh_private_source_readback_and_quota',authorization=pin(authpath),packet_review=pin(reviewpath));save(statepath,state)
            print(json.dumps(dict(stage=state['status'],pid=os.getpid(),ref=job['kernel_slug'])),flush=True)
            remote=deploy.remote_preflight(doc)
            assert remote['private_inputs']['remote']['dataset']==job['account']+'/t11-wang-v50-ea1d9ea97b32'
            assert remote['gpu_seconds_remaining']>=7000
            with deploy.kaggle.account_client(job,timeout=(10,30)) as client:
                absent=absence(client,job)
                quota=client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
                assert quota and quota.total_time_allowed is not None and quota.time_used is not None and quota.time_reserved is not None
                remaining=(quota.total_time_allowed-quota.time_used).total_seconds();reserved=quota.time_reserved.total_seconds()
                assert remaining-reserved>=7000,'Insufficient unreserved real allowance'
            admission=dict(schema='K3_gain24_exact_private_live_admission_v1',checked_at=datetime.now(timezone.utc).isoformat(),deployment=pin(D),
                source_readback_and_quota=remote,exact_ref_absent=absent,remaining_seconds=remaining,reserved_seconds=reserved,account_quote_seconds=7000,
                quote_is_not_device_charge_or_scientific_budget=True,required_storage_bytes=required,free_bytes=shutil.disk_usage(D.parent).free,
                registered_new_strength_intervention=pin(authpath),no_active_or_ambiguous_same_request=True,
                previous_tau20_tau24_job_COMPLETE_and_preserved=True,reference_replays_not_extra_repetitions=True,accepted=False)
            admissionpin=put(D.with_name('fresh_gain24_admission_01.json'),admission)
            assert (datetime.now(timezone.utc)-datetime.fromisoformat(admission['checked_at'])).total_seconds()<900
            put(D.with_name('prepared_deployment_before_submission_01.json'),doc)
            state.update(status='submitting_once_with_existing_intent_guards',fresh_admission=admissionpin);save(statepath,state)
            result=deploy.submit(D)
            assert result['status']=='exact_private_v1' and result['submission']['version_number']==1
            state.update(status='submitted_v1_verifying_official_source',submissions=1,submitted_deployment=pin(D));save(statepath,state)
            with deploy.kaggle.account_client(result['job'],timeout=(10,30)) as client:
                server,official_fp=exact_kernel(client,job['kernel_slug'],1)
                assert official_fp==result['source_fingerprint'] and server.enable_gpu and server.enable_tpu is False and server.is_private and server.machine_shape=='NvidiaTeslaT4'
            attest=dict(schema='exact_private_timing_native_start_attestation_v1',checked_at=datetime.now(timezone.utc).isoformat(),ref=job['kernel_slug'],
                version_number=1,source_fingerprint=official_fp,is_private=True,enable_gpu=True,enable_tpu=False,machine_shape='NvidiaTeslaT4',task_status=result['submission']['status'],
                runtime_GPU_controls_and_DATA_pending=True,independent_packet_review=pin(reviewpath),fresh_account_admission=admissionpin,
                submitted_deployment=pin(D),registered_strength_proposal=pin(authpath),reference_replays_not_extra_repetitions=True,accepted=False)
            proof=put(D.with_name('official_start_attestation.json'),attest)
            state.update(status='exact_private_v1_submitted_ready_for_unique_backup_controller',attestation=proof,finished_at=datetime.now(timezone.utc).isoformat());save(statepath,state)
            print(json.dumps(dict(ref=job['kernel_slug'],version=1,status=result['submission']['status'],attestation=proof,submissions=1)),flush=True)
    except BaseException as error:
        intent=D.parent/'submission_intents'/(read(D)['job']['job']+'.json')
        info=deploy.kaggle.error_info(error)
        response=getattr(error,'response',None)
        if response is not None:
            from urllib.parse import urlsplit
            info['endpoint_path_without_query']=urlsplit(response.url).path
        state.update(status='failure_preserved_requires_reconciliation' if intent.exists() else 'read_only_admission_failure_no_submission',error=info,
            intent_exists=intent.exists(),current_deployment=pin(D),automatic_resubmission=False,finished_at=datetime.now(timezone.utc).isoformat())
        save(statepath,state)
        print(json.dumps(dict(status=state['status'],error=info,automatic_resubmission=False)),flush=True)
        raise
if __name__=='__main__':main()
