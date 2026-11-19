"""One cause-verified corrective Cow/Dog execution; scientific input values unchanged."""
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
D=B/'work/K3_cowdog24p_R1_01/yasharkhiabanian/t11-cowdog24p-7186ccf48ed9/deployment.json'

def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def put(p,v):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,indent=2);f.write('\n')
    return pin(p)
def save(p,v):
    tmp=Path(str(p)+'.pending');tmp.write_text(json.dumps(v,indent=2)+'\n',encoding='utf8');os.replace(tmp,p)

def absence(client,job):
    observations=[]
    for text,required in [('w0-feedback-49a5b95f7961','yasharkhiabanian/w0-feedback-49a5b95f7961'),(job['job'],None)]:
        query=ApiListKernelsRequest();query.group=KernelsListViewType.PROFILE;query.user=job['account'];query.search=text
        query.language=query.kernel_type=query.output_type='all';query.page_size=100;query.page=1
        response=client.kernels.kernels_api_client.list_kernels(query)
        refs=[x.ref.strip('/').removeprefix('code/') for x in response.kernels or []]
        assert len(refs)<100 and not response.next_page_token and all(ref.startswith(job['account']+'/') for ref in refs)
        if required:assert refs==[required], 'Existing private exact-owner positive control failed'
        else:assert refs==[], 'Prior exact new reference needs reconciliation'
        observations.append(dict(search=text,refs=refs,exhaustive=True))
    return dict(method='Authenticated exact-owner search with private running positive control',observations=observations)

def main():
    cause=read(P/'portable_gain_cause_review_01.json')
    assert cause['status']=='cause_verified' and cause['ULP_difference']==1
    probe=P/'exact_environment_diagnostic_02'
    state=read(probe/'submission_state.json')
    assert state['official_source_verified'] and state['prepared_scientific_deployment']==pin(D)
    inventory=read(probe/'artifact_inventory'/(state['job']['job']+'.json'))
    assert inventory['ref']==state['job']['kernel_slug'] and inventory['version_number']==1 and inventory['session_status']=='COMPLETE' and inventory['backup_complete']
    for item in inventory['files']:
        receipt=pin(item['local_path']);assert receipt['sha256']==item['sha256'] and receipt['bytes']==item['size_bytes']
    records=[item for item in inventory['files'] if item['name']=='wang_fit/contract_diagnostic.json'];assert len(records)==1
    proof=read(records[0]['local_path'])
    assert proof['numpy_version']=='2.1.3' and proof['full_strict_registered_validator_passed'] and all(proof['checks'].values())
    assert proof['gain_differences']==proof['parameter_differences']==[] and proof['new_native_DATA_paths']==0
    assert proof['registered_gain_registry_sha256']==read(D)['request']['registered_gain_registry_sha256']
    failed=read(Path(read(P/'preparation_receipt_01.json')['result']['deployment']['path']))
    actual=read(D)
    assert actual['request']['class_gain_spec_by_role']==failed['request']['class_gain_spec_by_role']
    assert actual['request']['parameters_by_role']==failed['request']['parameters_by_role']
    assert actual['request']['input_identity']==failed['request']['input_identity']
    out=O/'K3_cowdog24p_dispatch_01';out.mkdir(exist_ok=False)
    statepath=out/'runtime.json'
    state=dict(schema='registered_K3_cowdog24p_dispatch_v1',pid=os.getpid(),source=pin(__file__),started_at=datetime.now(timezone.utc).isoformat(),
        status='validating_local_packet_then_waiting_for_real_API_cooldown',deployment=pin(D),submissions=0,accepted=False)
    save(statepath,state)
    try:
        with deploy.kaggle.state_lock(out/'dispatch'):
            doc=read(D);job=doc['job'];assert doc['status']=='prepared_local' and 'submission' not in doc
            assert job['account']==job['profile']=='yasharkhiabanian' and job['credential_store']=='os_keychain'
            authpath=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart/research/K3_COW_DOG_IDENTIFICATION_PROPOSAL_20261119.json');auth=read(authpath)
            assert pin(authpath)['sha256']=='10a3f7ea9d960e37a8b7d21b0996dc182300f01ab76b635d8bd328bd8a8d74e5' and auth['actual_improvement_unknown'] is True and auth['technical_retry'] is False
            reviewpath=B/'output/filtered_wang_fit_20261118_01_independent/K3_cowdog24p_packet_review_02.json'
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
            admission=dict(schema='K3_cowdog24p_exact_private_live_admission_v1',checked_at=datetime.now(timezone.utc).isoformat(),deployment=pin(D),
                source_readback_and_quota=remote,exact_ref_absent=absent,remaining_seconds=remaining,reserved_seconds=reserved,account_quote_seconds=7000,
                quote_is_not_device_charge_or_scientific_budget=True,required_storage_bytes=required,free_bytes=shutil.disk_usage(D.parent).free,
                registered_identification_point=pin(authpath),verified_technical_repair=pin(P/'portable_gain_cause_review_01.json'),actual_Kaggle_validation=pin(records[0]['local_path']),no_active_or_ambiguous_same_request=True,
                previous_tau20_tau24_job_COMPLETE_and_preserved=True,reference_replays_not_extra_repetitions=True,accepted=False)
            admissionpin=put(D.with_name('fresh_cowdog24p_admission_01.json'),admission)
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
