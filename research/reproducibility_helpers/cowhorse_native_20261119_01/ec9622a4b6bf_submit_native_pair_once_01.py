"""Admit and submit one independently reviewed Cow-Horse pair exactly once."""
from datetime import datetime, timezone
import hashlib, json, os, shutil
from pathlib import Path
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelsRequest
from kagglesdk.kernels.types.kernels_enums import KernelsListViewType
from tools import deploy_wang_accuracy_dt as deploy
from tools.deploy_sized_wang_hosted_resume import exact_kernel

B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01'
P=Path(__file__).resolve().parent
D=B/'work/K3_CowHorse_feature_R1_03/yasharkhiabanian/t11-cowhorsefeat-a84be87b8581/deployment.json'
OWNER='yasharkhiabanian'

def read(path):return json.loads(Path(path).read_bytes())
def pin(path):
    path=Path(path).resolve();raw=path.read_bytes()
    return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def put(path,value):
    with Path(path).open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
    return pin(path)
def save(path,value):
    temporary=Path(str(path)+'.pending')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8');os.replace(temporary,path)

def exact_owner_absence(client,job):
    rows=[]
    for text,required in [('t11-globalgain-0ae1e35a2d17',OWNER+'/t11-globalgain-0ae1e35a2d17'),(job['job'],None)]:
        query=ApiListKernelsRequest();query.group=KernelsListViewType.PROFILE
        query.user=job['account'];query.search=text
        query.kernel_type=query.language=query.output_type='all';query.page=1;query.page_size=100
        response=client.kernels.kernels_api_client.list_kernels(query)
        refs=[x.ref.strip('/').removeprefix('code/') for x in response.kernels or []]
        assert len(refs)<100 and not response.next_page_token and all(x.startswith(job['account']+'/') for x in refs)
        if required:assert refs==[required],'Private runtime-verified positive control was not returned'
        else:assert not refs,'An exact existing ref requires reconciliation before submission'
        rows.append(dict(search=text,refs=refs,exhaustive=True,pages=1))
    return dict(method='Authenticated exact-owner search with a private GPU-success positive control',
                observations=rows,checked_at=datetime.now(timezone.utc).isoformat())

def main():
    output=O/'K3_CowHorse_feature_dispatch_01';output.mkdir(exist_ok=False)
    statepath=output/'runtime.json'
    state=dict(schema='one_distinct_K3_CowHorse_pair_dispatch_v1',pid=os.getpid(),
        started_at=datetime.now(timezone.utc).isoformat(),source=pin(__file__),deployment=pin(D),
        status='validating_frozen_packet_before_fresh_remote_admission',submissions=0,accepted=False)
    save(statepath,state)
    try:
        with deploy.kaggle.state_lock(output/'dispatch'):
            doc=read(D);job=doc['job']
            assert doc['status']=='prepared_local' and 'submission' not in doc and doc['parents']==[]
            assert job['account']==job['profile']==OWNER and job['expected_version_number']==1
            assert not (D.parent/'submission_intents'/(job['job']+'.json')).exists()
            packet_path=O/'K3_CowHorse_feature_native_packet_review_01/report.json';packet=read(packet_path)
            assert pin(packet_path)['sha256']=='dd5db694fe5793079751e83b5c5decdc2fbfdfd2c9d09079c5e907bccd48aed0'
            assert packet['status']=='passed_local_packet_only'
            assert set(packet['deployment'])=={'path','sha256'}
            assert all(pin(D)[key]==value for key,value in packet['deployment'].items())
            assert doc['request']['correction_proposal_sha256']==pin(P/'native_study_01.json')['sha256']
            assert doc['request']['global_sensory_gain_by_role']==dict(reference=1.,candidate=1.)
            proofpath=P/'uploaded_physics_parameter_guard_equivalence_01.json';proof=read(proofpath)
            assert proof['status']=='passed' and proof['original_parameter_admission_and_numeric_simulation_bytes_unchanged']
            assert all(x['other_source_bytes_identical'] and x['only_declared_import_boundary_changed'] for x in proof['checks'].values())
            for receipt in read(P/'native_source_bindings_03.json')['sources']:
                assert pin(receipt['path'])['sha256']==receipt['sha256'],'A bound source changed'
            metadata,_,fingerprint=deploy.kaggle.prepare_job(job)
            assert metadata['is_private'] and metadata['enable_gpu'] and metadata['machine_shape']=='NvidiaTeslaT4'
            assert fingerprint==doc['source_fingerprint']
            preparation=read(D.with_name('local_preparation.json'))
            required=preparation['future_execution_output_forecast_bytes']+256*2**20+512*2**20
            assert shutil.disk_usage(D.parent).free>=required
            state.update(status='fresh_private_source_and_quota_check');save(statepath,state)
            print(json.dumps(dict(stage=state['status'],ref=job['kernel_slug'])),flush=True)
            remote=deploy.remote_preflight(doc)
            with deploy.kaggle.account_client(job,timeout=(10,30)) as client:
                absence=exact_owner_absence(client,job)
                quota=client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
                assert quota and all(x is not None for x in (quota.total_time_allowed,quota.time_used,quota.time_reserved))
                remaining=(quota.total_time_allowed-quota.time_used-quota.time_reserved).total_seconds()
                assert remaining>=7000,'Actual unreserved GPU allowance cannot cover the operational quote'
                quota_receipt=dict(total_seconds=quota.total_time_allowed.total_seconds(),used_seconds=quota.time_used.total_seconds(),
                                   reserved_seconds=quota.time_reserved.total_seconds(),unreserved_seconds=remaining)
            admission=put(D.with_name('fresh_feedback_admission_01.json'),dict(
                schema='K3_CowHorse_pair_fresh_live_admission_v1',checked_at=datetime.now(timezone.utc).isoformat(),
                deployment=pin(D),packet_review=pin(packet_path),source_readback=remote,exact_ref_absent=absence,
                quota=quota_receipt,account_quote_seconds=7000,quote_not_device_charge_or_scientific_budget=True,
                required_storage_bytes=required,free_bytes=shutil.disk_usage(D.parent).free,
                two_explicitly_different_human_supervised_heads=True,no_duplicate_measured_or_pending_request=True,accepted=False))
            put(D.with_name('prepared_deployment_before_submission_01.json'),doc)
            state.update(status='submitting_exact_new_pair_once',admission=admission);save(statepath,state)
            result=deploy.submit(D)
            assert result['status']=='exact_private_v1' and result['submission']['version_number']==1
            state.update(status='submitted_checking_official_exact_source',submissions=1,submitted_deployment=pin(D));save(statepath,state)
            with deploy.kaggle.account_client(result['job'],timeout=(10,30)) as client:
                server,server_fp=exact_kernel(client,job['kernel_slug'],1)
                assert server_fp==result['source_fingerprint'] and server.is_private and server.enable_gpu and server.enable_tpu is False
                assert server.machine_shape=='NvidiaTeslaT4'
            attestation=put(D.with_name('official_start_attestation.json'),dict(
                schema='exact_private_K3_CowHorse_pair_start_attestation_v1',checked_at=datetime.now(timezone.utc).isoformat(),
                ref=job['kernel_slug'],version_number=1,source_fingerprint=server_fp,is_private=True,
                enable_gpu=True,enable_tpu=False,machine_shape='NvidiaTeslaT4',task_status=result['submission']['status'],
                actual_runtime_GPU_and_native_DATA_still_pending=True,submitted_deployment=pin(D),
                packet_review=pin(packet_path),fresh_admission=admission,accepted=False))
            state.update(status='exact_private_v1_submitted_ready_for_unique_observer',attestation=attestation,
                finished_at=datetime.now(timezone.utc).isoformat());save(statepath,state)
            print(json.dumps(dict(ref=job['kernel_slug'],version=1,status=result['submission']['status'],submissions=1,attestation=attestation)),flush=True)
    except BaseException as error:
        doc=read(D);intent=D.parent/'submission_intents'/(doc['job']['job']+'.json')
        state.update(status='failure_requires_submission_reconciliation' if intent.exists() else 'read_only_admission_failure_no_submission',
            error=deploy.kaggle.error_info(error),intent_exists=intent.exists(),automatic_resubmission=False,
            finished_at=datetime.now(timezone.utc).isoformat());save(statepath,state)
        print(json.dumps(dict(status=state['status'],error=state['error'],automatic_resubmission=False)),flush=True)
        raise
if __name__=='__main__':main()
