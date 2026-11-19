"""Submit one separately reviewed sensory-variance point exactly once."""
from datetime import datetime,timezone
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelsRequest
from kagglesdk.kernels.types.kernels_enums import KernelsListViewType
OWNER='yasharkhiabanian'

def exact_owner_absence(client,job):
    rows=[]
    for text,required in [('t11-gain24-7f6d2b8da15b',OWNER+'/t11-gain24-7f6d2b8da15b'),(job['job'],None)]:
        q=ApiListKernelsRequest();q.group=KernelsListViewType.PROFILE;q.user=job['account'];q.search=text
        q.kernel_type=q.language=q.output_type='all';q.page=1;q.page_size=100
        response=client.kernels.kernels_api_client.list_kernels(q)
        refs=[x.ref.strip('/').removeprefix('code/') for x in response.kernels or []]
        assert len(refs)<100 and not response.next_page_token and all(x.startswith(job['account']+'/') for x in refs)
        if required:assert refs==[required],'Runtime-verified private positive control failed'
        else:assert not refs,'A prior exact ref needs reconciliation'
        rows.append(dict(search=text,refs=refs,exhaustive=True,pages=1))
    return dict(method='Authenticated exact-owner search and private GPU-success positive control',observations=rows,
                checked_at=datetime.now(timezone.utc).isoformat())

"""Submit one independently reviewed, distinct W0 feedback point exactly once."""
from datetime import datetime,timezone
import hashlib,importlib.util,json,os,shutil
from pathlib import Path
from tools import deploy_wang_accuracy_dt as deploy
from tools.deploy_sized_wang_hosted_resume import exact_kernel

B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01'
P=Path(__file__).resolve().parent
D=B/'work/W0_sensory_variance_R1_02/yasharkhiabanian/w0-sensory-var-c9696d31eb2b/deployment.json'

def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def put(p,x):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(x,f,indent=2);f.write('\n')
    return pin(p)
def save(p,x):
    tmp=Path(str(p)+'.pending');tmp.write_text(json.dumps(x,indent=2)+'\n',encoding='utf8');os.replace(tmp,p)

def main():
    output=O/'W0_sensory_variance_dispatch_01';output.mkdir(exist_ok=False)
    statepath=output/'runtime.json'
    state=dict(schema='one_distinct_W0_sensory_variance_dispatch_v1',pid=os.getpid(),started_at=datetime.now(timezone.utc).isoformat(),
        source=pin(__file__),deployment=pin(D),status='validating_local_packet_then_fresh_remote_admission',submissions=0,accepted=False)
    save(statepath,state)
    try:
        with deploy.kaggle.state_lock(output/'dispatch'):
            doc=read(D);job=doc['job']
            assert doc['status']=='prepared_local' and 'submission' not in doc and doc['parents']==[]
            assert job['account']==job['profile']=='yasharkhiabanian'
            assert not (D.parent/'submission_intents'/(job['job']+'.json')).exists()
            packet_path=O/'W0_sensory_variance_packet_review_01/report.json';packet=read(packet_path)
            assert packet['status']=='passed_local_packet_only' and packet['deployment']==pin(D)
            assert pin(packet_path)['sha256']=='356e2fb1f96a797a9406012f86dc951fff03acb571a89093f8132621bb2423e0'
            assert doc['request']['sensory_variance_proposal_review_sha256']=='d1ade59bc40cb4ec47c497e6056dbebd0142b84f387be97c854be88163273a24'
            study=read(P/'native_study_registration_02.json')
            for receipt in study['source_pins']:assert pin(receipt['path'])['sha256']==receipt['sha256']
            # Reuse only the already reviewed authenticated absence function.
            old=R/'research/reproducibility_helpers/K3_gain24_execution_20261119/submit_registered_gain24_once_01.py'
            manifest=read(R/'research/reviews/K3_gain24_execution_20261119/preservation_manifest.json')
            expected=next(x['archived'] for x in manifest['files'] if x['archived']['path']==str(old))
            assert pin(old)['sha256']==expected['sha256']
            spec=importlib.util.spec_from_file_location('_reviewed_exact_ref_absence_only',old)
            helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
            metadata,_,fp=deploy.kaggle.prepare_job(job)
            assert metadata['is_private'] and metadata['enable_gpu'] and metadata['machine_shape']=='NvidiaTeslaT4' and fp==doc['source_fingerprint']
            preparation=read(D.with_name('local_preparation.json'))
            required=preparation['future_execution_output_forecast_bytes']+256*2**20+512*2**20
            assert shutil.disk_usage(D.parent).free>=required
            state.update(status='fresh_private_source_readback_and_real_quota');save(statepath,state)
            print(json.dumps(dict(stage=state['status'],pid=os.getpid(),ref=job['kernel_slug'])),flush=True)
            remote=deploy.remote_preflight(doc)
            with deploy.kaggle.account_client(job,timeout=(10,30)) as client:
                absence=exact_owner_absence(client,job)
                quota=client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
                assert quota and all(x is not None for x in (quota.total_time_allowed,quota.time_used,quota.time_reserved))
                remaining=(quota.total_time_allowed-quota.time_used-quota.time_reserved).total_seconds()
                assert remaining>=7000,'Insufficient unreserved actual account allowance'
            admission=put(D.with_name('fresh_feedback_admission_01.json'),dict(
                schema='W0_sensory_variance_fresh_live_admission_v1',checked_at=datetime.now(timezone.utc).isoformat(),
                deployment=pin(D),packet_review=pin(packet_path),source_readback=remote,exact_ref_absent=absence,
                unreserved_GPU_seconds_remaining=remaining,account_quote_seconds=7000,
                quote_not_device_charge_or_scientific_budget=True,required_storage_bytes=required,
                free_bytes=shutil.disk_usage(D.parent).free,new_sensory_variance_scientific_point=True,
                no_duplicate_measured_or_pending_request=True,accepted=False))
            put(D.with_name('prepared_deployment_before_submission_01.json'),doc)
            state.update(status='submitting_exact_new_point_once',admission=admission);save(statepath,state)
            result=deploy.submit(D)
            assert result['status']=='exact_private_v1' and result['submission']['version_number']==1
            state.update(status='submitted_verifying_official_exact_source',submissions=1,submitted_deployment=pin(D));save(statepath,state)
            with deploy.kaggle.account_client(result['job'],timeout=(10,30)) as client:
                server,server_fp=exact_kernel(client,job['kernel_slug'],1)
                assert server_fp==result['source_fingerprint'] and server.is_private and server.enable_gpu and server.enable_tpu is False
                assert server.machine_shape=='NvidiaTeslaT4'
            attestation=put(D.with_name('official_start_attestation.json'),dict(
                schema='exact_private_W0_sensory_variance_start_attestation_v1',checked_at=datetime.now(timezone.utc).isoformat(),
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
