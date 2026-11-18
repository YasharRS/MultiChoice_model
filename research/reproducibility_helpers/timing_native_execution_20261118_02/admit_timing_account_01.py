"""One fresh owner/quota/private-input check; no remote writes or submissions."""
import hashlib,json,shutil,time
from pathlib import Path
from datetime import datetime,timezone
from tools import kaggle_parallel_vision as kaggle
from tools.deploy_wang_accuracy_dt import remote_preflight
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelsRequest
from kagglesdk.kernels.types.kernels_enums import KernelsListViewType

B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
D=B/'work/K3_half_tau24_R1_01/arminarabi/t11-half-time-3506f7696cec/deployment.json'
O=B/'output/filtered_wang_fit_20261118_01'
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))

def main():
    destination=D.with_name('fresh_account_admission_01.json');assert not destination.exists()
    doc=read(D);job=doc['job'];assert job['account']==job['profile']=='arminarabi' and 'submission' not in doc
    assert read(B/'output/filtered_wang_fit_20261118_01_independent/K3_half_timing_packet_review_01.json')['status']=='passed_local_packet_only'
    # Full same-owner private capsule readback and real account-wide quota.
    remote=remote_preflight(doc);quote=7000.
    assert remote['gpu_seconds_remaining']>=quote,'Actual allowance below the conservative full-session quote'
    entries=[];pages=0;seen=set();states=[]
    with kaggle.account_client(job,timeout=(10,30)) as client:
        request=ApiListKernelsRequest();request.group=KernelsListViewType.PROFILE;request.user=job['account']
        request.language=request.kernel_type=request.output_type='all';request.page_size=100
        while True:
            response=client.kernels.kernels_api_client.list_kernels(request);pages+=1
            for entry in response.kernels or []:
                ref=entry.ref.strip('/').removeprefix('code/');assert ref.startswith('arminarabi/')
                entries.append(dict(ref=ref,version=entry.current_version_number,enable_gpu=entry.enable_gpu,is_private=entry.is_private))
            token=response.next_page_token
            if not token:break
            assert token not in seen;seen.add(token);request.page_token=token
        assert all(entry['ref']!=job['kernel_slug'] for entry in entries),'Do not duplicate a pre-existing notebook'
        for entry in entries:
            if entry['version']<=0:continue
            status=kaggle.status_request(client,{**job,'kernel_slug':entry['ref']},entry['version'])
            states.append(dict(**entry,status=status['status'],checked_at=status['checked_at']))
    active=[x for x in states if x['status'] not in kaggle.TERMINAL]
    GPU_active=[x for x in active if x['enable_gpu']]
    assert len(GPU_active)<2,'Owner already has two active GPU versions; preserve them and wait'
    prep=read(D.with_name('local_preparation.json'));required=prep['required_total_storage_bytes'];free=shutil.disk_usage(D.parent).free
    assert free>=required,'All live outputs plus save reserve must fit before admission'
    value=dict(schema='one_fixed_half_timing_fresh_account_admission_v1',checked_at=datetime.now(timezone.utc).isoformat(),deployment=pin(D),
        remote_private_readback_and_quota=remote,operational_account_quota_quote_seconds=quote,
        quote_scope='Conservative account-session allowance forecast including extra actual-target fixtures, compilation, anchors and fullpairedR1; not a device-second charge or scientific budget.',
        authenticated_owner_listing_complete=True,owner_listing_pages=pages,notebook_count=len(entries),new_exact_ref_absent=True,
        published_version_states=states,other_active_versions=active,other_active_GPU_versions=GPU_active,
        occupancy_scope='Official current saved-version states; interactive unsaved sessions are not established by this endpoint. No unrelated job is stopped.',
        free_bytes=free,required_all_live_outputs_and_reserve_bytes=required,private=True,real_quota_passed=True,
        remote_submissions=0,accepted=False)
    with destination.open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2);f.write('\n')
    print(json.dumps(dict(admission=pin(destination),remaining_seconds=remote['gpu_seconds_remaining'],other_active_GPU_versions=GPU_active,notebook_count=len(entries))))

if __name__=='__main__':main()
