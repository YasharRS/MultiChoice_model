"""Complete the source-absence check; do not infer idle from optional list fields."""
import hashlib,json
from pathlib import Path
from datetime import datetime,timezone
from tools import kaggle_parallel_vision as kaggle
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest,ApiListKernelsRequest
from kagglesdk.kernels.types.kernels_enums import KernelsListViewType,KernelsListSortType
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
D=B/'work/K3_half_tau24_R1_01/arminarabi/t11-half-time-3506f7696cec/deployment.json'
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def get(client,ref):
    request=ApiGetKernelRequest();request.user_name,request.kernel_slug=ref.split('/')
    return client.kernels.kernels_api_client.get_kernel(request)
def main():
    dest=D.with_name('fresh_account_admission_03.json');assert not dest.exists();doc=read(D);job=doc['job']
    previous=D.with_name('fresh_account_admission_01.json');old=read(previous)
    assert (datetime.now(timezone.utc)-datetime.fromisoformat(old['checked_at'])).total_seconds()<900
    assert old['real_quota_passed'] and old['remote_private_readback_and_quota']['gpu_seconds_remaining']>=7000
    states=[];absence=None
    with kaggle.account_client(job,timeout=(10,30)) as client:
        # This already private owned notebook authenticates owner access.
        prior='arminarabi/t11-half-r3-d94875f42809';owned=get(client,prior).metadata
        assert owned.is_private and owned.ref.strip('/').removeprefix('code/')==prior
        try:get(client,job['kernel_slug'])
        except Exception as e:
            code=kaggle.http_code(e)
            if code==404:absence='exact authenticated GetKernel404'
            elif code==403:
                # Avoid the demonstrated503 search call; paginate the ordinary owner listing.
                q=ApiListKernelsRequest();q.group=KernelsListViewType.PROFILE;q.user=job['account']
                q.language=q.kernel_type=q.output_type='all';q.page_size=100;q.page=1;tokens=set();page_signatures=set()
                while True:
                    reply=client.kernels.kernels_api_client.list_kernels(q);items=list(reply.kernels or [])
                    refs_here=[x.ref.strip('/').removeprefix('code/') for x in items]
                    assert all(x.startswith('arminarabi/') and x!=job['kernel_slug'] for x in refs_here)
                    signature=tuple(refs_here);assert not signature or signature not in page_signatures,'Repeated legacy owner page'
                    page_signatures.add(signature)
                    token=reply.next_page_token
                    if token:
                        assert token not in tokens;tokens.add(token);q.page_token=token
                    elif len(items)==100:q.page+=1
                    else:break
                    assert q.page<=20,'Bounded owner enumeration; preserve partial listing if exceeded'
                absence='authenticated complete owner listing, honoring both nexttoken and legacy page;403alone not treated as absence'
            else:raise
        else:raise RuntimeError('Exact new notebook already exists; reconcile before submitting')
        q=ApiListKernelsRequest();q.group=KernelsListViewType.PROFILE;q.user=job['account'];q.sort_by=KernelsListSortType.DATE_RUN
        q.language=q.kernel_type=q.output_type='all';q.page_size=6;q.page=1
        recent=client.kernels.kernels_api_client.list_kernels(q)
        refs=list(dict.fromkeys([prior]+[x.ref.strip('/').removeprefix('code/') for x in recent.kernels or []]))
        for ref in refs:
            assert ref.startswith('arminarabi/');metadata=owned if ref==prior else get(client,ref).metadata
            version=metadata.current_version_number
            if version<1:
                states.append(dict(ref=ref,version=version,state='no_saved_version_available',enable_gpu=metadata.enable_gpu));continue
            status=kaggle.status_request(client,{**job,'kernel_slug':ref},version)
            states.append(dict(ref=ref,version=version,state=status['status'],enable_gpu=metadata.enable_gpu,checked_at=status['checked_at']))
    assert states[0]['state']=='COMPLETE'
    active=[x for x in states if x['state'] not in kaggle.TERMINAL and x['state']!='no_saved_version_available']
    assert sum(bool(x['enable_gpu']) for x in active)<2
    result=dict(schema='fixed_half_timing_exact_ref_recent_sessions_admission_v2',checked_at=datetime.now(timezone.utc).isoformat(),deployment=pin(D),
        previous_readback_quota=pin(previous),previous_empty_list_version_fields_not_used_as_idle_proof=True,
        exact_ref_absence=absence,recent_session_states=states,observed_active=active,
        occupancy_scope='Known finished project reference plus six latest-run saved notebooks; bounded recent snapshot, not proof of full account or interactive-session idleness. Server submission enforces actual concurrency limits.',
        remote_submissions=0,unrelated_jobs_stopped=0,accepted=False)
    with dest.open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(admission=pin(dest),recent_sessions=states)))
if __name__=='__main__':main()
