"""User-requested read-only readiness test. No submission or Goal resumption."""
import hashlib, importlib.util, json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from tools import kaggle_parallel_vision as k
from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
P=Path(__file__).resolve().parent
O=B/'output/filtered_wang_fit_20261118_01'
D=B/'work/K3_half_tau24_R1_YPK_01/yasharkhiabanian/t11-half-time-ef1c944f2507/deployment.json'

def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))

def main():
    out=O/'YPK_after_pause_readiness_01.json';assert not out.exists()
    doc=json.loads(D.read_bytes());job=doc['job']
    assert job['account']==job['profile']=='yasharkhiabanian' and job['credential_store']=='os_keychain'
    result=dict(schema='read_only_YPK_readiness_after_pause_v1',started_at=datetime.now(timezone.utc).isoformat(),
        source=pin(__file__),deployment=pin(D),account=job['account'],stage='isolated_authentication',
        no_remote_writes=True,submissions=0,goal_resumed=False,GPU_execution_proven=False,accepted=False)
    try:
        with k.account_client(job,timeout=(10,25)) as client:
            result['authenticated_expected_owner']=True
            result['stage']='official_GPU_quota'
            q=client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
            assert q and q.total_time_allowed is not None and q.time_used is not None and q.time_reserved is not None
            remaining=(q.total_time_allowed-q.time_used).total_seconds();reserved=q.time_reserved.total_seconds()
            result['quota']=dict(remaining_seconds=remaining,reserved_seconds=reserved,unreserved_seconds=remaining-reserved,
                account_allowance_sufficient_for_existing_7000s_quote=remaining-reserved>=7000)
            result['stage']='existing_private_input_metadata'
            request=ApiGetDatasetRequest();request.owner_slug=job['account'];request.dataset_slug='t11-wang-v50-ea1d9ea97b32'
            dataset=client.datasets.dataset_api_client.get_dataset(request)
            assert dataset.is_private and dataset.current_version_number==1
            result['existing_source']=dict(ref=job['account']+'/'+request.dataset_slug,version=1,is_private=True,
                fresh_full_byte_readback=False)
            result['stage']='exact_prepared_ref_absence'
            path=P/'submit_YPK_hedge_once_01.py'
            assert pin(path)['sha256']=='c4a0b0b3183d806b91b571072853f970a4c91f305be8d025ccf6dce9b98acb5d'
            spec=importlib.util.spec_from_file_location('_read_only_exact_ref_absence',path)
            helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
            result['prepared_ref_absence']=helper.absence(client,job)
        result.update(status='API_ready_read_only_checks_passed',stage='complete',
            actual_submission_and_worker_start_not_tested=True)
    except Exception as error:
        info=k.error_info(error);response=getattr(error,'response',None)
        if response is not None:info['endpoint_path_without_query']=urlsplit(response.url).path
        result.update(status='read_only_readiness_failed',error=info)
    result['checked_at']=datetime.now(timezone.utc).isoformat()
    with out.open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(report=pin(out),**{key:result[key] for key in ('status','stage','quota','error','submissions','goal_resumed') if key in result})),flush=True)
    return 0 if result['status']=='API_ready_read_only_checks_passed' else 1
if __name__=='__main__':raise SystemExit(main())
