"""Read quota and an existing private K3 source on two authorized alternatives."""
import json
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
from tools import kaggle_parallel_vision as k
from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
def one(owner):
    result=dict(account=owner,profile=owner,checked_at=datetime.now(timezone.utc).isoformat())
    try:
        with k.account_client(dict(account=owner,profile=owner),timeout=(10,25)) as c:
            q=c.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
            result['remaining_seconds']=(q.total_time_allowed-q.time_used).total_seconds() if q and q.total_time_allowed is not None and q.time_used is not None else None
            r=ApiGetDatasetRequest();r.owner_slug=owner;r.dataset_slug='t11-wang-v50-ea1d9ea97b32'
            try:
                info=c.datasets.dataset_api_client.get_dataset(r)
                result['existing_private_source']=dict(ref=owner+'/'+r.dataset_slug,version=info.current_version_number,is_private=info.is_private)
            except Exception as error:result['existing_private_source_status']=dict(code=k.http_code(error),message=k.safe_message(str(error)))
        result['status']='quota_checked'
    except Exception as error:result.update(status='unavailable',error=k.safe_message(str(error)))
    return result
def main():
    with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(one,('hmohammadi03','aahm18766')))
    value=dict(schema='requested_timing_reroute_alternative_readiness_v1',checked_at=datetime.now(timezone.utc).isoformat(),accounts=results,
        current_queued_ref='arminarabi/t11-half-time-3506f7696cec',migration_waits_for_authoritative_previous_terminal_state=True,remote_submissions=0,accepted=False)
    p=B/'work/K3_half_timing_native_preparation_01/alternate_account_readiness_01.json'
    with p.open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2);f.write('\n')
    print(json.dumps(value))
if __name__=='__main__':main()
