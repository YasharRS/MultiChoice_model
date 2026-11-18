"""Re-use and fully read back an already private source; no data upload."""
import copy,hashlib,json
from pathlib import Path
from datetime import datetime,timezone
from tools import kaggle_parallel_vision as k
from tools.private_artifact_archive import sdk_types
from tools.stage_continuous_wang_inputs import verify_readback
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01'
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def main():
    old=O/'preferred_private_inputs_01/3class.json';route=json.loads(old.read_bytes());plan=copy.deepcopy(route['plan'])
    owner='hmohammadi03';plan.update(account=owner,profile=owner,dataset=owner+'/t11-wang-v50-ea1d9ea97b32')
    assert pin(plan['source']['path'])['sha256']==plan['source']['sha256']=='ea1d9ea97b32b33866ea390dacff4f4c0f91a06eaf71982e968cae21e5836b7d'
    with k.account_client(dict(account=owner,profile=owner),timeout=(10,30)) as client:
        result=verify_readback(client.datasets.dataset_api_client,dict(dataset=plan['dataset'],file=plan['file']),sdk_types())
        q=client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
        remaining=(q.total_time_allowed-q.time_used).total_seconds()
    assert result['readback']==plan['file'] and result['remote']==dict(dataset=plan['dataset'],version=1,is_private=True,pages=1,files=1)
    assert remaining>=7000
    result.update(status='verified_private_v1',plan=plan,checked_at=datetime.now(timezone.utc).isoformat(),
        original_route=pin(old),read_only_reuse_of_preexisting_private_dataset=True,uploads=0,gpu_seconds_remaining=remaining)
    dest=O/'preferred_private_inputs_migration_hmohammadi03_01';dest.mkdir();p=dest/'3class.json'
    with p.open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(route=pin(p),remaining_seconds=remaining,uploads=0)))
if __name__=='__main__':main()
