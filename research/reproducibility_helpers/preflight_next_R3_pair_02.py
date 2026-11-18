"""Read-only isolated-account and joint-storage preflight for one concrete packet."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone

APPROVED=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_approved_c119e37')
sys.path.insert(0, str(APPROVED))
from tools import deploy_wang_accuracy_dt as deploy
from tools.deploy_sized_wang_hosted_resume import exact_kernel
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelsRequest
from kagglesdk.kernels.types.kernels_enums import KernelsListViewType

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def pin(path):
    path=Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

p=argparse.ArgumentParser()
p.add_argument('--deployment',type=Path,required=True)
p.add_argument('--other-deployment',type=Path,required=True)
p.add_argument('--quote',type=float,required=True)
p.add_argument('--quote-basis',required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
assert not a.output.exists() and a.quote>0
doc, other=read(a.deployment),read(a.other_deployment)
assert doc['status']=='prepared_local' and not doc.get('submission')
assert not (a.deployment.parent/'submission_intents'/f"{doc['job']['job']}.json").exists()
local=[read(path.parent/'local_preparation.json') for path in (a.deployment,a.other_deployment)]
forecast=sum(item['future_execution_output_forecast_bytes'] for item in local)
free=shutil.disk_usage(a.deployment.parent).free
assert free>=forecast+512*2**20+10*2**20, 'Joint full output forecasts plus reserve/log allowance do not fit'
result=dict(schema='next_paired_R3_exact_operational_preflight_v1', checked_at=datetime.now(timezone.utc).isoformat(),
    deployment=pin(a.deployment), other_deployment=pin(a.other_deployment), source=pin(__file__),
    mode='read_only_no_submission', native_submissions=0, accepted=False,
    disk=dict(free_bytes=free, joint_output_forecast_bytes=forecast, save_reserve_bytes=512*2**20,
              additional_log_allowance_bytes=10*2**20, passes=True))
result['private_inputs']=deploy.remote_preflight(doc)
parents=[]
recent=[]
unaddressable=[]
with deploy.kaggle.account_client(doc['job'],timeout=(12,30)) as client:
    assert deploy.kaggle.get_existing(client,doc['job']) is None, 'Prepared exact ref already exists; reconcile before submitting'
    expected={}
    for item in local[0]['cache_parent_ancestry']:
        value=read(item['deployment']['path'])
        assert pin(item['deployment']['path'])['sha256']==item['deployment']['sha256']
        expected[value['job']['kernel_slug']]=value['source_fingerprint']
    for item in doc['parents']:
        metadata,fp=exact_kernel(client,item['ref'],item['version'])
        job=dict(doc['job'],kernel_slug=item['ref'])
        state=deploy.kaggle.status_request(client,job,item['version'])
        assert metadata.is_private is True and fp==expected[item['ref']] and state['status']=='COMPLETE'
        parents.append(dict(ref=item['ref'],version=item['version'],is_private=True,source_fingerprint=fp,status=state['status']))
    request=ApiListKernelsRequest()
    request.group,request.user=KernelsListViewType.PROFILE,doc['job']['account']
    request.language,request.kernel_type,request.output_type='all','all','all'
    request.page_size=25
    response=client.kernels.kernels_api_client.list_kernels(request)
    listed=list(response.kernels or [])
    assert set(expected)<=set(item.ref.strip('/').removeprefix('code/') for item in listed), 'Recent owner listing omitted known private parent positive controls'
    for item in listed:
        ref=item.ref.strip('/').removeprefix('code/')
        if not ref:
            unaddressable.append(dict(ref=ref, reason='Official PROFILE row has no addressable kernel ref; status is unknown and was not inferred'))
            continue
        assert ref.split('/')[0].lower()==doc['job']['account'].lower()
        job=dict(doc['job'],kernel_slug=ref)
        version=getattr(item,'current_version_number',None) or getattr(item,'version_number',None)
        if not version:
            existing=deploy.kaggle.get_existing(client,job)
            assert existing is not None
            version=existing.metadata.current_version_number
        state=deploy.kaggle.status_request(client,job,int(version))
        recent.append(dict(ref=ref,version=int(version),status=state['status'],checked_at=state['checked_at']))
        assert state['status'] not in ('RUNNING','QUEUED','PENDING'), 'Another recent exact owned run is active; reserve its quota or use another account'
remaining=result['private_inputs']['gpu_seconds_remaining']
assert remaining>=a.quote, 'Measured conservative wall quote exceeds actual remaining quota'
result.update(parents=parents,recent_owned_exact_runs=recent,recent_listing_scope='First25 owner PROFILE entries, with both known exact private parent positive controls required',
    unaddressable_profile_entries=unaddressable, occupancy_scope='Every addressable listed owned run is terminal. Blank-ref entries remain unknown; this is not an all-account absence proof.',
    quota=dict(account=doc['job']['account'],remaining_seconds=remaining,reserved_seconds=0.),
    wall_quote=dict(conservative_project_wall_s=a.quote,basis=a.quote_basis,actual_billed_cost=None),
    checked_at=datetime.now(timezone.utc).isoformat(),passes=True)
a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
print(json.dumps(dict(output=str(a.output),account=doc['job']['account'],remaining_seconds=remaining,quote_s=a.quote,joint_forecast_bytes=forecast,passes=True)))
