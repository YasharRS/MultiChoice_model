"""Diagnose the failed read-only owner-list guard, without submission."""
import json
from pathlib import Path
from tools import deploy_wang_accuracy_dt as deploy
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelsRequest
from kagglesdk.kernels.types.kernels_enums import KernelsListViewType
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
D=B/'work/W0_native_feedback_R1_01/aahm18766/w0-feedback-add72823f69a/deployment.json'
doc=json.loads(D.read_bytes());job=doc['job']
assert doc['status']=='prepared_local' and not (D.parent/'submission_intents'/(job['job']+'.json')).exists()
query=ApiListKernelsRequest();query.group=KernelsListViewType.PROFILE;query.user=job['account']
query.kernel_type=query.language=query.output_type='all';query.page=1;query.page_size=100
with deploy.kaggle.account_client(job,timeout=(10,30)) as client:
    response=client.kernels.kernels_api_client.list_kernels(query)
refs=[x.ref for x in response.kernels or []]
record=dict(schema='read_only_owner_listing_failure_diagnosis_v1',account=job['account'],query_user=query.user,
    count=len(refs),has_next_page_token=bool(response.next_page_token),refs=refs,
    enum_members=[name for name in dir(KernelsListViewType) if name.isupper()],submissions=0)
p=Path(__file__).with_name('owner_listing_diagnosis_01.json')
with p.open('x',encoding='utf8') as f:json.dump(record,f,indent=2);f.write('\n')
print(json.dumps(record))
