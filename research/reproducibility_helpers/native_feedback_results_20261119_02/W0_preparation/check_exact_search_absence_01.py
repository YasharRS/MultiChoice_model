"""Validate private-owner search before using it as exact-ref absence evidence."""
import json
from pathlib import Path
from tools import deploy_wang_accuracy_dt as deploy
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelsRequest
from kagglesdk.kernels.types.kernels_enums import KernelsListViewType
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
D=B/'work/W0_native_feedback_R1_01/aahm18766/w0-feedback-add72823f69a/deployment.json'
doc=json.loads(D.read_bytes());job=doc['job']
assert doc['status']=='prepared_local' and not (D.parent/'submission_intents'/(job['job']+'.json')).exists()
record=dict(schema='validated_exact_owner_search_absence_v1',account=job['account'],submissions=0,queries=[])
with deploy.kaggle.account_client(job,timeout=(10,30)) as client:
    for text,required in [('w0-intrinsic-c358f4261792','aahm18766/w0-intrinsic-c358f4261792'),(job['job'],None)]:
        q=ApiListKernelsRequest();q.group=KernelsListViewType.PROFILE;q.user=job['account'];q.search=text
        q.kernel_type=q.language=q.output_type='all';q.page=1;q.page_size=100
        result=client.kernels.kernels_api_client.list_kernels(q)
        refs=[x.ref.strip('/').removeprefix('code/') for x in result.kernels or []]
        record['queries'].append(dict(search=text,refs=refs,has_next_page_token=bool(result.next_page_token)))
        assert len(refs)<100 and not result.next_page_token
        assert all(x.startswith(job['account']+'/') for x in refs)
        if required:assert refs==[required],refs
        else:assert not refs,refs
p=Path(__file__).with_name('exact_search_absence_01.json')
with p.open('x',encoding='utf8') as f:json.dump(record,f,indent=2);f.write('\n')
print(json.dumps(record))
