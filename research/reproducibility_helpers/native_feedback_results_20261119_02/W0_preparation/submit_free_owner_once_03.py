"""Use the verified free owner after two confirmed no-submission admissions."""
import json
from pathlib import Path
from datetime import datetime,timezone
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelsRequest
from kagglesdk.kernels.types.kernels_enums import KernelsListViewType
P=Path(__file__).resolve().parent
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
OWNER='mehrdaddolatabadi'

def exact_owner_absence(client,job):
    observations=[]
    for text,required in [('w0-intrinsic-766c46f2a75a',OWNER+'/w0-intrinsic-766c46f2a75a'),(job['job'],None)]:
        q=ApiListKernelsRequest();q.group=KernelsListViewType.PROFILE;q.user=job['account'];q.search=text
        q.kernel_type=q.language=q.output_type='all';q.page=1;q.page_size=100
        result=client.kernels.kernels_api_client.list_kernels(q)
        refs=[x.ref.strip('/').removeprefix('code/') for x in result.kernels or []]
        assert len(refs)<100 and not result.next_page_token and all(x.startswith(job['account']+'/') for x in refs)
        if required:assert refs==[required],'Private positive control failed'
        else:assert refs==[],'Existing new ref requires reconciliation'
        observations.append(dict(search=text,refs=refs,pages=1,exhaustive=True))
    return dict(method='Authenticated exact-owner search with known-private positive control',observations=observations,
                checked_at=datetime.now(timezone.utc).isoformat())

def main():
    for n in ('01','02'):
        old=json.loads((B/('output/filtered_wang_fit_20261118_01/W0_native_feedback_dispatch_'+n)/'runtime.json').read_bytes())
        assert old['submissions']==0 and old['intent_exists'] is False
    source=(P/'submit_feedback_once_01.py').read_text()
    changes={
      'work/W0_native_feedback_R1_01/aahm18766/w0-feedback-add72823f69a/deployment.json':
        'work/W0_native_feedback_R1_owner03/mehrdaddolatabadi/w0-feedback-29c00ce7f5d8/deployment.json',
      "output=O/'W0_native_feedback_dispatch_01'":"output=O/'W0_native_feedback_dispatch_03'",
      "job['account']==job['profile']=='aahm18766'":"job['account']==job['profile']=='mehrdaddolatabadi'",
      'W0_native_feedback_packet_review_01/report.json':'W0_native_feedback_new_owner_packet_review_02/report.json',
      '039d9216add46174ca22d4c718132136f40a4c9dcd0077bc0cd7bd1f62afde6e':'39ab11b3e1ba60b74ef496e4a717ae4fba0318a5d7bc63a768272ec8379ff9ac',
      'native_study_registration_02.json':'native_study_registration_03.json',
      'absence=helper.absence(client,job)':'absence=exact_owner_absence(client,job)',
    }
    for old,new in changes.items():
        assert source.count(old)==1,old;source=source.replace(old,new)
    scope=dict(globals(),__name__='_free_owner_once_dispatch',__file__=__file__)
    exec(compile(source,__file__+':verified_owner_route_only','exec'),scope);scope['main']()
if __name__=='__main__':main()
