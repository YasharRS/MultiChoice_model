"""Cause-verified corrective execution on the owner with proven actual two-T4 use."""
import json
from pathlib import Path
from datetime import datetime,timezone
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelsRequest
from kagglesdk.kernels.types.kernels_enums import KernelsListViewType
P=Path(__file__).resolve().parent
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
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

def main():
    failure=json.loads((B/'output/filtered_wang_fit_20261118_01/W0_native_feedback_failed_owner_review_01/report.json').read_bytes())
    assert failure['actual_terminal_status']=='ERROR' and failure['fresh_native_DATA_paths']==0
    assert failure['all_available_published_logs_preserved'] is True
    source=(P/'submit_feedback_once_01.py').read_text()
    changes={
      'work/W0_native_feedback_R1_01/aahm18766/w0-feedback-add72823f69a/deployment.json':
        'work/W0_native_feedback_R1_owner04/yasharkhiabanian/w0-feedback-49a5b95f7961/deployment.json',
      "output=O/'W0_native_feedback_dispatch_01'":"output=O/'W0_native_feedback_dispatch_04'",
      "job['account']==job['profile']=='aahm18766'":"job['account']==job['profile']=='yasharkhiabanian'",
      'W0_native_feedback_packet_review_01/report.json':'W0_native_feedback_YPK_packet_review_03/report.json',
      '039d9216add46174ca22d4c718132136f40a4c9dcd0077bc0cd7bd1f62afde6e':'53597e35b84f8ce81e73a525adcb27d36975ae5325a753fc47ca259850dfaa14',
      'native_study_registration_02.json':'native_study_registration_04.json',
      'absence=helper.absence(client,job)':'absence=exact_owner_absence(client,job)',
    }
    for old,new in changes.items():assert source.count(old)==1,old;source=source.replace(old,new)
    scope=dict(globals(),__name__='_runtime_verified_corrective_once_dispatch',__file__=__file__)
    exec(compile(source,__file__+':cause_verified_owner_migration_only','exec'),scope);scope['main']()
if __name__=='__main__':main()
