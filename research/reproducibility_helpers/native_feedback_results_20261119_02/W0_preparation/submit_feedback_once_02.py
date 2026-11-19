"""Repair only authenticated absence checking after a confirmed pre-submit failure."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelsRequest
from kagglesdk.kernels.types.kernels_enums import KernelsListViewType
P=Path(__file__).resolve().parent
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')

def exact_owner_absence(client,job):
    observations=[]
    for text,required in [('w0-intrinsic-c358f4261792','aahm18766/w0-intrinsic-c358f4261792'),(job['job'],None)]:
        q=ApiListKernelsRequest();q.group=KernelsListViewType.PROFILE;q.user=job['account'];q.search=text
        q.kernel_type=q.language=q.output_type='all';q.page=1;q.page_size=100
        response=client.kernels.kernels_api_client.list_kernels(q)
        refs=[x.ref.strip('/').removeprefix('code/') for x in response.kernels or []]
        assert len(refs)<100 and not response.next_page_token,'Non-exhaustive exact search'
        assert all(x.startswith(job['account']+'/') for x in refs),'Foreign search results'
        if required:assert refs==[required],'Existing-private positive control not found exactly'
        else:assert refs==[],'Existing prospective ref must be reconciled before submission'
        observations.append(dict(search=text,refs=refs,pages=1,exhaustive=True))
    return dict(method='Authenticated exact-owner search with existing-private positive control',
                observations=observations,checked_at=datetime.now(timezone.utc).isoformat())

def main():
    old_path=P/'submit_feedback_once_01.py';raw=old_path.read_bytes();source=raw.decode('utf8')
    oldstate=B/'output/filtered_wang_fit_20261118_01/W0_native_feedback_dispatch_01/runtime.json'
    old=json.loads(oldstate.read_bytes())
    assert old['status']=='read_only_admission_failure_no_submission' and old['submissions']==0 and old['intent_exists'] is False
    diagnosis=json.loads((P/'exact_search_absence_01.json').read_bytes())
    assert diagnosis['queries'][0]['refs']==['aahm18766/w0-intrinsic-c358f4261792'] and diagnosis['queries'][1]['refs']==[]
    receipt=dict(schema='W0_exact_absence_readonly_failure_repair_v1',recorded_at=datetime.now(timezone.utc).isoformat(),
        original_source_sha256=hashlib.sha256(raw).hexdigest(),old_terminal_runtime_path=str(oldstate),
        demonstrated_failure='Legacy multi-page owner listing returned refs outside the requested owner, so no submission occurred.',
        repair='Validated exhaustive exact-owner search with successful existing-private positive control and empty new-ref result.',
        original_packet_parameters_and_sources_unchanged=True,no_submission_intent_created_by_failed_attempt=True)
    with (P/'owner_absence_repair_01.json').open('x',encoding='utf8') as f:json.dump(receipt,f,indent=2);f.write('\n')
    oldline='absence=helper.absence(client,job)'
    assert source.count(oldline)==1
    source=source.replace(oldline,'absence=exact_owner_absence(client,job)')
    assert source.count("output=O/'W0_native_feedback_dispatch_01'")==1
    source=source.replace("output=O/'W0_native_feedback_dispatch_01'","output=O/'W0_native_feedback_dispatch_02'")
    scope=dict(globals(),__name__='_corrected_once_W0_dispatch',__file__=__file__)
    exec(compile(source,__file__+':unchanged_dispatch_except_absence','exec'),scope)
    scope['main']()
if __name__=='__main__':main()
