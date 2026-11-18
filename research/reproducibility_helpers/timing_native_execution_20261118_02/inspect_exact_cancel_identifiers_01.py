"""Read only actual session-identifier fields for the one authorized cancellation.

Never guess a session id from a notebook or version id. Never read credentials,
response headers, source bodies or unrelated accounts into this record.
"""
import json
from pathlib import Path
from datetime import datetime,timezone
from tools import kaggle_parallel_vision as k
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
D=B/'work/K3_half_tau24_R1_01/arminarabi/t11-half-time-3506f7696cec/deployment.json'
def main():
    doc=json.loads(D.read_bytes());job=doc['job'];records=[];ids=[]
    def inspect(response):
        body=response.json()
        record=dict(top_level_keys=sorted(body),metadata_keys=sorted(body.get('metadata',{})))
        def visit(value,path=()):
            if isinstance(value,dict):
                for key,item in value.items():
                    if key.lower() in ('source','blob','headers','token','credential'):continue
                    if 'session' in key.lower() and 'id' in key.lower() and type(item) is int:
                        ids.append(dict(field='.'.join(path+(key,)),value=item))
                    if len(path)<4:visit(item,path+(key,))
            elif isinstance(value,list):
                for j,item in enumerate(value[:20]):visit(item,path+(str(j),))
        visit(body);records.append(record)
    with k.account_client(job,timeout=(10,30)) as client:
        http=client.kernels.kernels_api_client._client;http._response_processor=inspect
        request=ApiGetKernelRequest();request.user_name,request.kernel_slug=job['kernel_slug'].split('/');request.version_label='v1'
        metadata=client.kernels.kernels_api_client.get_kernel(request).metadata
        assert metadata.current_version_number==1 and metadata.is_private
        status=k.status_request(client,job,1)
    value=dict(schema='exact_cancel_identifier_intake_v1',checked_at=datetime.now(timezone.utc).isoformat(),ref=job['kernel_slug'],version=1,
        status=status['status'],API_response_field_shapes=records,actual_session_identifier_fields=ids,
        cancelled=False,no_identifiers_guessed=True,remote_writes=0)
    path=D.with_name('cancel_identifier_intake_01.json')
    with path.open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2);f.write('\n')
    print(json.dumps(value))
if __name__=='__main__':main()
