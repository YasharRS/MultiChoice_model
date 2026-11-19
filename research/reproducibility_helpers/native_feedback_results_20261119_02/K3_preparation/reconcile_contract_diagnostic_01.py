"""Resolve the one saved diagnostic by official source; never resubmit it."""
import hashlib
import json
from pathlib import Path
from tools import kaggle_parallel_vision as kaggle
from tools.deploy_sized_wang_hosted_resume import exact_kernel
from tools.backup_vision_outputs import one
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelsRequest
from kagglesdk.kernels.types.kernels_enums import KernelsListViewType

P = Path(__file__).resolve().parent

def read(path):
    return json.loads(Path(path).read_bytes())

def pin(path):
    raw = Path(path).read_bytes()
    return dict(path=str(Path(path).resolve()), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))

def main():
    directory = P/'exact_environment_diagnostic_01'
    state = read(directory/'submission_state.json')
    job = state['job']
    matches = []
    with kaggle.account_client(job,timeout=(10,30)) as client:
        query = ApiListKernelsRequest()
        query.group = KernelsListViewType.PROFILE
        query.user, query.search, query.page, query.page_size = job['account'], 'K3 gain contract metadata diagnostic', 1, 100
        query.language = query.kernel_type = query.output_type = 'all'
        listed = client.kernels.kernels_api_client.list_kernels(query)
        refs = [row.ref.strip('/').removeprefix('code/') for row in listed.kernels or []]
        assert len(refs)<100 and not listed.next_page_token and all(ref.startswith(job['account']+'/') for ref in refs)
        for ref in refs:
            server, fingerprint = exact_kernel(client,ref,1)
            if fingerprint == state['source_fingerprint']:
                assert server.is_private and server.enable_gpu and server.enable_tpu is False and server.machine_shape=='NvidiaTeslaT4'
                matches.append(ref)
        assert len(matches)==1, ('Resolve ambiguous submission without another send', refs, matches)
        canonical = dict(job, job=matches[0].split('/')[1], kernel_slug=matches[0])
        current = kaggle.status_request(client,canonical,1)
    resolution = dict(schema='official_exact_source_diagnostic_submission_resolution_v1',checked_at=kaggle.now(),
        original_state=pin(directory/'submission_state.json'),original_requested_ref=job['kernel_slug'],
        actual_ref=matches[0],version_number=1,source_fingerprint=state['source_fingerprint'],
        canonical_job=canonical, official_private_T4_source_verified=True,exact_status=current,
        explanation='Server created the slug from the diagnostic title; the first save was accepted. Adopt the unique exact source and never submit the requested slug again.',
        original_intent_and_error_retained=True,additional_submissions=0,native_DATA_paths=0,accepted=False)
    path=directory/'canonical_resolution_01.json'
    with path.open('x',encoding='utf8',newline='\n') as stream:
        json.dump(resolution,stream,indent=2);stream.write('\n')
    result=one(canonical,dict(version_number=1),directory)
    print(json.dumps(dict(resolution=pin(path),ref=canonical['kernel_slug'],status=result.get('session_status'),
        available_files=result.get('available_files'),downloaded_files=result.get('downloaded_files'),
        backup_complete=result.get('backup_complete'),additional_submissions=0)))

if __name__=='__main__':
    main()
