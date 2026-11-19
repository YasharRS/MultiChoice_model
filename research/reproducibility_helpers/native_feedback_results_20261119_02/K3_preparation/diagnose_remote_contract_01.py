"""Preserve failure and run one short exact-environment metadata diagnostic."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from tools import kaggle_parallel_vision as kaggle
from tools.deploy_sized_wang_hosted_resume import exact_kernel
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelsRequest
from kagglesdk.kernels.types.kernels_enums import KernelsListViewType

B = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O = B/'output/filtered_wang_fit_20261118_01'
P = Path(__file__).resolve().parent

def read(path):
    return json.loads(Path(path).read_bytes())

def pin(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))

def put(path, value):
    with Path(path).open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    return pin(path)

PROBE = '''def contract_probe(code, output):
    import importlib, platform, numpy as np
    module=importlib.import_module('tools.shared_half_cowdog24_native')
    request=json.loads((code/'shared_K3_connector_request.json').read_bytes())
    expected=module.class_gain_specs()
    def differences(left,right,path=''):
        if isinstance(left,dict) and isinstance(right,dict):
            return sum((differences(left.get(k),right.get(k),path+'/'+k) for k in sorted(set(left)|set(right))),[])
        if isinstance(left,list) and isinstance(right,list) and len(left)==len(right):
            return sum((differences(a,b,path+'/'+str(i)) for i,(a,b) in enumerate(zip(left,right))),[])
        if left==right:return []
        return [dict(path=path,registered=left,recomputed=right,
            registered_hex=left.hex() if isinstance(left,float) else None,
            recomputed_hex=right.hex() if isinstance(right,float) else None)]
    checks=dict(parameters=request['parameters_by_role']==module.parameters_by_role(),
        gains=request['class_gain_spec_by_role']==expected,
        qualification=request['research_head_status']=='unqualified_R3_research_head_neutral_tie_SEM_unresolved',
        parent_R3=request['parent_R3_review_sha256']==module.PARENT_REVIEW_SHA256,
        timing=request['timing_review_sha256']==module.TIMING_REVIEW_SHA256,
        parent_tau24=request['parent_tau24_review_sha256']==module.PARENT_TAU24_REVIEW_SHA256,
        proposal=request['correction_proposal_sha256']==module.PROPOSAL_SHA256,
        evidence=request['input_identity']['candidate_evidence']==module.HALF_EVIDENCE_SHA256,
        head=request['input_identity']['candidate_head']==module.HALF_HEAD_SHA256)
    result=dict(schema='exact_failed_CowDog24_contract_diagnostic_v1',status='metadata_diagnostic_complete',
        accepted=False,numpy_version=np.__version__,python_version=platform.python_version(),
        failed_scientific_ref=request['ref'],diagnostic_only=True,new_native_DATA_paths=0,
        checks=checks,gain_differences=differences(request['class_gain_spec_by_role'],expected),
        parameter_differences=differences(request['parameters_by_role'],module.parameters_by_role()))
    try:
        module.validate_request(request)
        result['original_unmodified_validator_passed']=True
    except Exception as error:
        result['original_unmodified_validator_passed']=False
        result['original_error']=str(error)
    output.mkdir(parents=True,exist_ok=True)
    (output/'contract_diagnostic.json').write_text(json.dumps(result,indent=2)+'\\n',encoding='utf8')
    print('CONTRACT_DIAGNOSTIC '+json.dumps(result,sort_keys=True),flush=True)
    return result

'''

def absence(client, job):
    observations = []
    for term, required in [('w0-feedback-49a5b95f7961','yasharkhiabanian/w0-feedback-49a5b95f7961'),(job['job'],None)]:
        query = ApiListKernelsRequest()
        query.group = KernelsListViewType.PROFILE
        query.user, query.search, query.page, query.page_size = job['account'], term, 1, 100
        query.language = query.kernel_type = query.output_type = 'all'
        result = client.kernels.kernels_api_client.list_kernels(query)
        refs = [row.ref.strip('/').removeprefix('code/') for row in result.kernels or []]
        assert len(refs)<100 and not result.next_page_token and all(ref.startswith(job['account']+'/') for ref in refs)
        assert refs == ([required] if required else [])
        observations.append(dict(search=term, refs=refs, exhaustive=True))
    return observations

def main():
    prepared = read(P/'preparation_receipt_01.json')
    D = Path(prepared['result']['deployment']['path'])
    doc = read(D)
    observer = read(O/'K3_cowdog24_observer_01/controller.json')
    inventory = read(observer['terminal_inventory']['path'])
    assert observer['task_status'] == inventory['session_status'] == 'ERROR' and inventory['backup_complete']
    assert inventory['available_files'] == inventory['downloaded_files'] == len(inventory['files']) == 5
    for item in inventory['files']:
        actual = pin(item['local_path'])
        assert actual['sha256'] == item['sha256'] and actual['bytes'] == item['size_bytes']
    logs = list(D.parent.rglob('published-kernel.log'))
    assert len(logs) == 1
    failure = put(P/'native_failure_preservation_01.json', dict(
        schema='CowDog24_pre_DATA_contract_failure_preservation_v1', checked_at=kaggle.now(),
        failed_deployment=pin(D), inventory=observer['terminal_inventory'], published_log=pin(logs[0]),
        all_five_files_rehashed=True, actual_GPU_toolchain_probe_passed=True,
        native_DATA_paths=0, native_device_simulation_seconds=0, billed_wall_seconds=None,
        original_compound_input_validator_rejected_request=True, cause_not_yet_proven=True,
        hypothesis='Platform-dependent floating recomputation; probe every predicate and the exact float encodings before any full retry.',
        no_guard_relaxed=True, accepted=False))
    directory = P/'exact_environment_diagnostic_01'
    directory.mkdir()
    notebook = read(doc['notebook']['path'])
    codes = [cell for cell in notebook['cells'] if cell['cell_type']=='code']
    assert len(codes) == 1
    source = ''.join(codes[0]['source']) if isinstance(codes[0]['source'], list) else codes[0]['source']
    marker = 'try:\n    report = hosted.run(code, output, deadline=START + 43200 - 480, package_sha256=PACKAGE_SHA256)'
    assert source.count(marker) == 1
    changed = source.replace(marker, PROBE+'try:\n    report = contract_probe(code, output)')
    compile(changed, 'exact_environment_contract_diagnostic', 'exec')
    codes[0].update(source=changed.splitlines(keepends=True), outputs=[], execution_count=None)
    for cell in notebook['cells']:
        if cell['cell_type']=='code':cell.update(outputs=[], execution_count=None)
    notebook_path = directory/'diagnostic.ipynb'
    put(notebook_path, notebook)
    slug = 'k3-gain-contract-diag-'+hashlib.sha256(changed.encode()).hexdigest()[:12]
    metadata = read(D.with_name('kernel-metadata.json'))
    metadata.update(id=doc['job']['account']+'/'+slug, title='K3 gain contract metadata diagnostic', code_file=notebook_path.name)
    put(directory/'kernel-metadata.json',metadata)
    job = dict(doc['job'], job=slug, kernel_slug=metadata['id'], directory=str(directory),
        notebook_sha256=pin(notebook_path)['sha256'], stage='metadata_contract_diagnostic_only')
    put(directory/'job.json',job)
    state_path = directory/'submission_state.json'
    state = dict(schema='one_exact_environment_contract_diagnostic_dispatch_v1',started_at=kaggle.now(),
        job=job, notebook=pin(notebook_path), original_notebook=doc['notebook'], failure=failure,
        model_sources_and_private_input_unchanged=True, only_hosted_run_replaced_by_non_simulating_metadata_probe=True,
        original_validator_still_called=True, no_new_human_upload=True, native_DATA_paths=0, submissions=0, accepted=False)
    kaggle.write_json(state_path,state)
    with kaggle.state_lock(directory/'dispatch'):
        meta,_,fingerprint = kaggle.prepare_job(job)
        assert meta['is_private'] and meta['enable_gpu'] and meta['machine_shape']=='NvidiaTeslaT4'
        assert shutil.disk_usage(directory).free >= 512*2**20
        with kaggle.account_client(job,timeout=(10,30)) as client:
            empty=absence(client,job)
            quota=client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
            remaining=(quota.total_time_allowed-quota.time_used-quota.time_reserved).total_seconds()
            assert remaining >= 300
        state.update(exact_ref_absence=empty, unreserved_quota_seconds=remaining, source_fingerprint=fingerprint)
        kaggle.write_json(state_path,state)
        submitted = kaggle.submit_one(job,{},state_path)
        assert submitted['version_number']==1
        state.update(submissions=1,submission=submitted)
        kaggle.write_json(state_path,state)
        with kaggle.account_client(job,timeout=(10,30)) as client:
            server, official = exact_kernel(client,job['kernel_slug'],1)
            assert official==fingerprint and server.is_private and server.enable_gpu and server.enable_tpu is False
        state.update(status='exact_private_v1_diagnostic_submitted',finished_at=kaggle.now(),official_source_verified=True)
        kaggle.write_json(state_path,state)
        print(json.dumps(dict(ref=job['kernel_slug'],version=1,status=submitted['status'],state=pin(state_path),full_native_retries=0)))

if __name__ == '__main__':
    main()
