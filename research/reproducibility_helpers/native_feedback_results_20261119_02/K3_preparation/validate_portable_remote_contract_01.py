"""One metadata-only validation of the repaired exact source in Kaggle's image."""
import hashlib,importlib.util,json,shutil
from pathlib import Path
from tools import kaggle_parallel_vision as kaggle
from tools.deploy_sized_wang_hosted_resume import exact_kernel

P=Path(__file__).resolve().parent

def read(path):return json.loads(Path(path).read_bytes())
def pin(path):
    data=Path(path).read_bytes()
    return dict(path=str(Path(path).resolve()),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
def put(path,value):
    with Path(path).open('x',encoding='utf8',newline='\n') as stream:json.dump(value,stream,indent=2);stream.write('\n')
    return pin(path)

def main():
    spec=importlib.util.spec_from_file_location('_preserved_contract_diagnostic',P/'diagnose_remote_contract_01.py')
    previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
    cause=read(P/'portable_gain_cause_review_01.json')
    assert cause['status']=='cause_verified' and cause['ULP_difference']==1
    D=Path(read(P/'preparation_receipt_02.json')['result']['deployment']['path'])
    doc=read(D)
    assert doc['status']=='prepared_local' and 'submission' not in doc
    notebook=read(doc['notebook']['path']);codes=[cell for cell in notebook['cells'] if cell['cell_type']=='code'];assert len(codes)==1
    source=''.join(codes[0]['source']) if isinstance(codes[0]['source'],list) else codes[0]['source']
    marker='try:\n    report = hosted.run(code, output, deadline=START + 43200 - 480, package_sha256=PACKAGE_SHA256)'
    assert source.count(marker)==1
    probe=previous.PROBE.replace('shared_half_cowdog24_native','shared_half_cowdog24p_native')
    probe=probe.replace('exact_failed_CowDog24_contract_diagnostic_v1','portable_CowDog24_registered_float_validation_v1')
    probe=probe.replace('failed_scientific_ref','prepared_scientific_ref').replace('original_unmodified_validator_passed','full_strict_registered_validator_passed')
    probe=probe.replace('checks=checks,gain_differences','registered_gain_registry_sha256=module.REGISTRY_SHA256,checks=checks,gain_differences')
    changed=source.replace(marker,probe+'try:\n    report = contract_probe(code, output)')
    compile(changed,'portable_gain_Kaggle_environment_validation','exec')
    codes[0].update(source=changed.splitlines(keepends=True),outputs=[],execution_count=None)
    directory=P/'exact_environment_diagnostic_02';directory.mkdir()
    notebook_path=directory/'diagnostic.ipynb';put(notebook_path,notebook)
    slug='k3-registered-gain-check-'+hashlib.sha256(changed.encode()).hexdigest()[:12]
    metadata=read(D.with_name('kernel-metadata.json'))
    metadata.update(id=doc['job']['account']+'/'+slug,title=slug,code_file=notebook_path.name)
    assert len(metadata['title'])<=50
    put(directory/'kernel-metadata.json',metadata)
    job=dict(doc['job'],job=slug,kernel_slug=metadata['id'],directory=str(directory),notebook_sha256=pin(notebook_path)['sha256'],stage='metadata_contract_validation_only')
    put(directory/'job.json',job)
    state_path=directory/'submission_state.json'
    state=dict(schema='one_registered_float_environment_validation_v1',started_at=kaggle.now(),job=job,
        notebook=pin(notebook_path),prepared_scientific_deployment=pin(D),cause=pin(P/'portable_gain_cause_review_01.json'),
        diagnostic_only=True,native_DATA_paths=0,full_scientific_retries=0,submissions=0,accepted=False)
    kaggle.write_json(state_path,state)
    with kaggle.state_lock(directory/'dispatch'):
        _,_,fingerprint=kaggle.prepare_job(job)
        assert shutil.disk_usage(directory).free>=512*2**20
        with kaggle.account_client(job,timeout=(10,30)) as client:
            empty=previous.absence(client,job)
            quota=client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
            remaining=(quota.total_time_allowed-quota.time_used-quota.time_reserved).total_seconds();assert remaining>=300
        state.update(source_fingerprint=fingerprint,exact_ref_absence=empty,unreserved_quota_seconds=remaining)
        kaggle.write_json(state_path,state)
        result=kaggle.submit_one(job,{},state_path);assert result['version_number']==1
        state.update(submissions=1,submission=result);kaggle.write_json(state_path,state)
        with kaggle.account_client(job,timeout=(10,30)) as client:
            server,official=exact_kernel(client,job['kernel_slug'],1)
            assert official==fingerprint and server.is_private and server.enable_gpu and server.enable_tpu is False
        state.update(status='exact_private_v1_diagnostic_submitted',official_source_verified=True,finished_at=kaggle.now())
        kaggle.write_json(state_path,state)
        print(json.dumps(dict(ref=job['kernel_slug'],version=1,status=result['status'],state=pin(state_path),full_scientific_retries=0)))

if __name__=='__main__':main()
