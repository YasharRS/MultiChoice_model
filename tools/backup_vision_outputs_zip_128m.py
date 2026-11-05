"""Opt-in 128MiB-capped exact-terminal-version bulk transport for the original inventory.

Not used by existing bound controllers. The official per-account SDK downloads
one output archive; every canonical artifact still passes through the original
hash/partial/lock/reserve logic. Missing archive members use signed-file fallback.
"""
from pathlib import Path
import argparse,hashlib,json,os,shutil,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.backup_zip_transport import CachedListingClient,ZipTransport,validate_archive
from tools.kaggle_parallel_vision import account_client,status_request,state_lock,write_json
from tools.vision_artifacts import inventory_job,_remote_files,_job_paths,_redacted_text

RESERVE=512*1024**2
MAX_ARCHIVE=128*1024**2


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def request(job,version):
    from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
    owner,slug=job['kernel_slug'].split('/',1)
    value=ApiDownloadKernelOutputRequest()
    value.owner_slug,value.kernel_slug,value.version_number=owner,slug,version
    return value


def archive(client,job,version,folder,*,request_factory=request,reserve=RESERVE,max_bytes=MAX_ARCHIVE):
    """Preserve exact response bytes and a URL-free version-bound receipt."""
    if type(version) is not int or version<1:raise ValueError('Explicit submitted version required')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    path=folder/'outputs.zip';receipt=folder/'archive.json';partial=folder/'outputs.zip.part'
    identity=dict(ref=job['kernel_slug'],version_number=version)
    with state_lock(receipt):
        if receipt.exists():
            old=json.loads(receipt.read_text())
            if (old['identity']!=identity or not path.is_file() or old['sha256']!=sha(path)):
                raise ValueError('Existing archive identity or bytes differ; preserve and review')
            return path,old
        if path.exists() or partial.exists():
            raise FileExistsError('Unreceipted/partial archive retained; cause review before another request')
        if shutil.disk_usage(folder).free<reserve+max_bytes:
            raise OSError('Bulk download forecast would consume the save reserve; use individual fallback')
        start=time.monotonic();cpu=time.process_time();size=0
        response=client.kernels.kernels_api_client.download_kernel_output(request_factory(job,version))
        try:
            response.raise_for_status()
            with partial.open('xb') as stream:
                for chunk in response.iter_content(chunk_size=1024**2):
                    if not chunk:continue
                    size+=len(chunk)
                    if size>max_bytes or shutil.disk_usage(folder).free<reserve+len(chunk):
                        raise OSError('Bulk response exceeds registered size/reserve')
                    stream.write(chunk)
            with zipfile.ZipFile(partial) as z:validate_archive(z,max_bytes,512*1024**2)
            digest=sha(partial);os.replace(partial,path)
            result=dict(schema='exact_version_official_output_archive_v1',identity=identity,sha256=digest,
                bytes=size,source='isolated_account_official_download_kernel_output_exact_version',
                no_URL_or_credential_persisted=True,wall_seconds=time.monotonic()-start,
                actual_process_seconds=time.process_time()-cpu)
            write_json(receipt,result)
            return path,result
        finally:response.close()


def one(job,saved,root,*,input_weights_root=None):
    from tools.backup_vision_outputs import download_session
    if saved.get('ref')!=job['kernel_slug'] or type(saved.get('version_number')) is not int:
        raise ValueError('Exact submitted ref/version required')
    root=Path(root);version=saved['version_number'];folder,_=_job_paths(job,saved,root)
    bulk=folder.parent/('v'+str(version)+'-bulk-output')
    transport_receipt=bulk/'transport.json'
    with account_client(job) as actual,download_session() as downloads:
        client=CachedListingClient(actual)
        fresh=status_request(client,job,version)
        if fresh['status']!='COMPLETE':
            return inventory_job(job,saved,root,client=client,download=True,http_get=downloads.get,
                retain_live=True,input_weights_root=input_weights_root)
        files,urls,log,errors=_remote_files(client,job,version)
        # A stale listing cannot define authoritative archive member routes.
        if errors or not files:
            return inventory_job(job,saved,root,client=client,download=True,http_get=downloads.get,
                retain_live=True,input_weights_root=input_weights_root)
        try:path,receipt=archive(client,job,version,bulk)
        except Exception as exc:
            # Keep individual backup operational; archive failure is never a
            # reason to discard outputs or change scientific execution status.
            write_json(transport_receipt,dict(status='bulk_unavailable_individual_fallback',
                ref=job['kernel_slug'],version_number=version,error=_redacted_text(type(exc).__name__+': '+str(exc))))
            return inventory_job(job,saved,root,client=client,download=True,http_get=downloads.get,
                retain_live=True,input_weights_root=input_weights_root)
        with ZipTransport(path,urls,fallback=downloads.get) as transport:
            result=inventory_job(job,saved,root,client=client,download=True,http_get=transport.get,
                retain_live=True,input_weights_root=input_weights_root)
            write_json(transport_receipt,dict(status='bulk_materialized_through_original_inventory',
                archive=receipt,archive_path=str(path.resolve()),member_requests=transport.member_requests,
                individual_fallback_requests=transport.fallback_requests,
                backup_complete=result['backup_complete'],available_files=result['available_files'],
                downloaded_files=result['downloaded_files']))
            return result


def no_legacy_backup(jobs):
    from tools.run_goal33_ax_loop import matching_processes,python_processes
    if matching_processes(python_processes(),'tools/backup_vision_outputs.py',jobs):
        raise RuntimeError('Existing individual backup is live; do not duplicate it')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--input-weights-root',type=Path);a=p.parse_args()
    manifest=json.loads(a.jobs.read_text());state=json.loads(a.state.read_text())
    if manifest['run_id']!=state['run_id']:raise ValueError('Wrong exact run')
    no_legacy_backup(a.jobs)
    # Serial archive streams limit disk reservations and SDK account contexts.
    with state_lock(a.state.parent/'bulk-backup-controller.json'):
        results=[]
        for job in manifest['jobs']:
            value=one(job,state['jobs'][job['job']],a.state.parent,input_weights_root=a.input_weights_root)
            results.append(value);print(json.dumps({k:value.get(k) for k in ('job','status','available_files','downloaded_files')}),flush=True)
    raise SystemExit(int(any(r['status'] in ('read_error','partial') for r in results)))
