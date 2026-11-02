"""Rehash all exposed files and retained logs after the single controller stops."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil,sys,time
ROOT=Path(__file__).resolve().parents[2]/'Multichoice_model'
sys.path.insert(0,str(ROOT))
from tools.vision_artifacts import _io_path
from tools.kaggle_parallel_vision import write_json
def read(p):return json.loads(_io_path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with _io_path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))

def main():
    tick,cpu=time.monotonic(),time.process_time()
    run='20261031t201300z-native-precision-20261102t212946z'
    root=(ROOT.parent/'work/kaggle_parallel_vision'/run).resolve()
    controller=read(root/'native_controller.json')
    assert controller['status']=='native_bank_verified','Wait for the existing controller; never duplicate it'
    jobs=ROOT/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json';manifest=read(jobs)
    terminal=root/'terminal_deployment_01.json';state=read(terminal)
    output=root/'published_artifact_audit_01';assert not output.exists();output.mkdir()
    entries=[];total=0;byte_count=0
    for job in manifest['jobs']:
        saved=state['jobs'][job['job']];assert saved['status']=='COMPLETE' and saved['version_number']==1 and saved['ref']==job['kernel_slug']
        source=root/'artifact_inventory'/(job['job']+'.json');inventory=read(source)
        assert inventory['ref']==job['kernel_slug'] and inventory['version_number']==1
        assert inventory['status']=='backed_up' and inventory['backup_complete'] and not inventory['listing_stale']
        assert len(inventory['files'])==inventory['available_files']==inventory['downloaded_files']
        assert len({f['name'] for f in inventory['files']})==len(inventory['files'])
        rows=[]
        for f in inventory['files']:
            p=Path(f['local_path']).resolve();assert p.is_relative_to(root/'artifact_backups')
            assert f['backup_status'] in ('downloaded','verified') and f['sha256']
            assert _io_path(p).stat().st_size==f['downloaded_bytes']==f['size_bytes']
            assert sha(p)==f['sha256'],f['name']
            rows.append(dict(name=f['name'],local_path=str(p),bytes=f['downloaded_bytes'],sha256=f['sha256']))
        logs=[]
        for kind in ('live_log_backup','log_backup'):
            log=inventory[kind];p=Path(log['local_path']).resolve();assert p.is_relative_to(root/'artifact_backups')
            assert _io_path(p).stat().st_size==log['bytes'] and sha(p)==log['sha256']
            logs.append(dict(kind=kind,path=str(p),bytes=log['bytes'],sha256=log['sha256']))
            if 'manifest_path' in log:
                m=Path(log['manifest_path']).resolve();assert m.is_relative_to(root/'artifact_backups')
                data=read(m);assert data['ref']==job['kernel_slug'] and data['version_number']==1
                logs.append(dict(kind='captured_exact_version_event_manifest',**bind(m)))
        weights=inventory['input_weights'];assert weights['role']=='frozen_input' and not weights['generated'] and weights['backup_complete']
        for f in weights['files']:
            p=Path(f['local_path']).resolve();assert p.is_relative_to(root/'input_weights')
            assert f['backup_status']=='verified' and not f['generated'] and sha(p)==f['sha256']
        copied=output/(job['job']+'_inventory.json');shutil.copyfile(source,copied);assert sha(source)==sha(copied)
        entries.append(dict(job=job['job'],ref=job['kernel_slug'],version=1,files=rows,logs=logs,
                            original_inventory=bind(source),frozen_inventory=bind(copied),input_weights=weights))
        total+=len(rows);byte_count+=sum(f['bytes'] for f in rows)
    result=dict(schema='independent_six_version_published_backup_byte_audit_v1',status='verified',
        created_at=datetime.now(timezone.utc).isoformat(),audit_source=bind(__file__),jobs_manifest=bind(jobs),
        terminal_deployment=bind(terminal),jobs=entries,published_payload_files=total,published_payload_bytes=byte_count,
        all_available_published_files_rehashed=True,all_captured_logs_retained=True,
        private_input_sources_not_mislabelled_as_remote_outputs=True,new_fits=0,new_native_paths=0,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,human_fit_accepted=False,goal_complete=False)
    write_json(output/'audit.json',result)
    print(json.dumps({k:result[k] for k in ['status','published_payload_files','published_payload_bytes','all_available_published_files_rehashed']}))
if __name__=='__main__':main()
