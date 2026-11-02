"""Share byte-identical, manifest-bound historical code ZIPs; preserve paths."""
import argparse,json,os,shutil,sys,uuid
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.consolidate_immutable_artifacts import logical,digest
from tools.vision_artifacts import _io_path
from tools.kaggle_parallel_vision import write_json


def consolidate(preview,output):
    preview,output=logical(preview),logical(output);allowed=logical(ROOT/'dist/kaggle_parallel_vision');work=logical(ROOT.parent/'work')
    if output.exists() or not output.is_relative_to(work):raise ValueError('Fresh in-work receipt required')
    data=json.loads(preview.read_text());before=shutil.disk_usage(work).free;records=[];skips=[]
    for group in data['groups_by_hash']:
        eligible=[]
        for value in group['paths']:
            p=logical(value)
            if p.name not in ('source_K3.zip','source_K4.zip') or not p.is_relative_to(allowed):continue
            manifest=p.parent/'jobs_manifest.json'
            if not manifest.is_file():continue
            m=json.loads(manifest.read_text());bindings=[]
            for j in m['jobs']:
                for pathkey,hashkey in (('bundle_path','bundle_sha256'),('pilot_base_bundle_path','pilot_base_bundle_sha256')):
                    if j.get(pathkey) and logical(j[pathkey])==p and j.get(hashkey)==group['sha256']:
                        bindings.append(dict(job=j['job'],field=pathkey))
            if not bindings:skips.append(dict(path=str(p),reason='not_bound_as_registered_source'));continue
            state=work/'kaggle_parallel_vision'/m['run_id']/'deployment.json'
            if state.is_file():
                d=json.loads(state.read_text());statuses=[j.get('status') for j in d.get('jobs',{}).values() if j.get('version_number')]
                if any(s not in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED','CANCELED','CANCELLED') for s in statuses):
                    skips.append(dict(path=str(p),reason='active_or_unknown_historical_version'));continue
            if _io_path(p).stat().st_size!=group['bytes'] or digest(p)!=group['sha256']:raise ValueError('Registered archive bytes changed')
            eligible.append((p,dict(path=str(manifest),sha256=digest(manifest),fields=bindings)))
        if len(eligible)<2:continue
        eligible.sort(key=lambda row:(-_io_path(row[0]).stat().st_nlink,str(row[0])));canonical=eligible[0][0]
        for p,proof in eligible[1:]:
            if os.path.samefile(_io_path(p),_io_path(canonical)):continue
            if not p.is_relative_to(allowed) or not canonical.is_relative_to(allowed):raise ValueError('Resolved source escaped explicit dist root')
            if digest(p)!=group['sha256'] or digest(canonical)!=group['sha256']:raise ValueError('Source changed before atomic replacement')
            temp=p.with_name('.source-storage-'+uuid.uuid4().hex);created=False
            try:
                os.link(_io_path(canonical),_io_path(temp));created=True
                if digest(temp)!=group['sha256']:raise ValueError('Temporary source hardlink differs')
                os.replace(_io_path(temp),_io_path(p));created=False
                if not os.path.samefile(_io_path(p),_io_path(canonical)) or digest(p)!=group['sha256']:raise ValueError('Source final verification failed')
                records.append(dict(path=str(p),canonical=str(canonical),sha256=group['sha256'],bytes=group['bytes'],registered_manifest=proof,status='linked_and_verified'))
            finally:
                if created:_io_path(temp).unlink()
    after=shutil.disk_usage(work).free
    r=dict(schema='registered_source_archive_storage_v1',status='verified',recorded_at=datetime.now(timezone.utc).isoformat(),
        preview=dict(path=str(preview),sha256=digest(preview)),records=records,skipped=skips,replaced_logical_files=len(records),
        free_bytes_before=before,free_bytes_after=after,measured_free_byte_change=after-before,
        logical_paths_removed=0,unique_payloads_removed=0,raw_human_or_checkpoint_files_changed=False,code_sha256=digest(__file__))
    write_json(output,r);return r


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--preview',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=consolidate(a.preview,a.output)
    print(json.dumps({k:r[k] for k in ('status','replaced_logical_files','measured_free_byte_change','free_bytes_after','logical_paths_removed','unique_payloads_removed')}))
