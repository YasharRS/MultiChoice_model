"""Apply a SHA-proven terminal backup preview without rewalking environments.

Every logical file and byte survives. Old inventory proofs and both full byte
streams are rechecked; active run roots can be explicitly excluded.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,os,shutil,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.consolidate_immutable_artifacts import logical,digest
from tools.vision_artifacts import _io_path
from tools.kaggle_parallel_vision import write_json


def apply(preview,output,exclude=(),target_free=1900000000):
    cpu,tick=time.process_time(),time.monotonic()
    preview,output=map(logical,(preview,output));proof=json.loads(_io_path(preview).read_text(encoding='utf-8-sig'))
    workspace=logical(proof['workspace']);excluded=[logical(p) for p in exclude]
    if (proof.get('schema')!='immutable_backup_storage_preservation_v1' or proof['mode']!='preview'
            or not output.is_relative_to(workspace) or _io_path(output).exists()):
        raise ValueError('A fresh in-workspace receipt and original preview required')
    authorized={}
    for binding in proof['inventories']:
        p=logical(binding['path'])
        if not p.is_relative_to(workspace) or any(p.is_relative_to(e) for e in excluded):continue
        if digest(p)!=binding['sha256']:continue
        inv=json.loads(_io_path(p).read_text(encoding='utf-8-sig'))
        if (inv.get('schema')!='vision_artifact_inventory_v1' or inv.get('status')!='backed_up'
                or not inv.get('backup_complete') or inv.get('session_status') not in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED')):continue
        allowed=logical(p.parent.parent/'artifact_backups')
        for item in inv['files']:
            q=logical(item['local_path'])
            if q.is_relative_to(allowed) and item.get('backup_status') in ('downloaded','verified'):
                authorized[q]=(item.get('sha256'),item.get('downloaded_bytes'))
    before=shutil.disk_usage(workspace).free;records=[]
    receipt=dict(schema='applied_immutable_terminal_preview_v1',status='running',created_at=datetime.now(timezone.utc).isoformat(),
        preview=dict(path=str(preview),sha256=digest(preview)),workspace=str(workspace),excluded_roots=[str(e) for e in excluded],
        records=records,free_bytes_before=before,logical_paths_removed=0,unique_payloads_removed=0,code_sha256=digest(__file__))
    write_json(output,receipt)
    try:
        for candidate in proof['records']:
            if candidate['status']!='proposed':continue
            p,c=map(logical,(candidate['path'],candidate['canonical']));key=(candidate['sha256'],candidate['bytes'])
            if (not p.is_relative_to(workspace) or not c.is_relative_to(workspace)
                    or any(p.is_relative_to(e) or c.is_relative_to(e) for e in excluded)
                    or authorized.get(p)!=key or authorized.get(c)!=key):continue
            if os.path.samefile(_io_path(p),_io_path(c)):continue
            if (digest(p)!=key[0] or digest(c)!=key[0]
                    or _io_path(p).stat().st_size!=key[1] or _io_path(c).stat().st_size!=key[1]):
                raise ValueError('Published immutable stream changed; do not replace')
            temporary=p.with_name(p.name+'.same-bytes-'+uuid.uuid4().hex)
            try:
                os.link(_io_path(c),_io_path(temporary))
                if digest(temporary)!=key[0]:raise ValueError('Hardlink bytes differ')
                os.replace(_io_path(temporary),_io_path(p))
                if digest(p)!=key[0]:raise ValueError('Replacement bytes differ')
            finally:
                if _io_path(temporary).exists():_io_path(temporary).unlink()
            records.append(dict(candidate,status='same_full_bytes_hardlinked'))
            if len(records)%50==0:
                write_json(output,receipt);print(json.dumps(dict(shared=len(records),free=shutil.disk_usage(workspace).free)),flush=True)
            if shutil.disk_usage(workspace).free>=target_free:break
        receipt['status']='all_replaced_paths_full_stream_reverified'
    except Exception as exc:
        receipt.update(status='failed_preserved',error=type(exc).__name__+': '+str(exc))
        raise
    finally:
        receipt.update(free_bytes_after=shutil.disk_usage(workspace).free,actual_process_seconds=time.process_time()-cpu,
            wall_seconds=time.monotonic()-tick)
        write_json(output,receipt)
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--preview',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--exclude',type=Path,action='append',default=[])
    p.add_argument('--target-free',type=int,default=1900000000);a=p.parse_args();r=apply(a.preview,a.output,a.exclude,a.target_free)
    print(json.dumps(dict(status=r['status'],shared_files=len(r['records']),free_bytes_after=r['free_bytes_after'])))
