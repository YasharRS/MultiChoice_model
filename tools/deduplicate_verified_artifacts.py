"""Keep every archived path and byte, sharing storage for exact binary copies.

Only files already bound by terminal, complete artifact inventories qualify.
No datasets, live downloads, mutable JSON/logs or source files are touched.
"""
from __future__ import annotations
import argparse,hashlib,json,os,sys,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write
from tools.vision_artifacts import _io_path


def canonical(path):
    # A Windows extended-length spelling denotes the same absolute path. Use
    # one spelling for containment; retain _io_path for actual long-path I/O.
    value=os.fspath(path)
    if os.name=='nt':
        if value.startswith('\\\\?\\UNC\\'):value='\\\\'+value[8:]
        elif value.startswith('\\\\?\\'):value=value[4:]
    return Path(value).resolve()


def digest(path):
    result=hashlib.sha256()
    with _io_path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(1024*1024),b''):result.update(part)
    return result.hexdigest()


def deduplicate(roots,output,apply=False,*,wheels_only=False):
    work=canonical(ROOT.parent/'work');output=canonical(output);roots=[canonical(p) for p in roots]
    if not output.is_relative_to(work) or any(not p.is_relative_to(work) for p in roots):raise ValueError('Only this workspace work directory is eligible')
    if output.exists():raise FileExistsError('Keep storage preservation journals immutable')
    files={};inventories=[]
    for root in roots:
        for path in root.glob('**/artifact_inventory/*.json'):
            value=read(path)
            if not value.get('backup_complete') or value.get('session_status') not in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED'):continue
            inventories.append(dict(path=str(path),sha256=digest(path)))
            for entry in value.get('files',[]):
                if not entry.get('local_path') or not entry.get('sha256'):continue
                p=canonical(entry['local_path'])
                if not p.is_relative_to(work):raise ValueError('Inventory file escapes workspace work directory')
                suffixes=('.whl',) if wheels_only else ('.npz','.pt','.net','.zip','.joblib','.npy','.pkl','.bin')
                if p.is_symlink() or p.suffix.lower() not in suffixes or not p.is_file():continue
                size=p.stat().st_size
                if size>=1024**2:files[p]=(entry['sha256'],size)
    groups={};operations=[];freed=0
    for path,(expected,size) in sorted(files.items(),key=lambda row:str(row[0])):
        key=path.stat().st_dev,size,expected
        if key not in groups:groups[key]=path;continue
        source=groups[key]
        if os.path.samefile(_io_path(source),_io_path(path)):continue
        if digest(source)!=expected or digest(path)!=expected:raise ValueError('Archived payload changed before deduplication')
        old=path.stat();record=dict(source=str(source),path=str(path),sha256=expected,bytes=size,physical_bytes_reclaimable=size if old.st_nlink==1 else 0,applied=False)
        if apply:
            temporary=path.with_name(path.name+'.hardlink-'+uuid.uuid4().hex)
            try:
                os.link(_io_path(source),_io_path(temporary));os.replace(_io_path(temporary),_io_path(path))
                if not os.path.samefile(_io_path(source),_io_path(path)) or digest(path)!=expected:raise ValueError('Hard-link preservation verification failed')
                record['applied']=True;freed+=record['physical_bytes_reclaimable']
            except PermissionError:record['skipped']='File is open; original path and bytes preserved'
            finally:
                if _io_path(temporary).exists():_io_path(temporary).unlink()
        operations.append(record)
    for entry in inventories:
        if digest(entry['path'])!=entry['sha256']:raise ValueError('Inventory changed while deduplicating')
    result=dict(schema='verified_artifact_hardlink_preservation_v1',applied=apply,all_original_paths_retained=True,all_payload_bytes_retained=True,
        immutable_binary_files_only=True,wheel_dependencies_only=wheels_only,hardlink_edit_policy='Archived artifacts must remain immutable; produce new files or replace atomically when changing data.',
        inventories=inventories,operations=operations,physical_bytes_freed=freed,estimated_reclaimable_bytes=sum(r['physical_bytes_reclaimable'] for r in operations))
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--roots',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--apply',action='store_true');p.add_argument('--wheels-only',action='store_true');a=p.parse_args();r=deduplicate(a.roots,a.output,a.apply,wheels_only=a.wheels_only)
    print(json.dumps({k:r[k] for k in ('applied','all_original_paths_retained','physical_bytes_freed','estimated_reclaimable_bytes')}))
