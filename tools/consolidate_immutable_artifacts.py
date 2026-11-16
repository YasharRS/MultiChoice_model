"""Share storage of SHA-identical terminal backups; retain every logical file.

Completed, hash-recorded artifact_backups are eligible. Explicitly named old
linear-probe input caches can also share storage if their complete NPY bytes
match such a backup. No working model or directory is removed. Replacements
are atomic hardlinks after verifying both complete byte streams.
An explicit option also admits frozen input checkpoints from terminal,
completed inventories; every weight path and byte is retained.
"""
from __future__ import annotations
import argparse,hashlib,json,os,re,shutil,sys,uuid
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json
from tools.vision_artifacts import _io_path


def digest(path):
    h=hashlib.sha256()
    with _io_path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def logical(path):
    value=str(Path(path).resolve())
    if os.name=='nt':
        if value.startswith('\\\\?\\UNC\\'):value='\\\\'+value[8:]
        elif value.startswith('\\\\?\\'):value=value[4:]
    return Path(value)


def candidates(workspace,minimum_bytes,include_frozen_inputs=False,inventory_paths=()):
    groups=defaultdict(set);inventories=[]
    selected=tuple(logical(path) for path in inventory_paths)
    if len(set(selected))!=len(selected) or any(p.parent.name!='artifact_inventory'
            or not p.is_relative_to(workspace) or p.suffix!='.json' for p in selected):
        raise ValueError('Use distinct exact inventory files inside the explicit workspace')
    for inventory_io in selected or _io_path(workspace).glob('**/artifact_inventory/*.json'):
        try:
            inventory=logical(inventory_io)
            data=json.loads(_io_path(inventory).read_text(encoding='utf-8-sig'))
            if (data.get('schema')!='vision_artifact_inventory_v1' or data.get('status')!='backed_up'
                    or not data.get('backup_complete') or data.get('session_status') not in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED')
                    or (selected and data.get('listing_stale') is not False)):continue
            allowed=logical(inventory.parent.parent/'artifact_backups')
            if not allowed.is_relative_to(workspace):continue
            inventories.append(dict(path=str(inventory.resolve()),sha256=digest(inventory)))
            for item in data['files']:
                if item.get('backup_status') not in ('downloaded','verified'):continue
                p=logical(item['local_path']);value=item.get('sha256','')
                size=item.get('downloaded_bytes')
                if (not p.is_relative_to(allowed) or not p.is_relative_to(workspace) or not _io_path(p).is_file()
                        or type(size) is not int or size<minimum_bytes or _io_path(p).stat().st_size!=size
                        or len(value)!=64 or any(c not in '0123456789abcdef' for c in value)):continue
                groups[value,size].add(p)
            if include_frozen_inputs:
                weights=data.get('input_weights',{})
                if (weights.get('role')!='frozen_input' or weights.get('generated') is not False
                        or not weights.get('backup_complete')):continue
                expected=weights.get('checkpoint_sha256',{})
                input_root=logical(inventory.parent.parent/'input_weights')
                for item in weights.get('files',[]):
                    p=logical(item.get('local_path',''));value=item.get('sha256','');size=item.get('size_bytes')
                    if (item.get('role')!='frozen_input' or item.get('generated') is not False
                            or item.get('backup_status')!='verified' or expected.get(item.get('task'))!=value
                            or not p.is_relative_to(input_root) or not p.is_relative_to(workspace)
                            or type(size) is not int or size<minimum_bytes or not _io_path(p).is_file()
                            or _io_path(p).stat().st_size!=size or len(value)!=64
                            or any(c not in '0123456789abcdef' for c in value)):continue
                    groups[value,size].add(p)
        except (OSError,ValueError,KeyError,TypeError):continue
    if selected and len(inventories)!=len(selected):
        raise ValueError('All explicitly selected inventories must be complete exact backups')
    return groups,inventories


def include_array_caches(workspace,roots,groups,minimum_bytes):
    """Only immutable, content-addressed x inputs read by vision.fit_worker.

    The caller explicitly scopes quiescent old probe folders. A cache cannot
    serve as evidence for another cache: every byte digest must already occur
    in the completed published-backup index.
    """
    index=set(groups);records=[]
    for root in roots:
        root=logical(root)
        if not root.is_relative_to(workspace) or not _io_path(root).is_dir():
            raise ValueError('Array cache root must stay inside the explicit workspace')
        for candidate in _io_path(root).glob('**/_arrays/x_*.npy'):
            path=logical(candidate)
            if not path.is_relative_to(root) or not re.fullmatch(r'x_[a-f0-9]{24}\.npy',path.name):continue
            size=_io_path(path).stat().st_size
            if size<minimum_bytes:continue
            with _io_path(path).open('rb') as stream:
                if stream.read(6)!=b'\x93NUMPY':continue
            value=digest(path);key=value,size
            if key not in index:continue
            groups[key].add(path);records.append(dict(path=str(path),bytes=size,sha256=value,
                scope='Immutable read-only linear-probe input; exact published terminal backup equivalent'))
    return records


def consolidate(workspace,output,*,apply=False,minimum_bytes=1024*1024,target_free_bytes=3*1024**3,
                array_cache_roots=(),include_frozen_inputs=False,inventory_paths=()):
    workspace,output=logical(workspace),logical(output)
    if not _io_path(workspace).is_dir() or not output.is_relative_to(workspace):raise ValueError('Explicit workspace and an in-workspace receipt required')
    if _io_path(output).exists():raise FileExistsError('Keep each storage-preservation receipt')
    if minimum_bytes<1:raise ValueError('Positive minimum size required')
    before=shutil.disk_usage(_io_path(workspace)).free
    groups,inventories=candidates(workspace,minimum_bytes,include_frozen_inputs,inventory_paths)
    caches=include_array_caches(workspace,array_cache_roots,groups,minimum_bytes)
    records=[];potential=0;changed=0;verified={}
    ordered=sorted(groups.items(),key=lambda row:row[0][1]*(len(row[1])-1),reverse=True)
    for (expected,size),paths in ordered:
        if len(paths)<2:continue
        paths=sorted(paths,key=lambda p:(-_io_path(p).stat().st_nlink,str(p)))
        canonical=None
        for p in paths:
            if digest(p)==expected:canonical=p;break
            records.append(dict(path=str(p),status='skipped_changed_bytes',expected_sha256=expected))
        if canonical is None:continue
        for p in paths:
            if p==canonical or os.path.samefile(_io_path(canonical),_io_path(p)):continue
            potential+=size
            record=dict(path=str(p),canonical=str(canonical),bytes=size,sha256=expected,status='proposed')
            if not apply:records.append(record);continue
            if shutil.disk_usage(_io_path(workspace)).free>=target_free_bytes:break
            temporary=p.with_name('.storage-link-'+uuid.uuid4().hex);created=False
            try:
                if not p.is_relative_to(workspace) or not canonical.is_relative_to(workspace):raise ValueError('Resolved path escaped workspace')
                if digest(p)!=expected or digest(canonical)!=expected:raise ValueError('Immutable bytes changed before consolidation')
                os.link(_io_path(canonical),_io_path(temporary));created=True
                if digest(temporary)!=expected:raise ValueError('Hardlink bytes differ')
                old_links=_io_path(p).stat().st_nlink
                os.replace(_io_path(temporary),_io_path(p));created=False
                if not os.path.samefile(_io_path(p),_io_path(canonical)) or digest(p)!=expected:raise ValueError('Final identity/hash verification failed')
                record.update(status='linked_and_hash_verified',prior_link_count=old_links);changed+=1
            except (OSError,ValueError) as exc:record.update(status='skipped_error',error=str(exc))
            finally:
                if created:_io_path(temporary).unlink()
            records.append(record)
        if apply and shutil.disk_usage(_io_path(workspace)).free>=target_free_bytes:break
    after=shutil.disk_usage(_io_path(workspace)).free
    result=dict(schema='immutable_backup_storage_preservation_v1',created_at=datetime.now(timezone.utc).isoformat(),
        mode='applied' if apply else 'preview',workspace=str(workspace),inventories=inventories,records=records,
        array_cache_roots=[str(logical(p)) for p in array_cache_roots],verified_array_cache_equivalents=caches,
        includes_verified_terminal_frozen_input_checkpoints=include_frozen_inputs,
        replaced_logical_files=changed,proposed_logical_duplicate_bytes=potential,free_bytes_before=before,free_bytes_after=after,
        measured_free_byte_change=after-before,logical_paths_removed=0,unique_payloads_removed=0,
        scope='SHA-identical completed artifact_backups, explicitly scoped immutable probe x arrays, and opt-in verified terminal frozen input checkpoints; every path retains its bytes. Future edits must create new versions.',
        code_sha256=digest(__file__))
    write_json(_io_path(output),result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--apply',action='store_true');p.add_argument('--minimum-bytes',type=int,default=1024*1024);p.add_argument('--target-free-bytes',type=int,default=3*1024**3)
    p.add_argument('--array-cache-root',type=Path,action='append',default=[],help='Explicit old, quiescent linear-probe input cache; never a working model')
    p.add_argument('--include-frozen-inputs',action='store_true',help='Opt in to SHA-verified, immutable input checkpoints in terminal backup inventories')
    p.add_argument('--inventory',type=Path,action='append',default=[],help='Limit to explicitly named completed exact-version inventories')
    a=p.parse_args();r=consolidate(a.workspace,a.output,apply=a.apply,minimum_bytes=a.minimum_bytes,target_free_bytes=a.target_free_bytes,array_cache_roots=a.array_cache_root,include_frozen_inputs=a.include_frozen_inputs,inventory_paths=a.inventory)
    print(json.dumps({n:r[n] for n in ('mode','replaced_logical_files','proposed_logical_duplicate_bytes','free_bytes_before','free_bytes_after','logical_paths_removed','unique_payloads_removed')}))
