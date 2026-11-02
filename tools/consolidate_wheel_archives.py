"""Hardlink exact duplicate wheel archives; preserve every path and payload.

Only pre-inventoried .whl files inside work or repo/dist are eligible. Installed
environments, research arrays, human files, checkpoints and ZIPs are excluded.
"""
from __future__ import annotations
import argparse,os,shutil,sys,uuid
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from tools.consolidate_immutable_artifacts import logical,digest
from tools.vision_artifacts import _io_path
from tools.kaggle_parallel_vision import write_json


def consolidate(preview,output):
    preview,output=logical(preview),logical(output)
    roots=[logical(ROOT.parent/'work'),logical(ROOT/'dist')]
    if output.exists() or not output.is_relative_to(roots[0]):raise ValueError('A fresh work receipt is required')
    old=read(preview);before=shutil.disk_usage(roots[0]).free;records=[]
    for group in old['groups_by_hash']:
        paths=[logical(p) for p in group['paths']]
        if not all(p.suffix.lower()=='.whl' for p in paths):continue
        if not all(any(p.is_relative_to(root) for root in roots) and not _io_path(p).is_symlink() for p in paths):
            raise ValueError('A resolved wheel path escaped explicit roots')
        paths.sort(key=lambda p:(-_io_path(p).stat().st_nlink,str(p)));canonical=paths[0]
        expected=group['sha256'];size=group['bytes']
        if _io_path(canonical).stat().st_size!=size or digest(canonical)!=expected:raise ValueError('Canonical archive changed')
        for path in paths[1:]:
            if os.path.samefile(_io_path(path),_io_path(canonical)):continue
            if _io_path(path).stat().st_size!=size or digest(path)!=expected or digest(canonical)!=expected:
                raise ValueError('Archive bytes changed before atomic consolidation')
            temporary=path.with_name('.wheel-storage-'+uuid.uuid4().hex)
            if not any(temporary.is_relative_to(root) for root in roots):raise ValueError('Temporary path escaped roots')
            created=False
            try:
                os.link(_io_path(canonical),_io_path(temporary));created=True
                if digest(temporary)!=expected:raise ValueError('Temporary hardlink differs')
                os.replace(_io_path(temporary),_io_path(path));created=False
                if not os.path.samefile(_io_path(path),_io_path(canonical)) or digest(path)!=expected:
                    raise ValueError('Atomic replacement verification failed')
                records.append(dict(path=str(path),canonical=str(canonical),sha256=expected,bytes=size,status='linked_and_verified'))
            finally:
                if created:_io_path(temporary).unlink()
    after=shutil.disk_usage(roots[0]).free
    receipt=dict(schema='immutable_wheel_archive_consolidation_v1',status='verified',recorded_at=datetime.now(timezone.utc).isoformat(),
        preview=dict(path=str(preview),sha256=digest(preview)),allowed_roots=[str(r) for r in roots],records=records,
        replaced_logical_files=len(records),free_bytes_before=before,free_bytes_after=after,measured_free_byte_change=after-before,
        logical_paths_removed=0,unique_payloads_removed=0,installed_environments_changed=False,
        human_files_or_checkpoints_changed=False,ZIPs_changed=False,code_sha256=sha(__file__))
    write_json(output,receipt);return receipt


if __name__=='__main__':
    import json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--preview',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=consolidate(a.preview,a.output)
    print(json.dumps({k:r[k] for k in ('status','replaced_logical_files','measured_free_byte_change','free_bytes_after','logical_paths_removed','unique_payloads_removed')}))
