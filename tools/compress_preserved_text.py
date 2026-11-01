"""Preserve every byte/path while applying native NTFS compression to old text.

This never deletes files, changes JSON formatting or compresses directories.
An exclusive receipt prevents starting the same maintenance pass twice.
"""
from __future__ import annotations
import argparse,hashlib,json,shutil,subprocess,time
from pathlib import Path


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def run(workspace,output,target_free=3*1024**3):
    workspace=Path(workspace).resolve();output=Path(output).resolve()
    if not output.is_relative_to(workspace):raise ValueError('Receipt must remain in the workspace')
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as stream:json.dump(dict(status='starting'),stream)
    names=subprocess.run(['rg','--files','-g','*.json','-g','*.csv','-g','*.log','-g','*.txt',str(workspace)],
                         check=True,capture_output=True,text=True).stdout.splitlines()
    candidates=[]
    for name in names:
        path=Path(name).resolve()
        if (path.is_relative_to(workspace) and path!=output and path.name!='continuation.json'
                and path.stat().st_size>=8*1024**2):candidates.append(path)
    candidates.sort(key=lambda p:p.stat().st_size,reverse=True)
    started=time.monotonic();before=shutil.disk_usage(workspace).free
    result=dict(schema='byte_preserving_NTFS_text_compression_v1',status='running',workspace=str(workspace),
        free_bytes_before=before,target_free_bytes=target_free,records=[],logical_paths_removed=0,unique_payloads_removed=0)
    def save():
        result['free_bytes_after']=shutil.disk_usage(workspace).free
        result['elapsed_seconds']=time.monotonic()-started
        output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    for path in candidates:
        if shutil.disk_usage(workspace).free>=target_free:break
        initial=digest(path);size=path.stat().st_size
        call=subprocess.run(['compact.exe','/C','/I','/Q',str(path)],capture_output=True,text=True,timeout=120)
        final=digest(path)
        result['records'].append(dict(path=str(path),bytes=size,before_sha256=initial,after_sha256=final,
                                      returncode=call.returncode,content_verified=initial==final))
        save()
        if initial!=final:raise ValueError('Native compression changed a byte: '+str(path))
        if len(result['records'])%10==0:print(json.dumps(dict(files=len(result['records']),free_bytes=result['free_bytes_after'])),flush=True)
    result['status']='complete';save()
    return dict(status=result['status'],files=len(result['records']),free_bytes_before=before,
                free_bytes_after=result['free_bytes_after'],logical_paths_removed=0,unique_payloads_removed=0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.workspace,a.output)))
