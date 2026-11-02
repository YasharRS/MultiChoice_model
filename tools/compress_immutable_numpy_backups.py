"""Lossless NTFS compression of SHA-verified terminal NPY artifacts.

Every logical byte, path and checksum remains unchanged. Only filesystem
allocation changes; installed environments, humans and checkpoints excluded.
"""
import argparse,ctypes,json,os,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.consolidate_immutable_artifacts import candidates,logical,digest
from tools.vision_artifacts import _io_path
from tools.kaggle_parallel_vision import write_json


def allocated(path):
    kernel=ctypes.WinDLL('kernel32',use_last_error=True);f=kernel.GetCompressedFileSizeW
    f.argtypes=[ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_ulong)];f.restype=ctypes.c_ulong
    hi=ctypes.c_ulong();lo=f(str(_io_path(path)),ctypes.byref(hi))
    if lo==0xffffffff and ctypes.get_last_error():raise ctypes.WinError(ctypes.get_last_error())
    return (hi.value<<32)|lo


def compress(workspace,output,target):
    workspace,output=logical(workspace),logical(output)
    if os.name!='nt' or output.exists() or not output.is_relative_to(workspace):raise ValueError('Fresh explicit Windows workspace receipt required')
    groups,proof=candidates(workspace,20*1024**2);records=[];seen=set();before=shutil.disk_usage(workspace).free
    result=dict(schema='lossless_NTFS_terminal_numpy_storage_v1',status='in_progress',created_at=datetime.now(timezone.utc).isoformat(),
        workspace=str(workspace),terminal_inventories=proof,records=records,logical_paths_removed=0,unique_payloads_removed=0,
        logical_bytes_changed=False,installed_environments_or_humans_changed=False,free_bytes_before=before,code_sha256=digest(__file__))
    for (expected,size),paths in sorted(groups.items(),key=lambda row:row[0][1],reverse=True):
        for path in paths:
            if shutil.disk_usage(workspace).free>=target:break
            stat=_io_path(path).stat()
            if path.suffix.lower()!='.npy' or not path.is_relative_to(workspace) or stat.st_ino in seen or stat.st_file_attributes&0x800:continue
            seen.add(stat.st_ino)
            if digest(path)!=expected:raise ValueError('Terminal artifact hash changed')
            old=allocated(path)
            proc=subprocess.run(['compact.exe','/C','/I','/Q','/F',str(_io_path(path))],capture_output=True,text=True,timeout=120)
            if digest(path)!=expected or _io_path(path).stat().st_size!=size:raise ValueError('Lossless storage verification failed')
            new=allocated(path);records.append(dict(path=str(path),sha256=expected,logical_bytes=size,allocated_before=old,allocated_after=new,
                reclaimed_bytes=old-new,command_returncode=proc.returncode,status='logical_hash_verified'))
            write_json(output,result)
        if shutil.disk_usage(workspace).free>=target:break
    result.update(status='verified',free_bytes_after=shutil.disk_usage(workspace).free,allocated_bytes_reclaimed=sum(r['reclaimed_bytes'] for r in records))
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--target-free-bytes',type=int,default=3500000000);a=p.parse_args()
    r=compress(a.workspace,a.output,a.target_free_bytes)
    print(json.dumps({k:r[k] for k in ('status','allocated_bytes_reclaimed','free_bytes_before','free_bytes_after','logical_bytes_changed')}))
