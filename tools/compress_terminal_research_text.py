"""Losslessly compress old terminal model-output text; retain every byte/path."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,os,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.vision_artifacts import _io_path
from tools.kaggle_parallel_vision import write_json
from tools.compress_immutable_numpy_backups import allocated


def logical(path):
    value=str(path)
    if value.startswith('\\\\?\\'):value=value[4:]
    return Path(value).resolve()


def digest(path):
    with _io_path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def run(output,target):
    work=ROOT.parent/'work';allowed=(work/'kaggle_parallel_vision').resolve();output=Path(output).resolve()
    if os.name!='nt' or output.exists() or not output.is_relative_to(work):
        raise ValueError('Fresh explicit in-workspace Windows receipt required')
    pending=[];proofs=[];seen=set();records=[];long_paths=[];tick=time.monotonic();before=shutil.disk_usage(work).free
    terminal={'COMPLETE','ERROR','CANCEL_ACKNOWLEDGED','CANCELED','CANCELLED'}
    for root in allowed.iterdir():
        if not root.is_dir():continue
        state=root/'deployment.json'
        if not state.is_file():continue
        d=json.loads(state.read_text(encoding='utf-8-sig'));jobs=[v for v in d.get('jobs',{}).values() if v.get('version_number')]
        if not jobs or any(j.get('status') not in terminal for j in jobs):continue
        state_hash=digest(state);proofs.append(dict(path=str(state),sha256=state_hash))
        for directory,dirs,names in os.walk(_io_path(root)):
            dirs[:]=[n for n in dirs if n not in {'__pycache__','.git','wheelhouse'}]
            for name in names:
                path=logical(Path(directory)/name)
                if (not path.is_relative_to(root.resolve()) or not path.is_relative_to(allowed)
                        or path.suffix.lower() not in {'.json','.jsonl','.csv','.log','.txt'}
                        or path.name=='continuation.json' or _io_path(path).is_symlink()):continue
                stat=_io_path(path).stat()
                if stat.st_size<128*1024 or stat.st_file_attributes&0x800 or stat.st_ino in seen:continue
                if len(str(path))>=240:
                    long_paths.append(str(path));continue
                seen.add(stat.st_ino);pending.append((stat.st_size,path,state,state_hash))
    result=dict(schema='lossless_terminal_research_text_compression_v29',status='running',pid=os.getpid(),
        recorded_at=datetime.now(timezone.utc).isoformat(),allowed_root=str(allowed),terminal_states=proofs,
        target_free_bytes=target,free_before_bytes=before,records=records,logical_paths_removed=0,unique_payloads_removed=0,
        long_paths_not_sent_to_legacy_compact=long_paths,
        raw_human_files_or_environments_touched=False,source_sha256=digest(__file__))
    write_json(output,result)
    for size,path,state,state_hash in sorted(pending,key=lambda row:row[0],reverse=True):
        if shutil.disk_usage(work).free>=target:break
        if digest(state)!=state_hash:raise ValueError('A terminal deployment changed; stop this maintenance pass')
        old=digest(path);old_allocation=allocated(path)
        process=subprocess.run(['compact.exe','/C','/I','/Q','/F',str(path)],capture_output=True,text=True,timeout=120)
        new=digest(path)
        if old!=new or _io_path(path).stat().st_size!=size:raise ValueError('A logical content byte changed during compression')
        records.append(dict(path=str(path),logical_bytes=size,before_sha256=old,after_sha256=new,
            allocated_before=old_allocation,allocated_after=allocated(path),returncode=process.returncode,content_verified=True))
        result.update(free_after_bytes=shutil.disk_usage(work).free,wall_seconds=time.monotonic()-tick)
        write_json(output,result)
        if process.returncode:
            raise RuntimeError('Compression failed with unchanged content; inspect the saved record, never loop unchanged failures')
        if len(records)%10==0:print(json.dumps(dict(files=len(records),free_bytes=result['free_after_bytes'])),flush=True)
    result.update(status='complete',free_after_bytes=shutil.disk_usage(work).free,
        allocated_bytes_reclaimed=sum(v['allocated_before']-v['allocated_after'] for v in records),wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--target-free',type=int,required=True);a=p.parse_args();r=run(a.output,a.target_free)
    print(json.dumps({n:r[n] for n in ('status','free_before_bytes','free_after_bytes','allocated_bytes_reclaimed','logical_paths_removed','unique_payloads_removed')}))
