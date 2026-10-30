"""Wait for full TRAIN proof and a Wang CPU window; never submit remote jobs."""
from __future__ import annotations
import argparse,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write


def cpu_window(value):
    return (value.get('status')=='running' and value.get('phase')=='monitoring_exact_versions_and_all_backups') or value.get('status')=='needs_scientific_review'


def main(a):
    root=ROOT.parent/'work/iterative_human_fit'/a.round_id/'activation_connectors';root.mkdir(parents=True,exist_ok=True);marker=root/'controller.json'
    controller=root.parent/'capsule_intrinsic_controller.json';proof=ROOT.parent/'work/kaggle_parallel_vision'/(a.round_id+'-activation-train')/'verified/comparison.json';started=time.monotonic()
    try:
        while time.monotonic()-started<a.wait_seconds:
            value=read(controller)
            if value.get('status')=='needs_review':write(marker,dict(status='deferred',phase='intrinsic_search_needs_review'));return 0
            if proof.exists() and read(proof)['status']=='verified' and cpu_window(value):break
            write(marker,dict(status='waiting',phase='verified_full_train_and_cpu_window',proof_ready=proof.exists(),elapsed_seconds=time.monotonic()-started));time.sleep(20)
        else:raise TimeoutError('Observation timeout; no fitting or remote retry issued')
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1');streams=[];processes=[]
        try:
            for task in ('3class','4class'):
                folder=root/task
                if folder.exists():raise FileExistsError('Inspect an existing local fit instead of duplicating workers')
                folder.mkdir();stream=(folder/'worker.log').open('x');streams.append(stream)
                processes.append(subprocess.Popen([sys.executable,'-u',str(ROOT/'tools/fit_activation_connectors.py'),'--proof',str(proof),'--task',task,
                    '--output',str(folder),'--seconds',str(a.fit_seconds)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT))
            write(marker,dict(status='running',phase='activation_mean_loss_train_cv',pids=[p.pid for p in processes],max_fit_processes=2));deadline=time.monotonic()+a.fit_seconds+60
            while any(p.poll() is None for p in processes):
                if time.monotonic()>=deadline:raise TimeoutError('Local TRAIN fit wall limit; completed folds/models retained')
                time.sleep(5)
            if any(p.returncode for p in processes):raise RuntimeError('TRAIN fit failed; retained logs need review')
        finally:
            for p in processes:
                if p.poll() is None:p.terminate();p.wait()
            for stream in streams:stream.close()
        statuses={t:read(root/t/'comparison.json')['status'] for t in ('3class','4class')}
        write(marker,dict(status='complete' if all(s=='complete' for s in statuses.values()) else 'partial',phase='activation_train_cv_finished',tasks=statuses,human_fitted=False));return 0
    except Exception as exc:
        write(marker,dict(status='needs_review',phase='stopped_without_retry',error=type(exc).__name__+': '+str(exc)));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);p.add_argument('--wait-seconds',type=int,default=21600);p.add_argument('--fit-seconds',type=int,default=1200)
    a=p.parse_args();root=ROOT.parent/'work/iterative_human_fit'/a.round_id/'activation_connectors';root.mkdir(parents=True,exist_ok=True)
    lock=root/'controller.lock';descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(descriptor,str(os.getpid()).encode());os.close(descriptor);raise SystemExit(main(a))
    finally:
        if lock.is_file() and lock.read_text()==str(os.getpid()):lock.unlink()
