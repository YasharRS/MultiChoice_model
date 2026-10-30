"""Wait for audited TRAIN caches and a CPU-free Wang stage, then fit at most two workers."""
from __future__ import annotations
import argparse,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write


def cpu_window(controller,start_part):
    return (controller.get('status')=='running' and controller.get('part')==start_part and
        controller.get('phase')=='monitoring_native_jobs_and_backups') or (
        controller.get('status')=='needs_scientific_review' and
        controller.get('phase') in ('bounded_search_finished_requires_review','candidate_requires_full_noisy_repeated_confirmation'))


def main(a):
    root=ROOT.parent/'work/iterative_human_fit'/a.round_id/'augmented_connectors';root.mkdir(parents=True,exist_ok=True)
    marker=root/'controller.json';controller_path=root.parent/'bayesian_controller.json';started=time.monotonic()
    proof=ROOT.parent/'work/kaggle_parallel_vision'/(a.round_id+'-noisy-train')/'verified/comparison.json'
    while time.monotonic()-started<a.wait_seconds:
        controller=read(controller_path)
        if controller.get('status')=='needs_review':
            write(marker,dict(status='deferred',phase='native_search_needs_review',goal_complete=False));return 0
        if proof.is_file() and cpu_window(controller,a.start_part):break
        write(marker,dict(status='waiting',phase='awaiting_verified_train_and_cpu_window',wait_for=a.start_part,
            train_cache_ready=proof.is_file(),elapsed_seconds=time.monotonic()-started));time.sleep(20)
    else:raise TimeoutError('No CPU window and verified TRAIN cache; no fitting started')
    report=read(proof);tasks=[t for t in ('3class','4class') if report['tasks'].get(t,{}).get('status')=='verified']
    if not tasks:raise ValueError('No independently verified TRAIN task')
    processes=[];streams=[];deadline=time.monotonic()+a.fit_seconds+15
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    try:
        for task in tasks:
            destination=root/task
            if destination.exists():raise FileExistsError('Inspect existing local CV instead of duplicating workers')
            destination.mkdir();stream=(destination/'worker.log').open('x');streams.append(stream)
            processes.append(subprocess.Popen([sys.executable,'-u',str(ROOT/'tools/fit_augmented_connectors.py'),'--proof',str(proof),
                '--task',task,'--output',str(destination),'--seconds',str(a.fit_seconds)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT))
        write(marker,dict(status='running',phase='noisy_visual_train_cv',pids=[p.pid for p in processes],tasks=tasks,max_fit_processes=2))
        while any(p.poll() is None for p in processes):
            controller=read(controller_path)
            if time.monotonic()>=deadline or controller.get('phase')=='verifying_full_native_banks_and_fitting_humans':
                for process in processes:
                    if process.poll() is None:process.terminate()
                write(marker,dict(status='partial',phase='budget_or_yield_to_native_human_fits',completed_folds_retained=True));return 2
            time.sleep(5)
        codes=[p.returncode for p in processes]
        statuses={t:read(root/t/'comparison.json')['status'] for t in tasks if (root/t/'comparison.json').is_file()}
        status='needs_review' if any(codes) else 'complete' if len(statuses)==len(tasks) and all(s=='complete' for s in statuses.values()) else 'partial'
        write(marker,dict(status=status,phase='noisy_visual_train_cv_finished',exit_codes=codes,tasks=statuses,unavailable_tasks=sorted(set(('3class','4class'))-set(tasks))))
        return int(status!='complete')
    finally:
        for process in processes:
            if process.poll() is None:process.terminate()
            process.wait()
        for stream in streams:stream.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);p.add_argument('--start-part',default='b4')
    p.add_argument('--fit-seconds',type=int,default=1200);p.add_argument('--wait-seconds',type=int,default=7200)
    a=p.parse_args();root=ROOT.parent/'work/iterative_human_fit'/a.round_id/'augmented_connectors';root.mkdir(parents=True,exist_ok=True)
    lock=root/'controller.lock';descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(descriptor,str(os.getpid()).encode());os.close(descriptor)
        try:raise SystemExit(main(a))
        except Exception as exc:
            write(root/'controller.json',dict(status='needs_review',phase='stopped_without_retry',error=type(exc).__name__+': '+str(exc)));raise
    finally:
        if lock.is_file() and lock.read_text()==str(os.getpid()):lock.unlink()
