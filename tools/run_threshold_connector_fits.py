"""Use a fresh Wang GPU stage's CPU-free window for clean-TRAIN connector CV."""
from __future__ import annotations
import argparse,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write


def main(a):
    root=ROOT.parent/'work/iterative_human_fit'/a.round_id/'threshold_connectors';root.mkdir(parents=True,exist_ok=True)
    marker=root/'controller.json';started=time.monotonic()
    while time.monotonic()-started<6000:
        controller=read(root.parent/'bayesian_controller.json')
        if controller['status']!='running':
            write(marker,dict(status='deferred',phase='native_search_requires_review',goal_complete=False));return 0
        if controller.get('part')==a.start_part and controller['phase']=='monitoring_native_jobs_and_backups':break
        write(marker,dict(status='waiting',phase='avoiding_overlap_with_human_fit_processes',wait_for=a.start_part));time.sleep(20)
    else:raise TimeoutError('No fresh GPU-stage CPU window; no fitting started')
    proof=ROOT.parent/'work/kaggle_parallel_vision'/(a.round_id+'-vision-thresholds')/'verified/comparison.json'
    if read(proof)['status']!='verified':raise ValueError('Threshold cache is not independently verified')
    processes=[];streams=[];limit=time.monotonic()+1250
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    try:
        for task in ('3class','4class'):
            destination=root/task
            if destination.exists():raise FileExistsError('Existing connector run must be reviewed, not duplicated')
            destination.mkdir();stream=(destination/'worker.log').open('w');streams.append(stream)
            processes.append(subprocess.Popen([sys.executable,'-u',str(ROOT/'tools/fit_threshold_connectors.py'),'--proof',str(proof),
                '--task',task,'--output',str(destination),'--seconds','1200'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT))
        write(marker,dict(status='running',phase='clean_visual_train_only',pids=[p.pid for p in processes],max_fit_processes=2))
        while any(p.poll() is None for p in processes):
            controller=read(root.parent/'bayesian_controller.json')
            if time.monotonic()>=limit or controller['phase']=='verifying_full_native_banks_and_fitting_humans':
                for process in processes:
                    if process.poll() is None:process.terminate()
                write(marker,dict(status='partial',phase='budget_or_yield_to_human_fits',completed_folds_retained=True));return 2
            time.sleep(5)
        codes=[p.returncode for p in processes]
        statuses={task:read(root/task/'comparison.json')['status'] for task in ('3class','4class') if (root/task/'comparison.json').is_file()}
        status='needs_review' if any(codes) else 'complete' if len(statuses)==2 and all(s=='complete' for s in statuses.values()) else 'partial'
        write(marker,dict(status=status,phase='clean_train_cv_finished',exit_codes=codes,tasks=statuses));return int(status!='complete')
    finally:
        for process in processes:
            if process.poll() is None:process.terminate()
        for stream in streams:stream.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);p.add_argument('--start-part',default='b2')
    raise SystemExit(main(p.parse_args()))
