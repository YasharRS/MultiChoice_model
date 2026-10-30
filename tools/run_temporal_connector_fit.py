"""One bounded temporal TRAIN worker beside the remaining shared-time fit."""
from __future__ import annotations
import argparse,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write


def main(a):
    root=ROOT.parent/'work/iterative_human_fit'/a.round_id;output=root/'temporal_connectors'/a.task
    phase=read(root/'bayesian_controller.json')
    if phase.get('part')!='b4' or phase.get('phase')!='monitoring_native_jobs_and_backups':raise ValueError('Start only in a fresh B4 CPU-free window')
    if read(root/'augmented_connectors'/a.task/'progress.json')['status']!='complete':raise ValueError('The same-task previous CPU fit must have ended')
    if output.exists():raise FileExistsError('Inspect or explicitly resume an existing temporal fit')
    output.mkdir(parents=True);marker=output/'controller.json';deadline=time.monotonic()+a.seconds+15
    proof=ROOT.parent/'work/kaggle_parallel_vision'/(a.round_id+'-noisy-train')/'verified_regional/comparison.json'
    if read(proof)['tasks'][a.task]['status']!='verified':raise ValueError('Verified regional TRAIN is required')
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    with (output/'worker.log').open('x') as stream:
        process=subprocess.Popen([sys.executable,'-u',str(ROOT/'tools/fit_temporal_connectors.py'),'--proof',str(proof),
            '--task',a.task,'--output',str(output),'--seconds',str(a.seconds)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        write(marker,dict(status='running',phase='regional_temporal_noisy_train_cv',pid=process.pid,max_owned_fit_processes=1))
        try:
            while process.poll() is None:
                phase=read(root/'bayesian_controller.json')
                if time.monotonic()>=deadline or phase.get('phase')=='verifying_full_native_banks_and_fitting_humans':
                    process.terminate();process.wait();write(marker,dict(status='partial',phase='budget_or_yield_to_human_fits',completed_folds_retained=True));return 2
                time.sleep(5)
            report=read(output/'comparison.json') if (output/'comparison.json').is_file() else {}
            write(marker,dict(status=report.get('status','needs_review'),phase='regional_temporal_noisy_train_cv',exit_code=process.returncode));return process.returncode
        finally:
            if process.poll() is None:process.terminate();process.wait()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);p.add_argument('--task',choices=('3class','4class'),required=True)
    p.add_argument('--seconds',type=int,default=1200);raise SystemExit(main(p.parse_args()))
