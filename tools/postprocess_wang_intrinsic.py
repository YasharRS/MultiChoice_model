"""Wait for exact submitted jobs/backups, then verify and fit locally. No submissions."""
from __future__ import annotations
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write


def main(a):
    started=time.monotonic();jobs=read(a.jobs);output=a.state.parent/'verified';status_path=a.state.parent/'postprocess.json'
    def fit_pair(proof,part):
        environment=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
        processes=[];streams=[]
        for task in ('3class','4class'):
            destination=ROOT.parent/'work/iterative_human_fit'/jobs['round_id']/'cpu'/task/part
            if (destination/'result.json').is_file() and read(destination/'result.json').get('status')=='complete':continue
            destination.mkdir(parents=True,exist_ok=True);stream=(destination/'worker.log').open('w');streams.append(stream)
            benchmark=a.benchmark_root/task/'refined/human_benchmark.json'
            command=[str(a.python_fit),'-u',str(ROOT/'tools/fit_intrinsic_humans.py'),'--human-root',str(a.human_root),'--bank-proof',str(proof),
                '--task',task,'--output',str(destination),'--benchmark',str(benchmark),'--seconds','2700']
            if a.reference_stage and part==a.part:
                previous=ROOT.parent/'work/iterative_human_fit'/jobs['round_id']/'cpu'/task/a.reference_stage/'result.json'
                command+=['--reference-result',str(previous)]
            processes.append(subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env=environment))
        write(status_path,dict(status='running',phase='pooled_cv_'+part,pids=[p.pid for p in processes]))
        limits=time.monotonic()+2820
        try:
            while any(p.poll() is None for p in processes):
                if time.monotonic()>limits:
                    for p in processes:
                        if p.poll() is None:p.terminate()
                    raise TimeoutError('Local fit deadline; intermediate folds retained')
                time.sleep(5)
        finally:
            for stream in streams:stream.close()
        codes=[p.returncode for p in processes]
        if any(codes):
            write(status_path,dict(status='needs_review',phase='local_fit_'+part,exit_codes=codes));return False
        return True
    if a.reference_proof and not fit_pair(a.reference_proof,'full-reference'):return 2
    while time.monotonic()-started<a.seconds:
        state=read(a.state);entries=[state['jobs'].get(j['job'],{}) for j in jobs['jobs']]
        if any(e.get('status') in ('ERROR','CANCEL_ACKNOWLEDGED') for e in entries):
            write(status_path,dict(status='needs_review',phase='native_failure_no_retry'));return 2
        ready=all(e.get('status')=='COMPLETE' and e.get('version_number')==1 and e.get('ref')==j['kernel_slug'] for e,j in zip(entries,jobs['jobs']))
        if ready:
            inventories=[a.state.parent/'artifact_inventory'/(j['job']+'.json') for j in jobs['jobs']]
            ready=all(p.is_file() and read(p).get('backup_complete') for p in inventories)
        if ready:break
        write(status_path,dict(status='waiting',phase='exact_native_versions_and_full_backup',elapsed_seconds=time.monotonic()-started))
        time.sleep(30)
    else:
        write(status_path,dict(status='waiting_timeout',remote_jobs_unchanged=True));return 3
    if output.exists():
        if read(output/'comparison.json')['status']!='verified':raise ValueError('Existing invalid verification requires review')
    else:
        write(status_path,dict(status='running',phase='independent_raw_neural_verification'))
        collector='collect_robust_wang.py' if getattr(a,'collector','intrinsic')=='robust' else 'collect_wang_intrinsic.py'
        subprocess.run([str(a.python_fit),str(ROOT/'tools'/collector),'--jobs',str(a.jobs),'--state',str(a.state),'--output',str(output)],check=True)
    if a.wait_for_postprocess:
        while time.monotonic()-started<a.seconds:
            dependency=read(a.wait_for_postprocess)
            if dependency['status']=='complete':break
            if dependency['status'] in ('needs_review','waiting_timeout'):raise ValueError('Previous local stage needs review; no extra fit processes started')
            write(status_path,dict(status='waiting',phase='previous_local_fit_processes',dependency=str(a.wait_for_postprocess)));time.sleep(10)
        else:raise TimeoutError('Previous fitting stage did not finish in the observation window')
    if not fit_pair(output/'comparison.json',a.part):return 2
    write(status_path,dict(status='complete',phase='local_calibration_finished'));return 0


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','python-fit','human-root','benchmark-root'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--part',required=True);p.add_argument('--seconds',type=int,default=9000);p.add_argument('--reference-proof',type=Path)
    p.add_argument('--reference-stage');p.add_argument('--wait-for-postprocess',type=Path)
    p.add_argument('--collector',choices=('intrinsic','robust'),default='intrinsic');a=p.parse_args()
    try:raise SystemExit(main(a))
    except Exception as exc:
        write(a.state.parent/'postprocess.json',dict(status='needs_review',phase='stopped_without_retry',error=type(exc).__name__+': '+str(exc)));raise
