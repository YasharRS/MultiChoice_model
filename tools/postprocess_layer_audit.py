"""Verify exact published layer audit, then use at most two shared CPU fit slots."""
from __future__ import annotations
import argparse,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write


def main(a):
    job=read(a.jobs)['jobs'][0];marker=a.state.parent/'postprocess.json';started=time.monotonic();verified=a.state.parent/'verified'
    try:
        while time.monotonic()-started<a.seconds:
            saved=read(a.state)['jobs'][job['job']];p=a.state.parent/'artifact_inventory'/(job['job']+'.json')
            if saved.get('status') in ('ERROR','CANCEL_ACKNOWLEDGED'):raise ValueError('Layer job failed; retain files and inspect before any retry')
            if saved.get('status')=='COMPLETE' and saved.get('ref')==job['kernel_slug'] and saved.get('version_number')==1 and p.is_file() and read(p).get('backup_complete'):break
            write(marker,dict(status='waiting',phase='exact_layer_version_and_full_backup',elapsed_seconds=time.monotonic()-started));time.sleep(20)
        else:raise TimeoutError('Layer audit observation limit; remote job unchanged')
        if verified.exists():raise FileExistsError('Inspect an existing layer verification')
        write(marker,dict(status='running',phase='independent_layer_feature_verification',kind=a.kind))
        collector='collect_layer_audit.py' if a.kind=='layers' else 'collect_excitability.py'
        destination='layer_probes' if a.kind=='layers' else 'excitability_probes'
        with (a.state.parent/'verify.log').open('x') as stream:
            subprocess.run([sys.executable,str(ROOT/'tools'/collector),'--jobs',str(a.jobs),'--state',str(a.state),'--output',str(verified)],
                stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=900)
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1');processes=[];streams=[]
        try:
            for task in job['tasks']:
                folder=ROOT.parent/'work/iterative_human_fit'/job['round_id']/destination/task;folder.mkdir(parents=True,exist_ok=True)
                stream=(folder/'worker.log').open('x');streams.append(stream)
                command=[sys.executable,'-u',str(ROOT/'tools/probe_layer_information.py'),'--proof',str(verified/'comparison.json'),
                    '--task',task,'--output',str(folder),'--seconds','900']
                if a.kind=='excitability':command+=['--prefixes','30']
                processes.append(subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT))
            write(marker,dict(status='running',phase='source_grouped_layer_probes',pids=[p.pid for p in processes],shared_cpu_fit_slots=2))
            deadline=time.monotonic()+2880
            while any(p.poll() is None for p in processes):
                if time.monotonic()>=deadline:raise TimeoutError('Local layer probe queue limit; completed folds retained')
                time.sleep(5)
            if any(p.returncode for p in processes):raise RuntimeError('A layer probe failed; inspect retained logs')
        finally:
            for p in processes:
                if p.poll() is None:p.terminate();p.wait()
            for stream in streams:stream.close()
        statuses={task:read(ROOT.parent/'work/iterative_human_fit'/job['round_id']/destination/task/'comparison.json')['status'] for task in job['tasks']}
        write(marker,dict(status='complete' if all(s=='complete' for s in statuses.values()) else 'partial',phase='layer_diagnostics_finished',tasks=statuses,human_fitted=False));return 0
    except Exception as exc:
        write(marker,dict(status='needs_review',phase='stopped_without_retry',error=type(exc).__name__+': '+str(exc)));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--jobs',type=Path,required=True);p.add_argument('--state',type=Path,required=True)
    p.add_argument('--seconds',type=int,default=7200);p.add_argument('--kind',choices=('layers','excitability'),default='layers');raise SystemExit(main(p.parse_args()))
