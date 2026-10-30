"""Continue authorized native Wang optimization, without retrying submissions.

Wait for the current verified bank/local fits, then propose distinct Bayesian
circuits, submit once, preserve every output, independently verify and fit.
Neither a search-stage completion nor acceptance on its subset completes the
human-model goal: full noisy/repeated confirmation remains separate.
"""
from __future__ import annotations
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha


class Search:
    def __init__(self,args):
        self.a=args;self.root=ROOT.parent/'work/iterative_human_fit'/args.round_id
        self.status=self.root/'bayesian_controller.json';self.started=time.monotonic()
        self.environment=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')

    def stamp(self,phase,status='running',**detail):
        write(self.status,dict(status=status,phase=phase,round_id=self.a.round_id,elapsed_seconds=time.monotonic()-self.started,
            variant='extended_runtime_v2',goal_complete=False,**detail))

    def paths(self,part):
        run=self.a.round_id+'-'+part
        return ROOT/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json',ROOT.parent/'work/kaggle_parallel_vision'/run/'deployment.json'

    def command(self,python,name,*arguments,log,timeout=7200):
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('x',encoding='utf-8') as stream:
            result=subprocess.run([str(python),'-u',str(ROOT/'tools'/name),*map(str,arguments)],cwd=ROOT,
                env=self.environment,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout)
        if result.returncode:raise RuntimeError(f'{name} exited {result.returncode}; retained {log}; no automatic retry')

    def completed(self,part):
        jobs,state=self.paths(part);manifest=read(jobs);deployment=read(state)
        if deployment['run_id']!=manifest['run_id']:raise ValueError('Deployment/manifest identity differs')
        for job in manifest['jobs']:
            actual=deployment['jobs'][job['job']]
            if actual.get('status') in ('ERROR','CANCELLED','CANCEL_ACKNOWLEDGED'):raise ValueError('A native stage failed; inspect before any new proposals')
            if actual.get('status')!='COMPLETE':return False
            if actual.get('ref')!=job['kernel_slug'] or actual.get('version_number')!=1:raise ValueError('Not the exact submitted version')
            p=state.parent/'artifact_inventory'/(job['job']+'.json')
            if not p.is_file():return False
            inventory=read(p)
            if not inventory.get('backup_complete'):return False
            if inventory['ref']!=job['kernel_slug'] or inventory['version_number']!=1:raise ValueError('Artifact identity differs')
        marker=state.parent/'postprocess.json'
        if not marker.is_file():return False
        post=read(marker)
        if post['status'] in ('needs_review','waiting_timeout'):raise ValueError('Current local postprocessing needs review')
        if post['status']!='complete':return False
        proof=state.parent/'verified/comparison.json'
        if read(proof)['status']!='verified':raise ValueError('Unverified native bank cannot enter optimization history')
        for task in ('3class','4class'):
            fitted=read(self.root/'cpu'/task/part/'result.json')
            if fitted['status'] not in ('complete','no_fittable_circuit_candidate'):raise ValueError('Previous local fitting is incomplete')
            if fitted.get('bank_sha256',sha(proof))!=sha(proof):raise ValueError('Previous native/fit provenance differs')
        return True

    def wait(self,part):
        while not self.completed(part):
            self.stamp('waiting_for_existing_stage',part=part)
            if time.monotonic()-self.started>self.a.max_seconds:raise TimeoutError('Controller observation limit; remote jobs unchanged')
            time.sleep(20)

    def submit_new(self,part,history,index):
        jobs,state=self.paths(part)
        # A prepared directory, unknown push response or existing version must
        # be inspected, never silently reused/rebuilt/resubmitted by this loop.
        if jobs.parent.exists() or state.exists():raise FileExistsError('Stage already prepared or submitted; no automatic resubmission')
        logs=self.root/'controller_logs'/part;self.stamp('proposing_measured_cv_candidates',part=part)
        self.command(self.a.cpu_python,'propose_wang_intrinsic.py','--round-id',self.a.round_id,'--parts',*history,
            '--next-part',part,'--count','4','--start-index',index,'--variant','extended_runtime_v2',log=logs/'propose.log',timeout=300)
        self.stamp('preparing_immutable_gpu_sources',part=part)
        self.command(self.a.wang_python,'build_wang_intrinsic_jobs.py','--round-id',self.a.round_id,'--part',part,
            '--proposals',self.root/('proposals_'+part+'.json'),'--selection-root',self.a.selection_root,
            '--human-root',self.a.human_root,'--cpu-gate',self.a.cpu_gate,'--variant','extended_runtime_v2',log=logs/'build.log',timeout=600)
        self.command(self.a.api_python,'kaggle_parallel_vision.py','--jobs',jobs,'--state',state,'--action','preflight',log=logs/'preflight.log',timeout=240)
        self.stamp('submitting_once',part=part)
        self.command(self.a.api_python,'kaggle_parallel_vision.py','--jobs',jobs,'--state',state,'--action','submit',log=logs/'submit.log',timeout=240)
        self.stamp('monitoring_native_jobs_and_backups',part=part)
        self.command(self.a.api_python,'monitor_bridge_comparison.py','--jobs',jobs,'--state',state,'--interval','60','--max-seconds','5400',log=logs/'monitor.log',timeout=5700)
        self.stamp('verifying_full_native_banks_and_fitting_humans',part=part)
        self.command(self.a.wang_python,'postprocess_wang_intrinsic.py','--jobs',jobs,'--state',state,
            '--part',part,'--python-fit',self.a.cpu_python,'--human-root',self.a.human_root,
            '--benchmark-root',self.a.benchmark_root,'--reference-stage','s1','--seconds','7200',log=logs/'postprocess.log',timeout=7500)
        if not self.completed(part):raise ValueError('Stage returned before exact coverage/backup/fit proof')

    def main(self):
        self.wait(self.a.history[-1]);history=list(self.a.history)
        for number in range(self.a.batches):
            index=self.a.start_index+number*4;part='b'+str(index//4+1)
            if time.monotonic()-self.started>self.a.max_seconds:raise TimeoutError('Local controller observation limit')
            self.submit_new(part,history,index);history.append(part)
            ready=[]
            for task in ('3class','4class'):
                r=read(self.root/'cpu'/task/part/'result.json')
                if r.get('initial_criteria_met'):ready.append(task)
            if ready:
                self.stamp('candidate_requires_full_noisy_repeated_confirmation',status='needs_scientific_review',history=history,tasks=ready)
                return 0
        self.stamp('bounded_search_finished_requires_review',status='needs_scientific_review',history=history)
        return 0


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--round-id',required=True);p.add_argument('--history',nargs='+',default=['s1','s2'])
    for key in ('api-python','cpu-python','wang-python','human-root','benchmark-root','selection-root','cpu-gate'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--batches',type=int,default=4);p.add_argument('--start-index',type=int,default=0);p.add_argument('--max-seconds',type=int,default=21600)
    a=p.parse_args()
    if not 1<=a.batches<=4 or a.start_index<0 or a.start_index+a.batches*4>16:p.error('At most sixteen Bayesian proposals in four-candidate batches')
    runner=Search(a);lock=runner.root/'bayesian_controller.lock'
    descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(descriptor,str(os.getpid()).encode());os.close(descriptor)
        try:raise SystemExit(runner.main())
        except Exception as exc:
            runner.stamp('stopped_without_retry',status='needs_review',error=type(exc).__name__+': '+str(exc));raise
    finally:
        if lock.is_file() and lock.read_text()==str(os.getpid()):lock.unlink()
