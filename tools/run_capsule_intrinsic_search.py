"""Bounded intrinsic optimization on fixed robust evidence; never retry a push.

Wait for the submitted first batch, complete eight six-dimensional Sobol points,
then at most sixteen Bayesian points. Preserve and verify actual full-neuron
results before fitting human responses locally and proposing the next batch.
"""
from __future__ import annotations
import argparse,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read
from tools.run_wang_intrinsic_search import Search


class CapsuleSearch(Search):
    def __init__(self,args):
        super().__init__(args)
        self.prefix=getattr(args,'prefix','intrinsic')
        self.status=self.root/('capsule_intrinsic_controller.json' if self.prefix=='intrinsic' else self.prefix+'_controller.json')

    def submit_new(self,part,history,index,sobol=False):
        jobs,state=self.paths(part)
        if jobs.parent.exists() or state.exists():raise FileExistsError('Prepared/submitted stage exists; inspect instead of retrying')
        logs=self.root/'capsule_controller_logs'/part;self.stamp('proposing_actual_intrinsic_parameters',part=part,history=history)
        arguments=['--round-id',self.a.round_id,'--part',part,'--bank',self.a.bank/'manifest.json',
            '--prior-comparison',self.a.intrinsic_comparison,'--count',str(getattr(self.a,'proposal_count',4)),'--start',str(index)]
        if not sobol:arguments+=['--history',*history]
        if getattr(self.a,'sensory_spec',None):arguments+=['--sensory-spec',self.a.sensory_spec]
        if getattr(self.a,'profiled_history',None):arguments+=['--profiled-history',self.a.profiled_history]
        self.command(self.a.cpu_python,'propose_capsule_intrinsic.py',*arguments,log=logs/'propose.log',timeout=300)
        self.command(self.a.wang_python,'build_robust_wang_jobs.py','--round-id',self.a.round_id,'--source-round',self.a.source_round,
            '--part',part,'--proposals',self.root/('proposals_'+part+'.json'),'--bank',self.a.bank,
            '--intrinsic-comparison',self.a.intrinsic_comparison,'--human-root',self.a.human_root,'--cpu-gate',self.a.cpu_gate,
            *(['--private-bundle-inputs'] if getattr(self.a,'private_bundle_inputs',False) else []),
            log=logs/'build.log',timeout=600)
        if getattr(self.a,'private_bundle_inputs',False):
            self.command(self.a.api_python,'upload_private_wang_bundles.py','--jobs',jobs,'--state-root',state.parent/'source_uploads',log=logs/'source_upload.log',timeout=600)
        self.command(self.a.api_python,'kaggle_parallel_vision.py','--jobs',jobs,'--state',state,'--action','preflight',log=logs/'preflight.log',timeout=240)
        self.stamp('submitting_once',part=part,history=history)
        self.command(self.a.api_python,'kaggle_parallel_vision.py','--jobs',jobs,'--state',state,'--action','submit',log=logs/'submit.log',timeout=240)
        self.stamp('monitoring_exact_versions_and_all_backups',part=part,history=history)
        self.command(self.a.api_python,'monitor_bridge_comparison.py','--jobs',jobs,'--state',state,'--interval','60','--max-seconds','5400',log=logs/'monitor.log',timeout=5700)
        self.stamp('independent_native_verification_and_human_cv',part=part,history=history)
        self.command(self.a.wang_python,'postprocess_wang_intrinsic.py','--jobs',jobs,'--state',state,'--part',part,'--collector','robust',
            '--python-fit',self.a.cpu_python,'--human-root',self.a.human_root,'--benchmark-root',self.a.benchmark_root,
            '--reference-stage',getattr(self.a,'reference_stage',self.prefix+'-s1'),'--seconds','7200',log=logs/'postprocess.log',timeout=7500)
        if not self.completed(part):raise ValueError('Stage lacks exact native/backup/CV completion evidence')

    def main(self):
        self.wait(self.prefix+'-s1');history=[self.prefix+'-s1']
        self.submit_new(self.prefix+'-s2',history,4,sobol=True);history.append(self.prefix+'-s2')
        for number in range(getattr(self.a,'bayes_batches',4)):
            if time.monotonic()-self.started>self.a.max_seconds:raise TimeoutError('Controller observation limit; remote jobs unchanged')
            part=self.prefix+'-b'+str(number+1);self.submit_new(part,history,number*4);history.append(part)
            ready=[task for task in ('3class','4class') if read(self.root/'cpu'/task/part/'result.json').get('initial_criteria_met')]
            if ready:
                self.stamp('candidate_requires_full_noisy_repeated_confirmation',status='needs_scientific_review',history=history,tasks=ready)
                return 0
        self.stamp('bounded_intrinsic_search_finished',status='needs_scientific_review',history=history)
        return 0


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('round-id','source-round'):p.add_argument('--'+name,required=True)
    for name in ('api-python','cpu-python','wang-python','human-root','benchmark-root','cpu-gate','bank','intrinsic-comparison'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--max-seconds',type=int,default=21600);p.add_argument('--prefix',default='intrinsic');p.add_argument('--bayes-batches',type=int,default=4);p.add_argument('--sensory-spec',type=Path);p.add_argument('--private-bundle-inputs',action='store_true')
    a=p.parse_args()
    if not 0<=a.bayes_batches<=4 or not a.prefix or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in a.prefix):p.error('Invalid immutable prefix or Bayesian batch limit')
    runner=CapsuleSearch(a)
    lock=runner.status.with_suffix('.lock');descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(descriptor,str(os.getpid()).encode());os.close(descriptor)
        try:raise SystemExit(runner.main())
        except Exception as exc:
            runner.stamp('stopped_without_retry',status='needs_review',error=type(exc).__name__+': '+str(exc));raise
    finally:
        if lock.is_file() and lock.read_text()==str(os.getpid()):lock.unlink()
