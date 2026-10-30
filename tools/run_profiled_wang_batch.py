"""One actual intrinsic Bayesian batch with causal readout nuisance profiling.

No retry or further batch is automatic. Full native dynamics, complete backup
and independent verification precede any local behavioral calibration.
"""
from __future__ import annotations
import argparse,os,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.run_capsule_intrinsic_search import CapsuleSearch
from behavioral.pilot.common import read,write


def main(a):
    if a.proposal_count not in (1,2) or not a.history:raise ValueError('One bounded batch of at most two new circuits per task')
    runner=CapsuleSearch(a);lock=runner.status.with_suffix('.lock')
    descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(descriptor,str(os.getpid()).encode());os.close(descriptor)
    try:
        for part in a.history:
            if not runner.completed(part):raise ValueError('Earlier native stage is incomplete')
        runner.submit_new(a.part,a.history,0)
        jobs,state=runner.paths(a.part);gated=runner.root/('gated_readouts_'+a.part);proof=gated/'comparison.json'
        logs=runner.root/'capsule_controller_logs'/a.part
        runner.stamp('deriving_identical_causal_readout_grid',part=a.part)
        runner.command(a.cpu_python,'build_gated_readout_bank.py','--jobs',jobs,'--state',state,
            '--proof',state.parent/'verified/comparison.json','--output',gated,log=logs/'gated_derivation.log',timeout=600)
        runner.stamp('converged_profiled_human_cv',part=a.part)
        def fit(task):
            runner.command(a.cpu_python,'fit_intrinsic_humans.py','--human-root',a.human_root,'--bank-proof',proof,'--task',task,
                '--output',runner.root/'cpu'/task/(a.part+'-gated'),'--benchmark',a.benchmark_root/task/'refined/human_benchmark.json',
                '--reference-result',runner.root/'cpu'/task/a.gated_reference_stage/'result.json','--profiled-default-reference','--seconds','2700',
                log=logs/('gated_fit_'+task+'.log'),timeout=2820)
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(fit,('3class','4class')))
        outcomes={task:read(runner.root/'cpu'/task/(a.part+'-gated')/'result.json') for task in ('3class','4class')}
        runner.stamp('bounded_profiled_batch_requires_review',status='needs_scientific_review',part=a.part,
            history=a.history+[a.part],tasks={t:dict(selected=v['selected'],within_human_bounds=v['within_human_bounds'],
                better_than_null=v['better_than_null'],initial_criteria_met=v['initial_criteria_met']) for t,v in outcomes.items()})
        return 0
    except Exception as exc:
        runner.stamp('stopped_without_retry',status='needs_review',error=type(exc).__name__+': '+str(exc));raise
    finally:
        if lock.is_file() and lock.read_text()==str(os.getpid()):lock.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('round-id','source-round','part'):p.add_argument('--'+name,required=True)
    for name in ('api-python','cpu-python','wang-python','human-root','benchmark-root','cpu-gate','bank','intrinsic-comparison','sensory-spec','profiled-history'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--history',nargs='+',required=True);p.add_argument('--proposal-count',type=int,default=2)
    p.add_argument('--prefix',default='activation-profiled');p.add_argument('--reference-stage',default='activation-intrinsic-s1')
    p.add_argument('--gated-reference-stage',default='activation-gated-s1')
    p.add_argument('--max-seconds',type=int,default=21600);p.add_argument('--private-bundle-inputs',action='store_true')
    raise SystemExit(main(p.parse_args()))
