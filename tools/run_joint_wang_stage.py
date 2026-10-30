"""Submit one reviewed joint stage once; preserve, verify and fit it locally.

No automatic notebook retry or additional stage. This driver keeps human records
local and does not substitute a surrogate for any full-neuron measurement.
"""
from __future__ import annotations
import argparse,os,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from tools.run_wang_intrinsic_search import Search


def main(a):
    runner=Search(a);runner.status=runner.root/'joint_controller.json';lock=runner.status.with_suffix('.lock')
    if a.state.exists():raise FileExistsError('Inspect an existing exact deployment; never resubmit this stage')
    manifest=read(a.jobs);review=read(a.review if a.review is not None else runner.root/'scientific_review.json')
    if manifest['stage']!='research_joint_wang' or review['jobs_sha256']!=sha(a.jobs) or review['human_fit_criteria_changed'] or review['authorized_stage']!=a.part:raise ValueError('Prepared joint stage lacks its recorded scientific review')
    descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(descriptor,str(os.getpid()).encode());os.close(descriptor)
    logs=runner.root/'joint_logs'/a.part
    try:
        runner.stamp('uploading_private_source_capsules',part=a.part)
        runner.command(a.api_python,'upload_private_wang_bundles.py','--jobs',a.jobs,'--state-root',a.state.parent/'source_uploads',log=logs/'source_upload.log',timeout=600)
        runner.command(a.api_python,'kaggle_parallel_vision.py','--jobs',a.jobs,'--state',a.state,'--action','preflight',log=logs/'preflight.log',timeout=240)
        runner.stamp('submitting_once',part=a.part)
        runner.command(a.api_python,'kaggle_parallel_vision.py','--jobs',a.jobs,'--state',a.state,'--action','submit',log=logs/'submit.log',timeout=240)
        runner.stamp('monitoring_exact_versions_and_all_backups',part=a.part)
        runner.command(a.api_python,'monitor_bridge_comparison.py','--jobs',a.jobs,'--state',a.state,'--interval','60','--max-seconds','5400',log=logs/'monitor.log',timeout=5700)
        for name,digest in review.get('cpu_analysis_sources',{}).items():
            if sha(ROOT/name)!=digest:raise ValueError('Registered CPU analysis source changed while the native jobs ran: '+name)
        runner.stamp('independent_raw_spike_and_input_verification',part=a.part)
        raw=a.state.parent/'verified'
        runner.command(a.cpu_python,'collect_robust_wang.py','--jobs',a.jobs,'--state',a.state,'--output',raw,log=logs/'native_verification.log',timeout=900)
        runner.stamp('checking_preferred_controls_and_causal_readout',part=a.part)
        gated=runner.root/('gated_readouts_'+a.part)
        runner.command(a.cpu_python,'build_gated_readout_bank.py','--jobs',a.jobs,'--state',a.state,'--proof',raw/'comparison.json',
            '--output',gated,'--require-preferred-control',log=logs/'gated_derivation.log',timeout=900)
        runner.stamp('converged_internal_human_fit',part=a.part)
        def fit(task):
            args=['--human-root',a.human_root,'--bank-proof',gated/'comparison.json','--task',task,'--output',runner.root/'cpu'/task/a.part,
                '--benchmark',a.benchmark_root/task/'refined/human_benchmark.json','--joint-reference','--seconds','2700']
            if a.reference_part:args+=['--reference-result',runner.root/'cpu'/task/a.reference_part/'result.json']
            runner.command(a.cpu_python,'fit_intrinsic_humans.py',*args,log=logs/('human_fit_'+task+'.log'),timeout=2820)
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(fit,('3class','4class')))
        summary={}
        for task in ('3class','4class'):
            value=read(runner.root/'cpu'/task/a.part/'result.json')
            summary[task]={key:value.get(key) for key in ('status','selected','within_human_bounds','better_than_original','better_than_null','initial_criteria_met')}
        write(a.state.parent/'postprocess.json',dict(status='complete',phase='verified_joint_human_fit',tasks=summary,goal_complete=False))
        runner.stamp('joint_stage_complete_requires_scientific_review',status='needs_scientific_review',part=a.part,tasks=summary)
        return 0
    except Exception as exc:
        runner.stamp('stopped_without_retry',status='needs_review',part=a.part,error=type(exc).__name__+': '+str(exc));raise
    finally:
        if lock.exists() and lock.read_text()==str(os.getpid()):lock.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('round-id','part'):p.add_argument('--'+name,required=True)
    for name in ('jobs','state','api-python','cpu-python','human-root','benchmark-root'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--reference-part');p.add_argument('--max-seconds',type=int,default=21600)
    p.add_argument('--review',type=Path)
    raise SystemExit(main(p.parse_args()))
