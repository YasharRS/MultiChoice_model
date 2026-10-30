"""Reviewed CPU-only correction of a completed, fully preserved native stage.

This entry point has no upload, submit, cancellation, or neural simulation code.
Existing local calibration attempts must be archived before it starts.
"""
from __future__ import annotations
import argparse,os,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from tools.run_wang_intrinsic_search import Search


def main(a):
    runner=Search(a);runner.status=runner.root/'joint_controller.json'
    review=read(a.review)
    if review['operation']!='cpu_only_physical_shortlist_correction' or review['part']!=a.part or review['human_fit_objective_changed']:
        raise ValueError('Explicit CPU-only selection correction review required')
    for path,digest in review['inputs'].items():
        if sha(path)!=digest:raise ValueError('Registered analysis input changed: '+path)
    for path,digest in review['analysis_sources'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Registered CPU analysis source changed: '+path)
    raw=a.state.parent/'verified/comparison.json';gated=runner.root/('gated_readouts_'+a.part)/'comparison.json'
    manifest=read(a.jobs);deployment=read(a.state)
    if (read(raw)['status']!='verified' or read(raw)['jobs_manifest_sha256']!=sha(a.jobs) or
            read(gated)['status']!='verified' or read(gated)['native_source_proof_sha256']!=sha(raw)):
        raise ValueError('Preserved exact native and causal readout proofs required')
    for job in manifest['jobs']:
        actual=deployment['jobs'][job['job']]
        inv=read(a.state.parent/'artifact_inventory'/(job['job']+'.json'))
        if (actual['status']!='COMPLETE' or actual['version_number']!=1 or actual['ref']!=job['kernel_slug'] or
                not inv['backup_complete'] or inv['ref']!=actual['ref'] or inv['version_number']!=1):
            raise ValueError('Every exact native version must be terminal and fully backed up')
    for task in ('3class','4class'):
        if (runner.root/'cpu'/task/a.part).exists():raise FileExistsError('Archive old local analysis before this correction')
    lock=runner.root/'cpu_selection_revision.lock'
    descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(descriptor,str(os.getpid()).encode());os.close(descriptor)
    logs=runner.root/'joint_logs'/a.part/'cpu_selection_revision'
    try:
        runner.stamp('converged_internal_human_fit',part=a.part,analysis_revision='one_nominee_per_physical_circuit',gpu_jobs_launched=0)
        def fit(task):
            runner.command(a.cpu_python,'fit_intrinsic_humans.py','--human-root',a.human_root,
                '--bank-proof',gated,'--task',task,'--output',runner.root/'cpu'/task/a.part,
                '--benchmark',a.benchmark_root/task/'refined/human_benchmark.json',
                '--joint-reference','--seconds','2700',log=logs/(task+'.log'),timeout=2820)
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(fit,('3class','4class')))
        tasks={task:{key:value.get(key) for key in ('status','selected','within_human_bounds','better_than_original','better_than_null','initial_criteria_met')}
               for task in ('3class','4class') for value in [read(runner.root/'cpu'/task/a.part/'result.json')]}
        write(a.state.parent/'postprocess.json',dict(status='complete',phase='verified_joint_human_fit',tasks=tasks,
            analysis_review_sha256=sha(a.review),analysis_revision='one_nominee_per_physical_circuit',goal_complete=False))
        runner.stamp('joint_stage_complete_requires_scientific_review',status='needs_scientific_review',part=a.part,tasks=tasks)
    except Exception as exc:
        runner.stamp('cpu_analysis_correction_needs_review',status='needs_review',part=a.part,error=type(exc).__name__+': '+str(exc));raise
    finally:
        if lock.exists() and lock.read_text()==str(os.getpid()):lock.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('round-id','part'):p.add_argument('--'+name,required=True)
    for name in ('jobs','state','review','cpu-python','human-root','benchmark-root'):p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
