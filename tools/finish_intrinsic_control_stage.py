"""Finish one already-submitted control job; never submit, retry or fit humans.

Preserve every published artifact, independently reconstruct actual neuron
inputs/spikes, derive the registered readouts, then stop for scientific review.
"""
from pathlib import Path
import argparse,os,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from tools.run_wang_intrinsic_search import Search


def derivation_flags(review):
    thresholds=review.get('readout_thresholds_hz',[25.])
    if thresholds==[25.]:return []
    if thresholds==[10.,15.,20.,25.,30.,35.,40.]:return ['--threshold-sensitivity']
    raise ValueError('Only the registered fixed25 or user-specified10..40Hz readouts are allowed')


def main(a):
    manifest=read(a.jobs);state=read(a.state);review=read(a.review)
    if len(manifest['jobs'])!=1 or review['schema']!='reviewed_joint_intrinsic_constraint_grid_v1' or review['jobs_sha256']!=sha(a.jobs):raise ValueError('One explicitly reviewed submitted control study required')
    job=manifest['jobs'][0];saved=state['jobs'][job['job']]
    if (manifest['round_id']!=a.round_id or saved.get('version_number')!=1 or saved.get('ref')!=job['kernel_slug']
            or job['native_plan']['stage']!='intrinsic_balance_controls' or job['native_plan']['coverage']['image_trials']!=0):
        raise ValueError('Only an existing exact-v1 full-circuit control job may be followed')
    runner=Search(a);runner.status=a.state.parent/'control_controller.json';lock=runner.status.with_suffix('.lock')
    descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(descriptor,str(os.getpid()).encode());os.close(descriptor)
    logs=a.state.parent/'control_stage_logs'
    pinned={name:sha(ROOT/name) for name in ('tools/collect_robust_wang.py','behavioral/research/intrinsic_control_grid.py',
                                           'tools/build_parameter_dominance_bank.py','tools/review_intrinsic_control_grid.py')}
    write(a.state.parent/'cpu_sources_lock.json',pinned)
    try:
        runner.stamp('monitoring_exact_versions_and_all_backups')
        runner.command(a.api_python,'monitor_bridge_comparison.py','--jobs',a.jobs,'--state',a.state,
                       '--interval','60','--max-seconds','5400',log=logs/'monitor.log',timeout=5700)
        if any(sha(ROOT/name)!=digest for name,digest in pinned.items()):raise ValueError('Control analysis changed; preserve native outputs and request a fresh manual analysis review')
        runner.stamp('independent_raw_spike_and_input_verification')
        raw=a.state.parent/'verified'
        runner.command(a.cpu_python,'collect_robust_wang.py','--jobs',a.jobs,'--state',a.state,'--output',raw,log=logs/'native_verification.log',timeout=900)
        derived=a.state.parent/'dominance_controls'
        runner.command(a.cpu_python,'build_parameter_dominance_bank.py','--jobs',a.jobs,'--state',a.state,'--proof',raw/'comparison.json','--output',derived,*derivation_flags(review),
                       log=logs/'control_derivation.log',timeout=300)
        runner.command(a.cpu_python,'review_intrinsic_control_grid.py','--bank',derived/'comparison.json','--output',a.state.parent/'constraint_review.json',
                       log=logs/'constraint_review.log',timeout=120)
        result=read(a.state.parent/'constraint_review.json')
        runner.stamp('control_constraints_finished_requires_human_stimulus_review',status='needs_scientific_review',
                     task=job['tasks'][0],eligible=result['eligible_parameters'],nominees=[r['id'] for r in result['nominees']],
                     human_fit_evaluated=False,no_automatic_submission=True)
    except Exception as exc:
        runner.stamp('stopped_without_retry',status='needs_review',error=type(exc).__name__+': '+str(exc));raise
    finally:
        if lock.exists() and lock.read_text()==str(os.getpid()):lock.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True)
    for name in ('jobs','state','review','api-python','cpu-python'):p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
