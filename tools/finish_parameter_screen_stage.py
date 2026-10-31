"""Preserve and fit one reviewed, already-submitted intrinsic comparison.

No submission, retry, cancellation or next-job chain is performed here. Human
rows stay local. The actual two-circuit control gates must pass before fitting.
"""
from pathlib import Path
import argparse,os,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from tools.run_wang_intrinsic_search import Search


def common_control_gates(bank,physical_ids):
    if (bank.get('schema')!='verified_intrinsic_R3_dominance_bank_v1'
            or bank.get('status')!='verified' or len(bank['jobs'])!=1):
        raise ValueError('Independently reconstructed paired R3 outcomes required')
    entry=bank['jobs'][0]
    if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:
        raise ValueError('Retained actual neural endpoints changed')
    return sorted({view['gate_fraction'] for view in bank['registered_views']
            if all(entry['threshold_eligibility'][name+'-'+view['id']][str(float(view.get('threshold_hz',25.)))] for name in physical_ids)})


def main(a):
    manifest,state,review=read(a.jobs),read(a.state),read(a.review)
    if (len(manifest['jobs'])!=1 or review.get('schema')!='reviewed_qualified_intrinsic_screen_v1'
            or review.get('jobs_sha256')!=sha(a.jobs) or review.get('status')!='reviewed_for_one_submission'):
        raise ValueError('One explicitly reviewed submitted parameter comparison required')
    job=manifest['jobs'][0];saved=state['jobs'][job['job']]
    if (job.get('operation')!='qualified_intrinsic_screen_r3' or job['round_id']!=a.round_id
            or saved.get('version_number')!=1 or saved.get('ref')!=job['kernel_slug']
            or job['native_plan']['stage']!='robust_intrinsic_screen_r3'):
        raise ValueError('Only an existing exact-v1 qualified intrinsic R3 job may be followed')
    if (review['control_review_sha256']!=job['control_nomination']['review_sha256']
            or sha(job['control_nomination']['review_path'])!=review['control_review_sha256']):
        raise ValueError('The manually reviewed control nomination changed')
    runner=Search(a);runner.status=a.state.parent/'parameter_controller.json'
    lock=runner.status.with_suffix('.lock')
    descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(descriptor,str(os.getpid()).encode());os.close(descriptor)
    pinned={name:sha(ROOT/name) for name in ('tools/collect_robust_wang.py','tools/build_parameter_dominance_bank.py',
        'tools/fit_parameter_screen_humans.py','behavioral/research/parameter_screen.py',
        'behavioral/research/screen_bank.py','behavioral/pilot/fitting.py')}
    write(a.state.parent/'parameter_cpu_sources_lock.json',pinned)
    logs=a.state.parent/'parameter_stage_logs';task=job['tasks'][0]
    try:
        runner.stamp('monitoring_exact_version_and_all_backups',task=task)
        runner.command(a.api_python,'monitor_bridge_comparison.py','--jobs',a.jobs,'--state',a.state,
                       '--interval','60','--max-seconds','5400',log=logs/'monitor.log',timeout=5700)
        if any(sha(ROOT/name)!=value for name,value in pinned.items()):
            raise ValueError('Analysis code changed after scientific review; no automatic fitting')
        runner.stamp('independent_actual_input_and_spike_verification',task=task)
        raw=a.state.parent/'verified'
        runner.command(a.cpu_python,'collect_robust_wang.py','--jobs',a.jobs,'--state',a.state,'--output',raw,
                       log=logs/'native_verification.log',timeout=900)
        derived=a.state.parent/'dominance_bank'
        sensitivity=['--threshold-sensitivity'] if job['control_nomination'].get('readout_sensitivity') else []
        runner.command(a.cpu_python,'build_parameter_dominance_bank.py','--jobs',a.jobs,'--state',a.state,
                       '--proof',raw/'comparison.json','--output',derived,*sensitivity,log=logs/'readouts.log',timeout=600)
        physical=[c['id'] for c in job['native_plan']['candidates']]
        gates=common_control_gates(read(derived/'comparison.json'),physical)
        if not gates:
            runner.stamp('no_common_technically_eligible_readout',status='needs_scientific_review',task=task,
                         human_fit_attempted=False,human_fit_score=None,no_automatic_submission=True)
            return
        runner.stamp('local_all20_subject_and_source_validation',task=task,eligible_common_gates=gates)
        output=a.state.parent/'human_fit'
        runner.command(a.cpu_python,'fit_parameter_screen_humans.py','--human-root',a.human_root,
                       '--bank-proof',derived/'comparison.json','--task',task,'--output',output,
                       '--benchmark',a.benchmark,'--seconds','2700',log=logs/'human_fit.log',timeout=2850)
        result=read(output/'result.json')
        runner.stamp('paired_intrinsic_human_fit_finished_requires_review',status='needs_scientific_review',
                     task=task,result_status=result['status'],fit_result=str(output/'result.json'),
                     full_human_fit_acceptance_met=False,no_automatic_submission=True)
    except Exception as exc:
        runner.stamp('stopped_without_retry',status='needs_review',task=task,error=type(exc).__name__+': '+str(exc))
        raise
    finally:
        if lock.exists() and lock.read_text()==str(os.getpid()):lock.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True)
    for name in ('jobs','state','review','api-python','cpu-python','human-root','benchmark'):
        p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
