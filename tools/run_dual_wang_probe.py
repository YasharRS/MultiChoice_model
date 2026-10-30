"""Submit one reviewed execution probe; preserve and verify it without retries."""
from __future__ import annotations
import argparse,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from tools.run_wang_intrinsic_search import Search
from tools.build_wang_intrinsic_jobs import previous_costs


def main(args):
    if args.state.exists():raise FileExistsError('Inspect the existing version; never submit it twice')
    manifest=read(args.jobs);review=read(args.review)
    if (manifest['stage']!='research_wang_dual_gpu_probe' or manifest['round_id']!=args.round_id
            or len(manifest['jobs'])!=1 or review['schema']!='dual_wang_submission_review_v1'
            or review['jobs_sha256']!=sha(args.jobs) or review['human_fit_criteria_changed']
            or review['human_raw_data_uploaded'] or review['adopt_parallel_execution_automatically']):
        raise ValueError('Explicit execution-only scientific review required')
    job=manifest['jobs'][0];used,attempts=previous_costs(args.round_id,job['account'])
    if (used!=job['prior_gpu_wall_seconds'] or attempts!=job['prior_gpu_attempts']
            or used+job['wall_seconds']>14400 or job['wall_seconds']>3600
            or sha(job['bundle_path'])!=job['bundle_sha256']
            or review['collector_sha256']!=sha(ROOT/'tools/collect_dual_wang_probe.py')):
        raise ValueError('Account budget, source or verification changed after preparation')
    runner=Search(args);runner.status=args.state.parent/'probe_controller.json'
    lock=runner.status.with_suffix('.lock');fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode());os.close(fd);logs=args.state.parent/'controller_logs'
    try:
        runner.stamp('uploading_private_probe_source')
        runner.command(args.api_python,'upload_private_wang_bundles.py','--jobs',args.jobs,
            '--state-root',args.state.parent/'source_uploads',log=logs/'source_upload.log',timeout=600)
        runner.command(args.api_python,'kaggle_parallel_vision.py','--jobs',args.jobs,'--state',args.state,
            '--action','preflight',log=logs/'preflight.log',timeout=240)
        runner.stamp('submitting_one_execution_probe')
        runner.command(args.api_python,'kaggle_parallel_vision.py','--jobs',args.jobs,'--state',args.state,
            '--action','submit',log=logs/'submit.log',timeout=240)
        runner.stamp('monitoring_probe_and_all_published_files')
        runner.command(args.api_python,'monitor_bridge_comparison.py','--jobs',args.jobs,'--state',args.state,
            '--interval','60','--max-seconds','4500',log=logs/'monitor.log',timeout=4800)
        if review['collector_sha256']!=sha(ROOT/'tools/collect_dual_wang_probe.py'):
            raise ValueError('Pinned independent collector changed while the probe ran')
        runner.stamp('independent_full_neuron_replay_and_timing_review')
        runner.command(args.cpu_python,'collect_dual_wang_probe.py','--jobs',args.jobs,'--state',args.state,
            '--output',args.state.parent/'verified',log=logs/'native_verification.log',timeout=900)
        runner.stamp('probe_complete_no_automatic_adoption',status='needs_scientific_review')
        return 0
    except Exception as exc:
        runner.stamp('stopped_without_retry',status='needs_review',error=type(exc).__name__+': '+str(exc));raise
    finally:
        if lock.exists() and lock.read_text()==str(os.getpid()):lock.unlink()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--round-id',required=True)
    for name in ('jobs','state','review','api-python','cpu-python'):parser.add_argument('--'+name,type=Path,required=True)
    raise SystemExit(main(parser.parse_args()))
