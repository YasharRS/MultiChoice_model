"""Submit one reviewed fixed-model confirmation shard and preserve all outputs.

No retry, next-shard submission, parameter search or human fitting is automatic.
Published files still require independent native reconstruction before use.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from behavioral.pilot.common import read, write, sha
from tools.run_wang_intrinsic_search import Search
from behavioral.research.repeated_scope import STAGES


def main(args):
    runner = Search(args)
    runner.status = args.state.parent / 'confirmation_controller.json'
    if args.state.exists():
        raise FileExistsError('Inspect the existing exact deployment; never resubmit it')
    manifest, review = read(args.jobs), read(args.review)
    if (review['schema'] != 'locked_wang_shard_review_v1' or
            review['jobs_sha256'] != sha(args.jobs) or len(manifest['jobs']) != 1 or
            review['human_fit_criteria_changed'] or review['human_raw_data_uploaded']):
        raise ValueError('Explicit unchanged-criterion private confirmation review required')
    job = manifest['jobs'][0]
    if (manifest['round_id'] != args.round_id or job['recurrent_fitting'] is not False or
            job['native_plan']['stage'] not in STAGES or
            job['evaluation_lock_sha256'] != sha(args.state.parent / 'evaluation_lock.json') or
            review['evaluation_lock_sha256'] != job['evaluation_lock_sha256'] or
            sha(job['bundle_path']) != job['bundle_sha256']):
        raise ValueError('The reviewed fixed native experiment changed')
    if job['native_plan']['stage']=='robust_subset_repeated' and review.get('repeated_scope')!='internal_noisy_search_subset':
        raise ValueError('An internal subset needs its explicit scientific review; it is not full coverage')
    if job.get('native_execution') is not None and review.get('native_execution')!=job['native_execution']:
        raise ValueError('The parallel execution backend needs explicit scientific review')
    lock = args.state.parent / 'confirmation_controller.lock'
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    logs = args.state.parent / 'controller_logs'
    try:
        runner.stamp('uploading_private_fixed_source')
        runner.command(args.api_python, 'upload_private_wang_bundles.py', '--jobs', args.jobs,
            '--state-root', args.state.parent / 'source_uploads', log=logs / 'source_upload.log', timeout=600)
        runner.command(args.api_python, 'kaggle_parallel_vision.py', '--jobs', args.jobs,
            '--state', args.state, '--action', 'preflight', log=logs / 'preflight.log', timeout=240)
        runner.stamp('submitting_one_fixed_confirmation_shard')
        runner.command(args.api_python, 'kaggle_parallel_vision.py', '--jobs', args.jobs,
            '--state', args.state, '--action', 'submit', log=logs / 'submit.log', timeout=240)
        runner.stamp('monitoring_exact_version_and_preserving_every_file')
        runner.command(args.api_python, 'monitor_bridge_comparison.py', '--jobs', args.jobs,
            '--state', args.state, '--interval', '60', '--max-seconds', '5400',
            log=logs / 'monitor.log', timeout=5700)
        runner.stamp('all_published_files_preserved_requires_raw_verification', status='needs_scientific_review',
            task=job['tasks'][0], shard=job['native_plan']['coverage']['shard_index'],
            no_next_shard_automatically_submitted=True)
        return 0
    except Exception as exc:
        runner.stamp('stopped_without_retry', status='needs_review', error=type(exc).__name__ + ': ' + str(exc))
        raise
    finally:
        if lock.exists() and lock.read_text() == str(os.getpid()):
            lock.unlink()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round-id', required=True)
    for name in ('jobs', 'state', 'review', 'api-python'):
        parser.add_argument('--' + name, type=Path, required=True)
    raise SystemExit(main(parser.parse_args()))
