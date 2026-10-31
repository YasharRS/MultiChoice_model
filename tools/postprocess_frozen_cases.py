"""Verify one published case cache, then fit/replay its three TRAIN controls.

No submissions, remote retries or training of SNNs occur. Existing artifact
monitors own downloads. Readout fits share the global two-process CPU limiter.
"""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from behavioral.pilot.common import read, write, sha
from tools.kaggle_parallel_vision import state_lock

CASES = ('original', 'physical_initial', 'trained')


def run(args):
    jobs, state, output = map(lambda p: Path(p).resolve(), (args.jobs, args.state, args.output))
    if output.exists():
        raise FileExistsError('Preserve every case analysis; no automatic local retries')
    output.mkdir(parents=True)
    marker = output/'progress.json'; job = read(jobs)['jobs'][0]; task = job['tasks'][0]
    bind = dict(jobs_manifest_sha256=sha(jobs), task=task,
                producer_sha256=sha(ROOT/'tools/fit_frozen_case_connectors.py'),
                reviewer_sha256=sha(ROOT/'tools/review_frozen_case_connectors.py'),
                collector_sha256=sha(ROOT/'tools/collect_frozen_case_cache.py'),
                reader_sha256=sha(ROOT/'bridge/frozen_case_data.py'),
                wait_seconds=args.wait_seconds, analysis_seconds=args.analysis_seconds,
                snn_training=False, human_data_used=False, new_remote_submissions=False)
    write(output/'protocol.json', bind)

    def stamp(phase, **detail):
        value = dict(status='running', task=task, phase=phase, **detail)
        write(marker, value); print('MATCHED_CASE_ANALYSIS '+json.dumps(value), flush=True)

    started = time.monotonic()
    try:
        with state_lock(output/'controller.json'):
            while time.monotonic()-started < args.wait_seconds:
                saved = read(state)['jobs'][job['job']]
                if saved.get('status') in ('ERROR', 'CANCELLED', 'CANCEL_ACKNOWLEDGED'):
                    raise ValueError('Feature worker failed; preserve/review its outputs without retry')
                inventory = state.parent/'artifact_inventory'/(job['job']+'.json')
                ready = saved.get('status') == 'COMPLETE' and saved.get('version_number') == 1 and saved.get('ref') == job['kernel_slug']
                if ready and inventory.is_file() and read(inventory).get('backup_complete'):
                    break
                stamp('waiting_exact_version_full_backup', wait_elapsed_seconds=time.monotonic()-started,
                      remote_status_observed=saved.get('status'), progress_is_not_process_liveness=True)
                time.sleep(20)
            else:
                raise TimeoutError('Observation window ended; no remote changes or resubmission')
            analysis_started = time.monotonic(); deadline = analysis_started+args.analysis_seconds
            stamp('independent_original_physical_trained_cache_verification')
            subprocess.run([str(args.python), str(ROOT/'tools/collect_frozen_case_cache.py'),
                '--jobs', str(jobs), '--state', str(state), '--output', str(output/'verified')], check=True,
                timeout=min(600, max(1, deadline-time.monotonic())))
            proof = output/'verified/comparison.json'; verified = read(proof)
            write(output/'locked_inputs.json', dict(proof_sha256=sha(proof), models=verified['cases'],
                cases=CASES, selection_scope='Visual TRAIN only; original, threshold-only, trained matched pixels',
                generalization='Readout CV conditional on frozen checkpoints; not a nested SNN-training estimate'))
            reviews = {}; folds = None
            for case in CASES:
                for relative, key in [('tools/fit_frozen_case_connectors.py', 'producer_sha256'),
                                      ('tools/review_frozen_case_connectors.py', 'reviewer_sha256'),
                                      ('bridge/frozen_case_data.py', 'reader_sha256')]:
                    if sha(ROOT/relative) != bind[key]:
                        raise ValueError('Registered analysis code changed while waiting')
                remaining = deadline-time.monotonic()
                if remaining < 180:
                    raise TimeoutError('Insufficient local budget; completed cases retained')
                study = output/case
                stamp('matched_case_nested_visual_TRAIN', case=case, remaining_seconds=remaining)
                subprocess.run([str(args.python), str(ROOT/'tools/fit_frozen_case_connectors.py'),
                    '--proof', str(proof), '--case', case, '--output', str(study),
                    '--seconds', str(min(2700, remaining-120))], check=True, timeout=remaining-60)
                if read(study/'comparison.json')['status'] != 'complete':
                    raise ValueError('Incomplete readout fit is excluded; no automatic retry')
                stamp('independent_normal_equation_prediction_replay', case=case,
                      remaining_seconds=deadline-time.monotonic())
                subprocess.run([str(args.python), str(ROOT/'tools/review_frozen_case_connectors.py'),
                    '--study', str(study), '--output', str(output/(case+'_review'))], check=True,
                    timeout=max(1, deadline-time.monotonic()))
                reviewed = read(output/(case+'_review/comparison.json'))
                if reviewed['status'] != 'verified' or reviewed['case_identity'] != verified['cases'][case]:
                    raise ValueError('Case readout/physical identity failed independent reconstruction')
                assignment = read(study/'source_folds.json')
                if folds is not None and assignment != folds:
                    raise ValueError('Matched cases used different source folds/order')
                folds = assignment
                reviews[case] = dict(review=str(output/(case+'_review/comparison.json')),
                    review_sha256=sha(output/(case+'_review/comparison.json')),
                    identity=verified['cases'][case], metrics=reviewed['nested_metrics'],
                    mapping=str(study/'model.npz'), mapping_sha256=reviewed['model_sha256'])
                write(output/'partial_cases.json', reviews)
            best = max(c['metrics']['noisy_balanced_accuracy'] for c in reviews.values())
            close = [c for c in CASES if reviews[c]['metrics']['noisy_balanced_accuracy'] >= best-.01-1e-12]
            nominated = min(close, key=lambda c: (-min(reviews[c]['metrics']['noisy_recall']),
                -reviews[c]['metrics']['noisy_balanced_accuracy'], CASES.index(c)))
            value = dict(schema='matched_fixed_SNN_case_readout_comparison_v1', status='complete', task=task,
                cases=reviews, nominated_for_further_diagnosis=nominated, test_used_for_selection=False,
                human_fit_accepted=False, wang_simulated=False, goal_complete=False,
                selection='Worst-class recall within1point of best noisy TRAIN BA; then BA, fewer interventions',
                checkpoint_conditioned_internal_readout_CV=True, independent_human_validation=False,
                old_kernel_TRAIN_recipe_is_not_matched=True, wall_seconds=time.monotonic()-analysis_started)
            write(output/'comparison.json', value)
            stamp('matched_case_analysis_complete', cases_complete=3, nominated=nominated)
            progress = read(marker); progress['status'] = 'complete'; write(marker, progress)
            return value
    except Exception as exc:
        value = dict(status='needs_review', task=task, phase='stopped_without_retry',
                     error=type(exc).__name__+': '+str(exc), goal_complete=False)
        write(marker, value); raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('jobs', 'state', 'output', 'python'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--wait-seconds', type=int, default=5400)
    p.add_argument('--analysis-seconds', type=int, default=2700)
    args = p.parse_args()
    if not 0 < args.analysis_seconds <= 2700 or not 0 < args.wait_seconds <= 7200:
        raise ValueError('Wait at most2hours; local analysis at most45minutes/task')
    result = run(args)
    print(json.dumps({key:result[key] for key in ('status', 'task', 'nominated_for_further_diagnosis')}))
