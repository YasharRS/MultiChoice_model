"""Separate kernel adapter; immutable parent evaluate_locked_wang_sampling.py SHA256 ad79496b5b8107f4ccae9400fc494597f1bb599de388d241fd6fdc6021b33d13.
Observation/scoring/coverage equations unchanged.
"""
"""Score complete fresh native sampling with the already locked observation layer.

No optimization, candidate selection, new neurons or acceptance claim. The same
covered pooled human observations calibrated this layer; new neural paths do
not turn this into an independent human validation set.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from behavioral.pilot.common import read, write, sha, fingerprint
from behavioral.pilot.observation import make_target, make_native
from behavioral.pilot.comparison import fit_null, null_loss
from behavioral.research.fast_observation import score
from behavioral.research.selected_report import descriptive
from tools.kernel_sampling_data import checked_subset
from tools.fit_kernel_humans import load_bank
from tools.fit_repeated_wang_humans import METRICS


def validate_component(lock, entry, component, lock_sha, native_lock_sha):
    if component not in lock['calibrations']:
        raise ValueError('An explicitly locked component is required')
    part = lock['calibrations'][component]; view = part['view']
    policy = {k: view[k] for k in ('rule', 'threshold_hz', 'margin_hz', 'dwell_ms', 'gate_fraction')}
    if (entry['task'] != lock['task'] or native_lock_sha != lock_sha
            or entry['locked_candidate'] != view['setting'] or entry['decision_readout'] != policy
            or entry['allowed_confidence'] != [part['confidence']]
            or part['calibration']['status'] != 'converged'
            or sorted(entry['subset_repeated_coverage']['source_ids']) != sorted(lock['source_ids'])):
        raise ValueError('Native sampling differs from the locked physical model, readout or human scope')
    return part


def evaluate(lock_path, bank_path, component, human_root, output):
    lock_path, bank_path, human_root, output = map(lambda p: Path(p).resolve(), (lock_path, bank_path, human_root, output))
    if output.exists():
        raise FileExistsError('Preserve every frozen-observer evaluation separately')
    lock = read(lock_path); verification = read(lock_path.parent / 'lock_verification.json')
    if (lock['status'] != 'locked_for_independent_native_sampling'
            or verification['status'] != 'verified_without_refitting'
            or verification['deployment_lock_sha256'] != sha(lock_path)):
        raise ValueError('An independently reconstructed observation lock is required')
    proof, entry, rows = checked_subset(bank_path, lock['task'])
    part = validate_component(lock, entry, component, sha(lock_path), proof['evaluation_lock_sha256'])
    if (proof['cohort_sha256'] != lock['cohort_sha256']
            or sha(human_root / 'cohort.json') != lock['cohort_sha256']
            or sha(human_root / 'trials.csv') != lock['trials_sha256']
            or sha(lock['bank']) != lock['bank_sha256']):
        raise ValueError('Original calibration cohort, observations or native source bank changed')
    bank, human, old_native, controls, coverage = load_bank(lock['bank'], human_root)
    if fingerprint(human) != lock['training_rows_sha256']:
        raise ValueError('Covered human calibration rows changed')
    view = next(i for i, v in enumerate(bank['views']) if v == part['view'])
    k = int(lock['task'][0]); target = make_target(human, k)
    if len({r['subject_id'] for r in human}) != 20 or len(human) != 1000 * k:
        raise ValueError('Exactly all20 people on the registered internal subset are required')
    replay = score(target, make_native(old_native[view], k), part['calibration'])
    if any(abs(replay[m] - part['calibration']['training'][m]) > 1e-9 for m in METRICS):
        raise ValueError('Original locked R1 calibration score no longer reconstructs')
    native = make_native(rows, k)
    measured = score(target, native, part['calibration'])
    descriptive_rows, _ = descriptive(human, native, part['calibration'])
    null = null_loss(target, fit_null(human)); null['time_quantile'] = (null['DT_quantile'] + null['RT_quantile']) / 2
    eligible = entry['threshold_eligibility'][entry['locked_candidate']['id']][str(entry['decision_readout']['threshold_hz'])]
    result = dict(schema='frozen_observer_fresh_native_sampling_v1',
        status='verified_without_refitting' if eligible else 'diagnostic_only_background_ineligible',
        task=lock['task'], component=component, component_is_primary_selected=component == 'selected',
        inputs=dict(lock=str(lock_path), lock_sha256=sha(lock_path), bank=str(bank_path), bank_sha256=sha(bank_path),
                    cohort_sha256=lock['cohort_sha256'], trials_sha256=lock['trials_sha256'], code_sha256=sha(__file__)),
        physical_model=entry['locked_candidate'], readout=entry['decision_readout'], confidence=part['confidence'],
        coverage=entry['subset_repeated_coverage'], covered_human_rows=len(human), subjects=20,
        technical_controls_eligible=bool(eligible), background_crossings_by_shard=entry['background_crossings_by_shard'],
        original_R1_score=replay, fresh_native_score=measured,
        fresh_minus_R1={m: measured[m] - replay[m] for m in METRICS}, pooled_image_uninformative_null=null,
        observation_parameters_changed=False, optimized_fits=0, new_neural_paths=0,
        human_scope='Same covered pooled20 calibration observations; not held-out predictive validation',
        native_scope='All declared shards and repeats on an internal noisy subset; not full stimulus coverage',
        formal_human_fit_acceptance=False, goal_complete=False)
    output.mkdir(parents=True)
    write(output / 'descriptive.json', descriptive_rows)
    result['descriptive'] = str(output / 'descriptive.json'); result['descriptive_sha256'] = sha(output / 'descriptive.json')
    write(output / 'comparison.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('lock', 'bank', 'human-root', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--component', choices=('reference', 'selected', 'alternative'), required=True)
    a = p.parse_args(); r = evaluate(a.lock, a.bank, a.component, a.human_root, a.output)
    print(json.dumps({k: r[k] for k in ('status', 'task', 'component', 'fresh_native_score', 'formal_human_fit_acceptance')}))
