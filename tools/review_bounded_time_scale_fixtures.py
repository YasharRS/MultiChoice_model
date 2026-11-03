"""Review saved full-size CPU fixtures without rerunning or fitting a circuit.

CUDA parity and native behavioral sensitivity remain separate pending gates.
The isolated-replica comparisons are producer proofs, explicitly identified as
such; this review independently checks saved arrays, parameter scope and hashes.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from decision.config import WangConfig
from decision.extended import ExtendedCircuit
from decision.extended_validation import source_hashes
from decision.validation import compare_snapshots, _trial_snapshot


def bind(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path), sha256=digest)


def bound(spec):
    if bind(spec['path']) != spec:
        raise ValueError('Bound CPU fixture or source changed')
    return Path(spec['path'])


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def review(report_path, original_path, output):
    report_path, original_path, output = map(lambda p: Path(p).resolve(),
                                           (report_path, original_path, output))
    if output.exists():
        raise FileExistsError('Preserve every independent fixture review')
    started, cpu = time.monotonic(), time.process_time()
    report = json.loads(report_path.read_text(encoding='utf-8-sig'))
    original = json.loads(original_path.read_text(encoding='utf-8-sig'))
    proposal_path = bound(report['proposal'])
    proposal = json.loads(proposal_path.read_text(encoding='utf-8-sig'))
    bound(report['generator'])
    if not (report['passed'] and original['passed']
            and report['source_hashes'] == original['source_hashes'] == source_hashes()):
        raise ValueError('Unchanged neuronal source and original CPU proof required')
    cfg = WangConfig(**report['config'])
    old = original['cases'][str(cfg.n_choices)]
    if (cfg.n_choices != 3 or cfg.batch_size != 2 or cfg.n_e + cfg.n_i != 2000
            or cfg.dt_ms != .1 or cfg.duration_ms != 10 or old['config'] != asdict(cfg)):
        raise ValueError('Full 2000-neuron, two-replica reference fixture required')
    def old_arrays(name):
        spec = old['files'][name]
        path = original_path.parent / spec['path']
        if bind(path)['sha256'] != spec['sha256']:
            raise ValueError('Original reference fixture changed')
        return arrays(path)
    fixture = arrays(bound({k: report['fixture'][k] for k in ('path', 'sha256')}))
    old_fixture = old_arrays('fixture.npz')
    if (set(fixture) != set(old_fixture)
            or any(not np.array_equal(fixture[n], old_fixture[n]) for n in fixture)):
        raise ValueError('Deterministic inputs differ from the original full-size fixture')
    baseline = arrays(bound({k: report['default'][k] for k in ('path', 'sha256')}))
    baseline_check = compare_snapshots(old_arrays('default.npz'), baseline)
    if not baseline_check['passed']:
        raise ValueError('Saved default no longer matches the original reference')
    expected = {}
    default = ExtendedCircuit()
    for point in proposal['points']:
        changed = ExtendedCircuit(excitatory_tau_ms=point['excitatory_tau_ms'],
                                  tau_nmda_ms=point['tau_nmda_ms'])
        expected[point['id'] + '_ab'] = [default, changed]
        expected[point['id'] + '_ba'] = [changed, default]
    if len(report['cases']) != len(expected) or {v['id'] for v in report['cases']} != set(expected):
        raise ValueError('Every preregistered AB/BA pair is required exactly once')
    checked = []
    for case in report['cases']:
        if case['parameters'] != [p.to_dict() for p in expected[case['id']]]:
            raise ValueError('Time constants or another circuit parameter changed')
        snapshot = arrays(bound(case['snapshot']))
        slot = 1 if case['id'].endswith('_ab') else 0
        changed = _trial_snapshot(snapshot, slot, cfg)
        before = _trial_snapshot(baseline, slot, cfg)
        if (set(snapshot) != set(baseline)
                or any(v.shape != baseline[n].shape for n, v in snapshot.items() if '_state_' in n)
                or any(not np.isfinite(v).all() for v in snapshot.values())
                or np.allclose(changed['e_state_V_mV'], before['e_state_V_mV'], rtol=1e-9, atol=1e-12)):
            raise ValueError('A changed time constant must measurably affect saved voltage')
        isolation = case['isolated_replica_checks']
        if not case['passed'] or set(isolation) != {'0', '1'} or not all(v['passed'] for v in isolation.values()):
            raise ValueError('Producer isolated-replica checks must all pass')
        checked.append(dict(id=case['id'], parameters_verified=True,
                            saved_voltage_sensitivity_verified=True,
                            producer_isolation_passed=True, snapshot=case['snapshot']))
    result = dict(schema='bounded_time_scale_saved_CPU_fixture_review_v29',
        status='verified_saved_CPU_arrays_CUDA_pending', report=bind(report_path),
        original_CPU_reference=bind(original_path), proposal=report['proposal'],
        reviewer=bind(__file__), unchanged_source_hashes=source_hashes(),
        exact_deterministic_input_arrays=True, default_check=baseline_check, checked=checked,
        independently_reexecuted_isolation=False,
        isolation_scope='Producer AB/BA versus isolated-replica comparisons retained; no numerical rerun in this reviewer.',
        full_neurons_per_replica=2000, replicas=2, dt_ms=.1,
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-started,
        CUDA_parity_verified=False, human_fit_evaluated=False, new_Kaggle_submissions=0,
        final_model_promoted=False, goal_complete=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('report', 'original', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    result = review(args.report, args.original, args.output)
    print(json.dumps(dict(status=result['status'], cases=len(result['checked']))))
