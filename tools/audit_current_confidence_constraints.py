"""TRAIN-only diagnostics of the existing raw-gap confidence calibration.

No new parameter evaluation, optimizer, held outcome scoring or native run.
Empirical stochastic dominance supplies a necessary constraint for every
increasing gap-to-confidence map, including an independent report-noise average.
This is not a population impossibility claim or a new acceptance criterion.
"""
from __future__ import annotations
import os
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_n] = '1'
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, sha, write
from behavioral.pilot.observation import BOUNDS, make_native
from behavioral.research.current_R10_fit import split
from behavioral.research.pooled_observation import make_target
from behavioral.research.pooled_confidence_support import ConfidenceSupport
from behavioral.research.pooled_protocol import read_rows
from tools.fit_current_R10_human import checked_inputs


def dominance_constraints(mass, confidence, groups, tolerance=1e-10):
    mass, confidence = np.asarray(mass, float), np.asarray(confidence, float)
    if (mass.ndim != 2 or confidence.shape != (len(mass),) or len(groups) != len(mass)
            or not np.isfinite(mass).all() or np.any(mass < 0) or not np.isfinite(confidence).all()
            or np.any((confidence < 0) | (confidence > 100)) or not 0 <= tolerance <= 1e-6):
        raise ValueError('Aligned nonnegative exact-gap masses and valid condition confidence required')
    total = mass.sum(1); valid = total > 0
    if not np.allclose(total[valid], 1., atol=1e-10, rtol=0):
        raise ValueError('Conditional native gap probabilities must sum to one')
    cdf = mass.cumsum(1); pairs = []
    for a in range(len(mass)):
        for b in range(len(mass)):
            if a == b or not valid[a] or not valid[b]:
                continue
            delta = confidence[a] - confidence[b]
            if delta <= 100 * tolerance:
                continue
            minimum = float(np.min(cdf[a] - cdf[b]))
            if minimum >= -tolerance:
                # For any increasing f in[0,100], a CDF error <=epsilon
                # permits at most100epsilon error in its expected value.
                pairs.append(dict(weaker_gap_condition=list(groups[a]), stronger_gap_condition=list(groups[b]),
                    human_TRAIN_mean_C_difference=float(delta), minimum_CDF_difference=minimum,
                    pair_absolute_error_sum_lower_bound=float(max(0, delta - 100 * tolerance))))
    return sorted(pairs, key=lambda r: -r['pair_absolute_error_sum_lower_bound'])


def audit(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve the actual calibration diagnostic')
    started = time.monotonic(); base = ROOT.parent/'work/pooled_human_fit_20261101'
    summary_path = base/'current_reference_R10_comparison_01/comparison.json'; summary = read(summary_path)
    binding = summary['binding']; ledger = read(binding['ledger_path']); plan = read(binding['plan_path'])
    if (summary['status'] != 'complete' or sha(binding['ledger_path']) != binding['ledger_sha256']
            or sha(binding['plan_path']) != binding['plan_sha256'] or ledger['status'] != 'complete'):
        raise ValueError('Independently reviewed original fullR10 calibrations required')
    for name, digest in plan['code_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Original calibration interpretation changed')
    protocol, _, states = checked_inputs(plan['protocol'], plan['bank'])
    humans = read_rows(protocol['dataset']['trials_path']); tasks = {}
    for task, state in states.items():
        attempt = next(a for a in ledger['attempts'] if a['task'] == task)
        if sha(attempt['result_path']) != attempt['result_sha256']:
            raise ValueError('Original fullR10 fit result changed')
        fit = read(attempt['result_path']); people = [r for r in humans if r['task'] == task]; contexts = []
        for grouping in ('source', 'subject'):
            for fold in protocol['tasks'][task]['folds'][grouping]:
                prior = next(f for f in fit['outer_folds'] if f['grouping'] == grouping and f['fold'] == fold['fold'])
                param = next(c for c in prior['calibrations'] if c['confidence'] == 'parametric')
                hist = next(c for c in prior['calibrations'] if c['confidence'] == 'histogram')
                if param['status'] != 'converged' or hist['status'] != 'converged':
                    raise ValueError('This diagnostic requires original converged matched observers')
                theta = np.array(param['calibration']['theta']); initial = np.array(hist['calibration']['theta'])
                train, _, nf, _ = split(people, state['rows'], fold, grouping)
                target = make_target(train, int(task[0]), norms=fold['norms']); native = make_native(nf, int(task[0]))
                if target.groups != native.groups:
                    raise ValueError('Native/TRAIN class-noise order differs')
                support = ConfidenceSupport(native)
                pairs = dominance_constraints(support.mass, target.means['C'], target.groups)
                log_center = float(np.average(native.log_gap, weights=native.weights[native.valid_indices]))
                contexts.append(dict(grouping=grouping, fold=int(fold['fold']), train_signature=fold['train_signature'],
                    training_rows=len(train), confidence_parameters=theta[4:].tolist(), initial_confidence_parameters=initial[4:].tolist(),
                    intercept_near_lower_bound=bool(theta[4] - BOUNDS[4, 0] <= 1e-3),
                    slope_near_initial=bool(abs(theta[5] - initial[5]) <= 1e-3),
                    exact_gap_support_size=len(support.gaps), weighted_TRAIN_log_gap_center=log_center,
                    logit_intercept_at_TRAIN_center=float(theta[4] + theta[5] * log_center),
                    stochastic_dominance_violations=pairs,
                    empirical_monotone_group_C_MAE_lower_bound=max([p['pair_absolute_error_sum_lower_bound'] for p in pairs] + [0.]) / len(target.groups),
                    original_confidence_attempt=param['calibration']['confidence_attempt']))
        tasks[task] = dict(contexts=contexts, intercept_lower_bound_contexts=sum(c['intercept_near_lower_bound'] for c in contexts),
            slope_near_initial_contexts=sum(c['slope_near_initial'] for c in contexts),
            contexts_with_empirical_dominance_violation=sum(bool(c['stochastic_dominance_violations']) for c in contexts),
            maximum_TRAIN_group_C_order_reversal=max([p['human_TRAIN_mean_C_difference'] for c in contexts for p in c['stochastic_dominance_violations']] + [0.]))
    result = dict(schema='current_R10_TRAIN_confidence_constraint_diagnostic_v1', status='verified_descriptive_only', tasks=tasks,
        original_comparison=dict(path=str(summary_path), sha256=sha(summary_path)),
        protocol=dict(path=plan['protocol'], sha256=sha(plan['protocol'])), native_bank=dict(path=plan['bank'], sha256=sha(plan['bank'])),
        code_sha256=sha(__file__), new_parameter_evaluations=0, new_fits=0, new_native_paths=0,
        held_outcomes_evaluated=False, model_selected=False, raw_human_values_changed=False, acceptance_changed=False,
        caveats=['Local convergence or an initial-value/bound hit alone is not proof of optimizer failure.',
                 'Dominance uses finite observed TRAIN native distributions and human condition means; not a population rejection or a confidence interval.',
                 'The bound concerns the same increasing raw-gap score. It does not apply to a different time/normalized/post-decision score or changed native inputs.',
                 'A positive descriptive bound may be much smaller than current error or the registered human margin; it does not prove acceptance is impossible.'],
        next_action='Keep the current frozen compression comparison unchanged. After its review, distinguish calibration geometry from score information with a registered TRAIN-only equal-budget control if confidence still limits fit.',
        wall_seconds=time.monotonic()-started, goal_complete=False)
    output.parent.mkdir(parents=True, exist_ok=True); write(output, result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); r = audit(a.output)
    print(json.dumps({t: {k: v for k, v in d.items() if k != 'contexts'} for t, d in r['tasks'].items()}))
