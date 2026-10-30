"""Local measurement audit, not a Wang result or a model-selection score.

Draw hypothetical responses from each image's empirical human distribution and
measure the existing choice discrepancy at different native sample sizes. This
uses held-out outcomes to define an optimistic oracle only for the audit. It
cannot propose or select a circuit, threshold, connector or report calibration.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import rel_entr
from behavioral.pilot.common import read, write, sha
from behavioral.pilot.cohort import load_rows
from behavioral.pilot.observation import balanced_weights, choice_matrix


def sampling_errors(probabilities, groups, targets, repeats, draws, rng, *, coupling):
    """Return the same normalized JS with equal source weights per condition."""
    probabilities = np.asarray(probabilities, dtype=float)
    groups = np.asarray(groups, dtype=int)
    targets = np.asarray(targets, dtype=float)
    if (probabilities.ndim != 2 or targets.ndim != 2 or
            probabilities.shape[1] != targets.shape[1] or
            probabilities.shape[0] != len(groups) or not len(groups) or
            repeats < 1 or draws < 1 or not np.isfinite(probabilities).all() or
            np.any(probabilities < 0) or not np.allclose(probabilities.sum(1), 1) or
            set(groups) != set(range(len(targets))) or
            coupling not in ('independent_images', 'shared_quantiles')):
        raise ValueError('Invalid hypothetical response distribution or sampling protocol')
    errors = []
    cdf = probabilities.cumsum(axis=1)
    for _ in range(draws):
        shape = (len(probabilities), repeats) if coupling == 'independent_images' else (1, repeats)
        uniform = np.broadcast_to(rng.random(shape), (len(probabilities), repeats))
        choices = (uniform[:, :, None] >= cdf[:, None, :]).sum(axis=2)
        matrix = np.zeros_like(targets)
        for group in range(len(targets)):
            values = choices[groups == group].ravel()
            matrix[group] = np.bincount(values, minlength=targets.shape[1]) / len(values)
        middle = (targets + matrix) / 2
        errors.append(float(np.mean(np.sum(.5 * rel_entr(targets, middle) +
            .5 * rel_entr(matrix, middle), axis=1)) / np.log(2)))
    return np.asarray(errors)


def audit(human_root, cv_protocol, benchmark, task, output, *, draws=200,
          repeats=(1, 5, 10, 20), seed=0):
    human_root, cv_protocol, benchmark, output = map(Path, (human_root, cv_protocol, benchmark, output))
    if output.exists():
        raise FileExistsError('Preserve the measurement audit as a separate immutable result')
    protocol = read(cv_protocol)
    binding = protocol['binding']
    if (binding['cohort_sha256'] != sha(human_root / 'cohort.json') or
            binding['trials_sha256'] != sha(human_root / 'trials.csv') or
            binding['observation_sha256'] != sha(ROOT / 'behavioral/pilot/observation.py')):
        raise ValueError('Human folds or the registered choice metric changed')
    k = int(task[0])
    sources = binding['folds']['source']
    rows = [r for r in load_rows(human_root, task) if r['source_id'] in sources]
    limit = read(benchmark)['thresholds_95']['choice_jsd']
    image_rows = defaultdict(list)
    for row in rows:
        image_rows[row['source_id'], row['noise_level']].append(row)
    probabilities = {key: np.bincount([r['choice_vision'] for r in values], minlength=k+2) / len(values)
                     for key, values in image_rows.items()}
    rng = np.random.default_rng(seed)
    results = []
    for grouping, mapping in binding['folds'].items():
        field = 'source_id' if grouping == 'source' else 'subject_id'
        for fold in range(5):
            target_rows = [r for r in rows if mapping[r[field]] == fold]
            groups, target = choice_matrix(target_rows, k, True, balanced_weights(target_rows, True))
            group_index = {group: i for i, group in enumerate(groups)}
            images = sorted({(r['source_id'], r['noise_level']) for r in target_rows})
            labels = {key: image_rows[key][0]['true_label_vision'] for key in images}
            indices = [group_index[(float(key[1]), labels[key])] for key in images]
            p = [probabilities[key] for key in images]
            for coupling in ('independent_images', 'shared_quantiles'):
                for repeat in repeats:
                    values = sampling_errors(p, indices, target, repeat, draws, rng, coupling=coupling)
                    results.append(dict(grouping=grouping, fold=fold, hypothetical_paths_per_image=repeat,
                        coupling=coupling, images=len(images), human_trials=len(target_rows),
                        mean=float(values.mean()), median=float(np.median(values)),
                        q025=float(np.quantile(values, .025)), q975=float(np.quantile(values, .975)),
                        fraction_within_registered_human95=float(np.mean(values <= limit))))
    summary = []
    for grouping in binding['folds']:
        for coupling in ('independent_images', 'shared_quantiles'):
            for repeat in repeats:
                selected = [r for r in results if r['grouping'] == grouping and
                    r['coupling'] == coupling and r['hypothetical_paths_per_image'] == repeat]
                summary.append(dict(grouping=grouping, coupling=coupling,
                    hypothetical_paths_per_image=repeat,
                    mean_jsd=float(np.mean([r['mean'] for r in selected])),
                    mean_fraction_within_human95=float(np.mean([
                        r['fraction_within_registered_human95'] for r in selected]))))
    result = dict(schema='hypothetical_choice_sampling_audit_v1', status='complete', task=task,
        model_selection_allowed=False, circuit_or_connector_parameters_selected=False,
        new_wang_paths=0, simulated_draws_are_not_neural_repetitions=True,
        distributions='Per-image empirical human choice frequencies pooled across the same20 subjects, including validation observations: an optimistic measurement oracle, not a fitted predictive model.',
        limitations=['Finite empirical human probabilities; not a theorem or lower bound on model error.',
            'Independent images and shared inverse-CDF quantiles are stylized covariance scenarios; actual neural stream covariance is not measured here.',
            'No time/confidence results and no change to the fixed human95 thresholds or model-selection loss.'],
        registered_human_choice95=limit, draws=draws, seed=seed,
        cv_protocol_sha256=sha(cv_protocol), benchmark_sha256=sha(benchmark),
        cohort_sha256=binding['cohort_sha256'], trials_sha256=binding['trials_sha256'],
        observation_sha256=binding['observation_sha256'], audit_source_sha256=sha(Path(__file__)),
        summary=summary, folds=results, goal_complete=False)
    write(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('human-root', 'cv-protocol', 'benchmark', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--task', choices=('3class', '4class'), required=True)
    parser.add_argument('--draws', type=int, default=200)
    args = parser.parse_args()
    result = audit(args.human_root, args.cv_protocol, args.benchmark, args.task, args.output, draws=args.draws)
    print({'status': result['status'], 'task': result['task'], 'new_wang_paths': 0})
