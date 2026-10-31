"""Plot the locked R10 sampling diagnostic without fitting or selecting a model."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from behavioral.pilot.common import read, write, sha


def plot(comparison, output):
    comparison, output = Path(comparison).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Keep each scientific figure set immutable')
    binding = read(comparison/'binding.json')['binding']
    reports = {}
    for name in ('reference', 'candidate'):
        path = Path(binding[name])
        if sha(path) != binding[name+'_sha256']:
            raise ValueError('Frozen evaluation report changed')
        value = read(path)
        if (value['status'] != 'verified_without_refitting' or value['observation_parameters_changed']
                or value['optimized_fits'] or value['formal_human_fit_acceptance']):
            raise ValueError('Only unchanged frozen-observer diagnostics can be plotted here')
        description = Path(value['descriptive'])
        if sha(description) != value['descriptive_sha256']:
            raise ValueError('Behavioral descriptive values changed')
        reports[name] = dict(report=value, data=read(description))
    task = reports['reference']['report']['task']; k = int(task[0])
    classes = ['cow', 'dog', 'horse'] if k == 3 else ['car', 'cow', 'cup', 'pear']
    conditions = reports['reference']['data']['conditions']
    levels = sorted({r['noise_level'] for r in conditions})
    colors = dict(human='#263746', reference='#4b78b8', candidate='#159883')
    names = dict(human='Human (20 people)', reference='Locked reference', candidate='Locked kernel')
    metrics = [('accuracy', 'Accuracy', (0, 1.02)), ('DT', 'Mapped DT (s)', None),
               ('RT', 'Mapped RT (s)', None), ('C', 'Confidence (0-100)', (0, 100))]
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.facecolor': 'white', 'figure.facecolor': 'white'})
    output.mkdir(parents=True)

    def draw(ax, metric, label=None):
        for side in ('human', 'reference', 'candidate'):
            values = reports['reference' if side == 'human' else side]['data']['conditions']
            curve = []
            for level in levels:
                group = [r['human' if side == 'human' else 'model'][metric] for r in values
                         if r['noise_level'] == level and (label is None or r['label'] == label)]
                curve.append(np.mean([v for v in group if v is not None]))
            ax.plot(np.array(levels)*100, curve, 'o-', label=names[side], color=colors[side],
                    linewidth=2.4 if side == 'human' else 1.8, markersize=4)
        ax.set_xlabel('Gray-pixel noise (%)'); ax.grid(alpha=.16)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for ax, (metric, title, ylim) in zip(axes.flat, metrics):
        draw(ax, metric); ax.set_title(title)
        if ylim: ax.set_ylim(*ylim)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle(f'{task}: fresh R10 neural sampling, frozen human-observation mappings\n'
                 '40 sources / 200 noisy images; pooled calibration diagnostic, not new human validation', fontsize=12)
    fig.supxlabel('Class-balanced means. Model DT/RT/confidence condition on unique decisions; no uncertainty bands are implied.', fontsize=9)
    fig.savefig(output/'human_model.png', dpi=180); fig.savefig(output/'human_model.svg'); plt.close(fig)

    fig, axes = plt.subplots(k, 4, figsize=(14, 2.6*k), constrained_layout=True)
    for label in range(k):
        for column, (metric, title, ylim) in enumerate(metrics):
            ax = axes[label, column]; draw(ax, metric, label); ax.set_title(classes[label]+' — '+title)
            if ylim: ax.set_ylim(*ylim)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Per-class R10 diagnostics — fixed observers, same covered human stimuli', fontsize=13)
    fig.savefig(output/'by_class.png', dpi=160); fig.savefig(output/'by_class.svg'); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    first = reports['reference']['report']['fresh_native_score']
    matrices = [('Human', np.asarray(first['human_response_matrix'])),
                ('Locked reference', np.asarray(first['native_response_matrix'])),
                ('Locked kernel', np.asarray(reports['candidate']['report']['fresh_native_score']['native_response_matrix']))]
    for ax, (name, matrix) in zip(axes, matrices):
        matrix = matrix.reshape(len(levels), k, k+2).mean(axis=0)
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap='Blues', aspect='auto')
        ax.set_xticks(range(k+2), classes+['Tie', 'None'], rotation=35, ha='right')
        ax.set_yticks(range(k), classes); ax.set_title(name); ax.set_ylabel('True class')
        for i in range(k):
            for j in range(k+2):
                ax.text(j, i, f'{100*matrix[i,j]:.1f}', ha='center', va='center',
                        color='white' if matrix[i,j] > .55 else '#263746', fontsize=9)
    fig.colorbar(im, ax=axes, fraction=.02, label='Response probability')
    fig.suptitle('Confusion (%): equal weighting of all five noise levels; ties/timeouts kept')
    fig.savefig(output/'confusion.png', dpi=180); fig.savefig(output/'confusion.svg'); plt.close(fig)
    result = dict(status='complete', task=task, binding_sha256=sha(comparison/'binding.json'),
        source_sha256=sha(__file__), output_files={p.name:sha(p) for p in sorted(output.iterdir())},
        human_validation=False, observer_refitted=False, goal_complete=False)
    write(output/'figures.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); result = plot(args.comparison, args.output)
    print(json.dumps({key:result[key] for key in ('status', 'task', 'output_files')}))
