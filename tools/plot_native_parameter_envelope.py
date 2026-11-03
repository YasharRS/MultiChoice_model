"""Render sealed native envelope diagnostics with complete shared axis limits."""
from pathlib import Path
import argparse
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from behavioral.pilot.common import read, sha


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def render(review_path, output):
    tick, cpu = time.monotonic(), time.process_time()
    seal = read(review_path)
    if seal['status'] != 'verified' or seal['contexts_verified'] != 20 or seal['held_evaluation_performed']:
        raise ValueError('Complete independent ownTRAIN seal required')
    spec = seal['producer_report']
    if bind(spec['path']) != spec:
        raise ValueError('Independently reviewed report changed')
    report = read(spec['path'])
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve original figure and every render attempt')
    output.mkdir()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.3), sharex=True, sharey='col')
    maxima = [1., 1.]
    for ti, task in enumerate(('3class', '4class')):
        rows = [r for r in report['records'] if r['task'] == task and r['grouping'] == 'source']
        for col, (lower_key, point_key, margin, title) in enumerate((
            ('choice_JSD_lower_bound', 'point_choice_JSD', 'choice_jsd', 'Response-distribution error'),
            ('accuracy_MAE_lower_bound', 'point_accuracy_MAE', 'accuracy', 'Accuracy error'))):
            lower = [r['bounds'][lower_key]/r['original_TRAIN_margins'][margin] for r in rows]
            actual = [r['bounds'][point_key][r['eligible_arms'].index('reference')]/r['original_TRAIN_margins'][margin] for r in rows]
            maxima[col] = max(maxima[col], *lower, *actual)
            ax = axes[ti, col]
            ax.plot(range(5), actual, 'o-', label='Measured reference R3')
            ax.plot(range(5), lower, 's-', label='Optimistic lower bound, not a model')
            ax.axhline(1., color='#555555', ls='--', lw=1, label='Original TRAIN human margin')
            ax.set_title(task[0]+' choices: '+title)
            ax.set_ylabel('Error / original TRAIN human margin')
            ax.set_xticks(range(5))
            ax.grid(axis='y', alpha=.2)
            ax.set_axisbelow(True)
            for x, row in enumerate(rows):
                ax.annotate('n='+str(len(row['eligible_arms'])), (x, lower[x]),
                            xytext=(0, 8), textcoords='offset points', ha='center', fontsize=8)
    for col in range(2):
        for ax in axes[:, col]:
            ax.set_ylim(0., 1.15*maxima[col])
    for ax in axes[1]:
        ax.set_xlabel('OwnTRAIN source context (overlapping)')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Verified empirical Wang-bank diagnostic: frozen visual connector', fontsize=13)
    fig.text(.5, .025, 'n = eligible measured parameter settings. Each context sees common probes + its own GP point.\n'
             'An optimistic bound above 1 excludes these recorded matrices, not unmeasured settings or true neural probabilities.\n'
             'A low bound does not prove an achievable fit. Actual R3 frequencies; no new fit, held score or native run.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .105, 1, .95))
    artifacts = []
    for extension in ('png', 'pdf'):
        path = output/('source_envelope.'+extension)
        fig.savefig(path, dpi=160)
        artifacts.append(bind(path))
    plt.close(fig)
    receipt = dict(schema='sealed_native_envelope_figure_v29', TRAIN_review=bind(review_path),
                   source_sha256=sha(__file__), artifacts=artifacts,
                   reason='Original producer shared y-axis upper limit clipped K4 accuracy reference. Original source/report/figure preserved; explicit complete limits here.',
                   plotted_axis_maxima=[1.15*x for x in maxima], process_seconds=time.process_time()-cpu,
                   wall_seconds=time.monotonic()-tick, new_fits=0, held_evaluation_performed=False)
    (output/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--TRAIN-review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    render(args.TRAIN_review, args.output)
