"""Plot independently verified input-support deficits; no fitting or scoring."""
from pathlib import Path
import argparse
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from behavioral.pilot.common import read, sha


def bind(p):
    return dict(path=str(Path(p).resolve()), sha256=sha(p))


def render(review_path, output):
    cpu, tick = time.process_time(), time.monotonic()
    review = read(review_path)
    if review['status'] != 'verified' or review['contexts_verified'] != 20 or review['held_evaluation_performed']:
        raise ValueError('Full independent TRAIN verification required')
    if bind(review['producer_report']['path']) != review['producer_report']:
        raise ValueError('Reviewed producer report changed')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Retain every rendered figure')
    output.mkdir()
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter
    fig, axes = plt.subplots(2, 3, figsize=(13.7, 7.9))
    summary = []
    for ti, (task, truth, response) in enumerate((('3class', 'cow', 'dog'), ('4class', 'pear', 'cup'))):
        data = [dict(context=c['context'], **d) for c in review['contexts']
                if c['task'] == task and c['grouping'] == 'source' for d in c['deficits']
                if d['true_class'] == truth and d['response'] == response and d['noise'] >= .86]
        if len(data) != 10:
            raise ValueError('Both registered noise levels and all5source contexts required')
        metrics = [
            [('Human response', lambda d: 100*d['human_group_frequency']),
             ('Maximum in measured bank', lambda d: 100*d['max_recorded_native_group_frequency'])],
            [('Full input window', lambda d: 100*d['raw_support']['full_window_target_mean']/d['raw_support']['full_window_strongest_other_mean']),
             ('Before native choice', lambda d: 100*d['raw_support']['before_native_decision']['target']/d['raw_support']['before_native_decision']['strongest_other'])],
            [('Any raw target evidence', lambda d: 100*d['raw_support']['full_window_target_positive_fraction']),
             ('Target leads before choice', lambda d: 100*d['raw_support']['before_native_decision']['leader'])]]
        for col, series in enumerate(metrics):
            ax = axes[ti, col]
            for number, (label, feature) in enumerate(series):
                means = []
                for level in (.86, .92):
                    values = np.array([feature(d) for d in data if d['noise'] == level])
                    x = level+(number-.5)*.009
                    ax.scatter(x+np.linspace(-.0015, .0015, len(values)), values, s=23,
                               color=('tab:blue', 'tab:orange')[number], alpha=.7,
                               label=label if level == .86 else None)
                    means.append(float(values.mean()))
                ax.plot(np.array([.86, .92])+(number-.5)*.009, means, '--', lw=1,
                        color=('tab:blue', 'tab:orange')[number])
            ax.set_xticks([.86, .92], ['0.86', '0.92'])
            ax.set_xlabel('Image noise level')
            ax.grid(axis='y', alpha=.2)
            ax.set_axisbelow(True)
            ax.set_xlim(.84, .94)
            ax.legend(fontsize=8)
        axes[ti, 0].set_title(task[0]+' choices: '+truth+' image → '+response+' response')
        axes[ti, 0].set_ylabel('Group response frequency (%)')
        axes[ti, 0].set_ylim(0, 40)
        axes[ti, 1].set_title('Raw target / strongest competitor')
        axes[ti, 1].set_ylabel('Target / rival mean evidence (%)')
        axes[ti, 1].set_yscale('log')
        axes[ti, 1].set_ylim(.1, 100)
        axes[ti, 1].set_yticks([.1, 1, 10, 100])
        axes[ti, 1].yaxis.set_major_formatter(ScalarFormatter())
        axes[ti, 2].set_title('Evidence exists versus leads')
        axes[ti, 2].set_ylabel('Human-target-weighted mass (%)')
        axes[ti, 2].set_ylim(0, 100)
        for level in (.86, .92):
            rows = [d for d in data if d['noise'] == level]
            value = dict(task=task, true_class=truth, response=response, noise=level, overlapping_contexts=5)
            for name, getter in [('human_frequency', lambda d:d['human_group_frequency']),
                                 ('maximum_recorded_native_frequency', lambda d:d['max_recorded_native_group_frequency']),
                                 ('raw_full_ratio_of_means', lambda d:d['raw_support']['full_window_target_mean']/d['raw_support']['full_window_strongest_other_mean']),
                                 ('raw_prefix_ratio_of_means', lambda d:d['raw_support']['before_native_decision']['target']/d['raw_support']['before_native_decision']['strongest_other'])]:
                values = [getter(d) for d in rows]
                value[name] = dict(minimum=min(values), maximum=max(values), descriptive_mean=float(np.mean(values)))
            summary.append(value)
    fig.suptitle('Verified ownTRAIN localization: missing human response alternatives', fontsize=14)
    fig.text(.5, .018, 'Each dot = one overlapping source-TRAIN context, not an independent replicate; dashed lines = descriptive means.\n'
             'Input support is weighted by actual human choices of the target; prefix uses only input before actual unique native choices.\n'
             'Recorded R3 frequencies and this selected diagnostic subset are not a new fit, true-probability bound or proof of SNN information loss.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .10, 1, .95))
    artifacts = []
    for extension in ('png', 'pdf'):
        path = output/('evidence_deficits.'+extension)
        fig.savefig(path, dpi=160)
        artifacts.append(bind(path))
    plt.close(fig)
    result = dict(schema='verified_Wang_evidence_deficit_figure_v29', TRAIN_review=bind(review_path),
                  source_sha256=sha(__file__), summary=summary, artifacts=artifacts,
                  process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick,
                  new_fits=0, new_native_paths=0, held_evaluation_performed=False)
    (output/'receipt.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--TRAIN-review', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    render(a.TRAIN_review, a.output)
