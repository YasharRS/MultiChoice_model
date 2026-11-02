"""Render existing held-out-source summaries; no fitting or new bootstrap."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from behavioral.pilot.common import read, sha
from tools.export_current_best_human_fit import points


def export(report_path, output):
    report_path, output = Path(report_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve each plot snapshot')
    report = read(report_path)
    if report['schema'] != 'background_drive_human_R1_comparison_v1' or report['independent_selection_review']['status'] != 'verified':
        raise ValueError('Independent registered TRAIN selection must be reviewed first')
    output.mkdir(parents=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.titleweight': 'bold', 'svg.fonttype': 'none'})
    keys = ('accuracy', 'DT', 'RT', 'C'); colors = {'human': '#203847', 'selected': '#087f8c', 'reference': '#b17c45', 'noimage': '#929ba4', 'histogram': '#9164ad'}
    collapsed = {}; rows = []
    for task, data in report['tasks'].items():
        source = data['source']; collapsed[task] = {}
        for key in keys:
            collapsed[task][key] = {}
            for name in ('selected', 'reference', 'noimage'):
                arm = source[name] if name == 'noimage' else source[name]['parametric']
                if arm['oof'] is None:
                    raise ValueError('Incomplete mean predictions; retain numerical report without plotting invented values')
                x, values = points(arm, 'model', key)
                collapsed[task][key][name] = values
                if name == 'selected':
                    _, h = points(arm, 'human', key); collapsed[task][key]['human'] = h
                for i, noise in enumerate(x):
                    rows.append(dict(task=task, noise_percent=float(noise), endpoint=key, model=name,
                        human=float(collapsed[task][key]['human'][i]), prediction=float(values[i])))
            if key == 'C':
                _, values = points(source['selected']['histogram'], 'model', key)
                collapsed[task][key]['histogram'] = values
    ranges = {'accuracy': (0, 100)}
    for key in keys[1:]:
        values = np.concatenate([values for task in collapsed.values() for values in task[key].values()])
        step = .05 if key == 'DT' else .1 if key == 'RT' else 5.
        pad = max(.10*float(np.ptp(values)), .35*step)
        lo, hi = max(0., np.floor((values.min()-pad)/step)*step), np.ceil((values.max()+pad)/step)*step
        ranges[key] = lo, min(100., hi) if key == 'C' else hi
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.5))
    fig.subplots_adjust(left=.075, right=.985, top=.80, bottom=.23, wspace=.34, hspace=.62)
    titles = ('Choice accuracy', 'Mean decisionTimes', 'Mean reactionTimes', 'Mean confidence')
    labels = ('Correct responses (%)', 'Reported time (s)', 'Reported time (s)', 'Confidence (0–100)')
    for r, task in enumerate(('3class', '4class')):
        for c, key in enumerate(keys):
            ax = axes[r, c]; scale = 100 if key == 'accuracy' else 1
            for name, values in collapsed[task][key].items():
                style = dict(human='o-', selected='s-', reference='^--', noimage=':', histogram='D--')[name]
                ax.plot(x, values*scale, style, color=colors[name], ms=4, lw=1.7 if name in ('human', 'selected') else 1.2)
            if key == 'accuracy':
                ax.axhline(100/int(task[0]), color='#bdc4c9', ls=':', lw=.9)
            ax.set(title=titles[c], xlabel='Gray-pixel noise (%)', ylabel=labels[c], xticks=x, ylim=ranges[key]); ax.grid(alpha=.17)
        axes[r, 0].text(-.28, .5, task[0]+' CHOICES', rotation=90, transform=axes[r, 0].transAxes,
            ha='center', va='center', weight='bold', color=colors['selected'], fontsize=12)
    fig.suptitle('Native Wang background operating point | reviewed human comparison', fontsize=16, y=.975)
    fig.text(.5, .924, 'Same 20 participants per task · all 540 / 720 noisy stimuli · source-grouped internal validation', ha='center', fontsize=10.5)
    names = [('human', 'Human'), ('selected', 'Own-TRAIN selected'), ('reference', 'Unchanged paired R1'), ('noimage', 'No-image TRAIN control'), ('histogram', 'Selected + histogram C')]
    handles = [Line2D([], [], color=colors[n], marker='o' if n == 'human' else 's', ls=':' if n == 'noimage' else '-', label=label) for n, label in names]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52, .895), ncol=5, frameon=False, fontsize=9)
    notes = ['Full 2,000-neuron Wang; SNN, connector, sensory input and readout fixed. Native background coefficient varies; R1 per setting.',
        'Only the native coefficient is selected per TRAIN fold; reference TRAIN report maps are reused without refitting. DT / RT / C are empirical reports.',
        'Means condition on unique neural decisions; ties and timeouts remain explicit choice errors. No invented missing responses.',
        'Point means shown; no uncertainty band or new bootstrap. Focused time/confidence axes contain all displayed curves.',
        'Adaptive internal pilot; not a locked R10 confirmation or an independent final test. Human-fit acceptance remains unproven.']
    for i, note in enumerate(notes):
        fig.text(.075, .115-i*.024, note, fontsize=8.8, color='#4f5f69')
    for ext in ('png', 'svg'):
        fig.savefig(output/('psychometric_chronometric_confidence.'+ext), dpi=180, facecolor='white')
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11.3, 8.1)); fig.subplots_adjust(left=.10, right=.86, top=.87, bottom=.24, hspace=.68, wspace=.34)
    for r, task in enumerate(('3class', '4class')):
        data = report['tasks'][task]; k = len(data['classes']); names = data['classes']+['Tie', 'No choice']
        oof = data['source']['selected']['parametric']['oof']
        for c, side in enumerate(('human', 'model')):
            ax = axes[r, c]; matrix = np.array(oof[side+'_confusion'])*100
            np.testing.assert_allclose(matrix.sum(1), 100., rtol=0, atol=1e-8)
            im = ax.imshow(matrix, vmin=0, vmax=100, cmap='Blues', aspect='auto')
            for (i, j), value in np.ndenumerate(matrix):
                ax.text(j, i, f'{value:.1f}', ha='center', va='center', color='white' if value > 55 else '#203847', fontsize=10)
            ax.set(title=f'{k} choices · '+('Human' if side == 'human' else 'Selected connected model'), xticks=range(k+2), xticklabels=names,
                yticks=range(k), yticklabels=data['classes'], xlabel='Response', ylabel='True class'); ax.tick_params(axis='x', rotation=30)
    cax = fig.add_axes([.89, .29, .02, .48]); fig.colorbar(im, cax=cax, label='Row percentage (%)')
    fig.suptitle('Response patterns | same reviewed source-held-out predictions', fontsize=15, y=.97)
    fig.text(.10, .085, 'One native R1 trajectory per image / setting; human and model sample sizes differ. All missing choices retained.', fontsize=9)
    fig.text(.10, .045, 'Adaptive internal selection and empirical report calibration; no independent final-population claim.', fontsize=9)
    for ext in ('png', 'svg'):
        fig.savefig(output/('confusion_matrices.'+ext), dpi=180, facecolor='white')
    plt.close(fig)
    with (output/'curves.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    manifest = dict(status='exported', source_report=str(report_path), source_report_sha256=sha(report_path),
        plotting_code_sha256=sha(__file__), new_fits=0, new_bootstraps=0, new_native_repetitions=0, human_fit_accepted=False,
        files={p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in output.iterdir()})
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--report', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); print(json.dumps(dict(status=export(args.report, args.output)['status'])))
