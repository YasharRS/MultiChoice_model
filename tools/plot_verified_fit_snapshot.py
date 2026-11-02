"""Plot the sealed completed human comparison without fitting or model selection."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import time
import zipfile

import numpy as np


CLASSES = {'3class': ('Cow', 'Dog', 'Horse'), '4class': ('Car', 'Cow', 'Cup', 'Pear')}
COLORS = {'human': '#172b42', 'reference': '#d17c28', 'pipeline': '#008c91', 'noimage': '#9198a2'}
LABELS = {'human': 'Human (20 people)', 'reference': 'Matched reference',
          'pipeline': 'Current candidate', 'noimage': 'No-image control'}
METRICS = ('choice_jsd', 'accuracy_mae', 'DT_mean_mae_s', 'RT_mean_mae_s', 'C_mean_mae')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def binding(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size)


def require(record):
    if sha(record['path']) != record['sha256']:
        raise ValueError('Saved scientific binding changed: ' + record['path'])


def arm(comparison, task, name):
    q = comparison['results'][task]['source'][name]
    return q if name == 'noimage' else q['selected']


def curve(oof, side, metric):
    noises = sorted({r['noise_level'] for r in oof['curves']})
    values = []
    for noise in noises:
        rows = [r for r in oof['curves'] if r['noise_level'] == noise]
        field = side + '_accuracy'
        y = [r[field] if metric == 'accuracy' else r[side][metric] for r in rows]
        if any(v is None or not math.isfinite(v) for v in y):
            raise ValueError('Do not impute a missing plotted response')
        values.append(float(np.average(y, weights=[r['validation_rows'] for r in rows])))
    return np.array(noises) * 100, np.array(values)


def plot(seal_path, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, MaxNLocator

    cpu, tick = time.process_time(), time.monotonic()
    seal_path, output = Path(seal_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Keep each scientific figure export immutable')
    seal = json.loads(seal_path.read_text(encoding='utf-8'))
    require(seal['comparison'])
    require(seal['TRAIN_review'])
    proof = json.loads(Path(seal['TRAIN_review']['path']).read_text(encoding='utf-8'))
    comparison = json.loads(Path(seal['comparison']['path']).read_text(encoding='utf-8'))
    if (comparison['status'] != 'complete' or proof['status'] != 'verified'
            or not comparison['selected_family_locked_before_held']
            or comparison['all_original_human_observations'] != 25200
            or comparison['subjects_per_task'] != 20 or comparison['native_repeats_per_image_per_head'] != 1):
        raise ValueError('Complete sealed R1 comparison and TRAIN-before-held proof required')
    snapshots = {}
    for task, classes in CLASSES.items():
        k = len(classes)
        snapshots[task] = {}
        human = None
        for name in ('reference', 'pipeline', 'noimage'):
            q = arm(comparison, task, name)
            if q['valid_folds'] != 5 or not q['all_required_folds_valid']:
                raise ValueError('Incomplete folds cannot become a complete figure')
            if len(q['oof']['curves']) != k * 5:
                raise ValueError('All five noise levels and classes required')
            h = np.array(q['oof']['human_confusion'])
            m = np.array(q['oof']['model_confusion'])
            if h.shape != (k, k + 2) or m.shape != (k, k + 2):
                raise ValueError('Keep explicit tie / no-choice columns')
            np.testing.assert_allclose(h.sum(1), 1, atol=1e-10)
            np.testing.assert_allclose(m.sum(1), 1, atol=1e-10)
            if human is not None:
                np.testing.assert_allclose(h, human, atol=1e-10)
            human = h
            if name != 'noimage':
                np.testing.assert_allclose(
                    [q['metrics']['weighted'][m] for m in METRICS],
                    [seal['summary'][task]['source'][name]['selected']['metrics'][m] for m in METRICS],
                    rtol=0, atol=1e-12)
            snapshots[task][name] = dict(
                curves=q['oof']['curves'], human_confusion=h.tolist(), model_confusion=m.tolist(),
                metrics=q['metrics']['weighted'],
                ratios=q['ratios_to_train_bootstrap']['weighted'])
    output.mkdir(parents=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white',
                         'svg.fonttype': 'none', 'savefig.dpi': 170})

    def save(fig, name):
        fig.savefig(output / (name + '.png'), dpi=170)
        fig.savefig(output / (name + '.svg'))
        plt.close(fig)

    def draw_curve(ax, task, metric):
        base = arm(comparison, task, 'pipeline')['oof']
        x, y = curve(base, 'human', metric)
        factor = 100 if metric == 'accuracy' else 1
        ax.plot(x, y * factor, 'o-', color=COLORS['human'], lw=2.5, ms=6, label=LABELS['human'], zorder=4)
        for name, marker, style in [('reference', '^', '--'), ('pipeline', 's', '-'), ('noimage', '.', ':')]:
            xx, yy = curve(arm(comparison, task, name)['oof'], 'model', metric)
            ax.plot(xx, yy * factor, marker=marker, ls=style, color=COLORS[name],
                    lw=2 if name != 'noimage' else 1.6, ms=5, label=LABELS[name])
        ax.set(xlabel='Gray-pixel noise (%)', xticks=x, xlim=(66, 94))
        ax.grid(alpha=.18)

    note = ('Five source-held-out folds; same 20 people/task, all 540 / 720 noisy stimuli. '
            'Adaptive internal comparison, not a new population test.')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9))
    fig.subplots_adjust(left=.075, right=.98, bottom=.22, top=.75, wspace=.23)
    for ax, task in zip(axes, CLASSES):
        draw_curve(ax, task, 'accuracy')
        ax.axhline(100 / len(CLASSES[task]), color='#a8a8a8', ls='-.', lw=1)
        ax.set(title=task.replace('class', ' choices'), ylabel='Correct choices (%)', ylim=(0, 100))
        ax.yaxis.set_major_locator(MultipleLocator(20))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .89), ncol=4, frameon=False, fontsize=10)
    fig.suptitle('Psychometric curves | matching human behavior is the target', fontsize=16, y=.98)
    fig.text(.075, .10, note, fontsize=9)
    fig.text(.075, .055, 'Chance lines: 33.3% / 25%. Ties and no-choice outcomes count as errors. No uncertainty bands shown.', fontsize=9)
    save(fig, '01_psychometric')

    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2))
    fig.subplots_adjust(left=.065, right=.985, bottom=.15, top=.84, hspace=.47, wspace=.27)
    ranges = {}
    for metric in ('DT', 'RT'):
        ys = [curve(arm(comparison, task, name)['oof'], side, metric)[1]
              for task in CLASSES for name in ('reference', 'pipeline', 'noimage') for side in ('human', 'model')]
        step = .2 if metric == 'DT' else .5
        ranges[metric] = math.ceil(max(float(np.max(y)) for y in ys) * 1.12 / step) * step
    for row, task in enumerate(CLASSES):
        for col, metric in enumerate(('DT', 'RT', 'C')):
            ax = axes[row, col]
            draw_curve(ax, task, metric)
            ax.set(title=task.replace('class', ' choices') + ' | ' + {'DT': 'decisionTimes', 'RT': 'reactionTimes', 'C': 'confidence'}[metric],
                   ylabel='Mean confidence (0–100)' if metric == 'C' else 'Mean reported time (s)',
                   ylim=(0, 100 if metric == 'C' else ranges[metric]))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .92), ncol=4, frameon=False, fontsize=10)
    fig.suptitle('Chronometric and confidence curves | saved held-out predictions', fontsize=16, y=.985)
    fig.text(.065, .073, note, fontsize=9)
    fig.text(.065, .045, 'Times/confidence use TRAIN-fitted reporting maps, conditional on unique neural choices. Wang latency is not human DT or RT.', fontsize=9)
    fig.text(.065, .018, 'Curves pool condition means. Reported MAE averages fold errors before pooling; visually close pooled curves can hide class/fold errors.', fontsize=9)
    save(fig, '02_times_and_confidence')

    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.4), gridspec_kw={'width_ratios': [1.15, 1.15, 1.15, 1.15]})
    fig.subplots_adjust(left=.055, right=.965, top=.85, bottom=.15, wspace=.35, hspace=.55)
    for row, (task, classes) in enumerate(CLASSES.items()):
        k = len(classes)
        human = np.array(arm(comparison, task, 'pipeline')['oof']['human_confusion'])
        matrices = [human] + [np.array(arm(comparison, task, name)['oof']['model_confusion']) for name in ('reference', 'pipeline')]
        names = ('Human', 'Reference', 'Current candidate')
        labels_x = list(classes) + ['Tie', 'None']
        for col, (name, matrix) in enumerate(zip(names, matrices)):
            ax = axes[row, col]
            im = ax.imshow(matrix * 100, vmin=0, vmax=100, cmap='Blues', aspect='equal')
            for i in range(k):
                for j in range(k + 2):
                    value = matrix[i, j] * 100
                    ax.text(j, i, f'{value:.0f}' if value >= 10 or value == 0 else f'{value:.1f}',
                            ha='center', va='center', fontsize=9, color='white' if value > 55 else '#172b42')
            ax.set(title=task.replace('class', ' choices') + ' | ' + name,
                   xticks=range(k + 2), xticklabels=labels_x, yticks=range(k), yticklabels=classes,
                   xlabel='Response', ylabel='True class' if col == 0 else '')
            ax.tick_params(axis='x', labelsize=9, rotation=30)
            ax.axvline(k - .5, color='#9ba5ad', ls=':', lw=1)
        ax = axes[row, 3]
        positions = np.arange(k + 2)
        for matrix, name, offset in zip(matrices, ('human', 'reference', 'pipeline'), (-.25, 0, .25)):
            ax.bar(positions + offset, matrix.mean(0) * 100, .23, color=COLORS[name], label=LABELS[name])
        ax.set(title='Response frequencies', xticks=positions, xticklabels=labels_x,
               ylabel='All responses (%)', ylim=(0, 60))
        ax.tick_params(axis='x', labelsize=9, rotation=30)
        ax.grid(axis='y', alpha=.16)
    fig.suptitle('Confusion and class bias | all five noise levels', fontsize=17, y=.975)
    handles_bias, labels_bias = axes[0, 3].get_legend_handles_labels()
    fig.legend(handles_bias, labels_bias, ncol=3, frameon=False, loc='upper center', bbox_to_anchor=(.5, .94), fontsize=10)
    colorbar = fig.colorbar(im, ax=axes[:, :3].ravel().tolist(), location='bottom', fraction=.025, pad=.20, shrink=.5)
    colorbar.set_label('Row percentage (%)', fontsize=9)
    fig.text(.055, .045, 'Rows include ties and no-choice outcomes and sum to 100%. Class-balanced frequencies; fixed Human / Reference / Candidate definitions.', fontsize=9)
    fig.text(.055, .019, 'K3 horse preference is reduced, not eliminated. A higher classification accuracy alone does not mean a better human fit.', fontsize=9)
    save(fig, '03_confusion_and_bias')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.subplots_adjust(left=.15, right=.98, bottom=.23, top=.76, wspace=.34)
    metric_names = ['Response pattern (JSD)', 'Accuracy error', 'Mean DT error', 'Mean RT error', 'Mean confidence error']
    for ax, task in zip(axes, CLASSES):
        yy = np.arange(len(METRICS))
        ax.axvspan(.15, 1, color='#e9f2ec')
        ax.axvline(1, color='#b34545', ls='--', lw=1.5)
        for name, offset, marker in [('reference', -.17, '^'), ('pipeline', 0, 's'), ('noimage', .17, 'o')]:
            values = [arm(comparison, task, name)['ratios_to_train_bootstrap']['weighted'][m] for m in METRICS]
            ax.scatter(values, yy + offset, color=COLORS[name], marker=marker, s=48, label=LABELS[name], zorder=4)
        ax.set(xscale='log', xlim=(.15, 20), ylim=(4.5, -.5), yticks=yy, yticklabels=metric_names,
               xlabel='Error / original human–human margin (log scale)', title=task.replace('class', ' choices'))
        ax.set_xticks([.2, .5, 1, 2, 5, 10, 20], labels=['0.2', '0.5', '1', '2', '5', '10', '20'])
        ax.grid(axis='x', alpha=.15)
    handles_error, labels_error = axes[0].get_legend_handles_labels()
    fig.legend(handles_error, labels_error, ncol=3, frameon=False, loc='upper center', bbox_to_anchor=(.5, .91), fontsize=10)
    fig.suptitle('Acceptance checks | lower is better; 1 is the original margin', fontsize=16, y=.99)
    fig.text(.06, .12, 'Ratios average fold errors relative to the original TRAIN-only human–human margins. The shaded region is within the margin.', fontsize=9)
    fig.text(.06, .078, 'Passing a mean endpoint is insufficient: choices, all validation endpoints, and matched controls must also pass. Overall human fit is NOT accepted.', fontsize=9)
    save(fig, '04_acceptance_checks')

    (output / 'plotted_data.json').write_text(json.dumps(dict(grouping='source', data=snapshots), indent=2, ensure_ascii=False), encoding='utf-8')
    files = [binding(p) for p in sorted(output.iterdir()) if p.is_file()]
    manifest = dict(schema='verified_completed_fit_snapshot_v1', seal=binding(seal_path),
                    comparison=seal['comparison'], TRAIN_review=seal['TRAIN_review'], source=binding(__file__),
                    human_rows=25200, subjects_per_task=20, noisy_images={'3class': 540, '4class': 720},
                    grouping='original five source folds',
                    context_specific_pipeline_not_single_identity=True, native_repeats_per_image_per_head=1,
                    independent_population_test=False, confidence_intervals_shown=False,
                    pooled_curves_are_not_foldwise_errors=True, display_selected_existing_families_only=True,
                    new_fits=0, new_native_paths=0, new_selection=False, human_fit_accepted=False, goal_complete=False,
                    actual_process_seconds=time.process_time() - cpu, wall_seconds=time.monotonic() - tick, files=files)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    archive = output.with_suffix('.zip')
    if archive.exists():
        raise FileExistsError('Do not overwrite a figure delivery')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(output.iterdir()):
            z.write(p, p.name)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError('Figure delivery CRC failure')
    print(json.dumps(dict(output=str(output), archive=binding(archive), new_fits=0, new_native_paths=0)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seal', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plot(args.seal, args.output)
