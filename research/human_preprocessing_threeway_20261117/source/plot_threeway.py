"""Plot saved three-way confidence results; no recalculation or model fitting."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


NOISE = np.array([68, 74, 80, 86, 92])
COLORS = dict(raw='#202731', roshan='#ce731d', whole='#8057a8', native='#128578')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def array(value, k, name):
    result = np.asarray(value, dtype=float)
    require(result.shape == (k, 5) and np.isfinite(result).all(), f'Invalid saved {name}')
    return result


def band(ax, interval, index, k, color, alpha):
    lower = array(interval['lower95'], k, 'lower95')[index]
    upper = array(interval['upper95'], k, 'upper95')[index]
    require(np.all(lower <= upper), 'Inverted saved confidence interval')
    ax.fill_between(NOISE, lower, upper, color=color, alpha=alpha, linewidth=0, zorder=1)


def panel(ax, info, index):
    k = len(info['classes'])
    branches = info['branches']
    raw = branches['raw']
    roshan = branches['roshan_variance_C_only']
    whole = branches['any_endpoint_whole_trial']
    raw_c = array(raw['human']['C'], k, 'raw human C')
    invalid_c = array(branches['invalid_C_only']['human']['C'], k, 'invalid-C-only human C')
    require(np.array_equal(raw_c, invalid_c), 'Raw/invalid-C-only curves unexpectedly differ')
    band(ax, raw['human_C_interval'], index, k, COLORS['raw'], .08)
    band(ax, roshan['human_C_interval'], index, k, COLORS['roshan'], .13)
    band(ax, raw['model']['candidate']['C_interval'], index, k, COLORS['native'], .18)
    ax.plot(NOISE, raw_c[index], color=COLORS['raw'], lw=1.9, marker='o', ms=4.5, zorder=4)
    ax.plot(NOISE, array(whole['human']['C'], k, 'whole-trial human C')[index],
            color=COLORS['whole'], lw=1.5, linestyle=(0, (4, 2)), marker='s',
            ms=6, markerfacecolor='none', markeredgewidth=1.2, zorder=5)
    ax.plot(NOISE, array(roshan['human']['C'], k, 'Roshan human C')[index],
            color=COLORS['roshan'], lw=1.9, marker='o', ms=4.5, zorder=6)
    ax.plot(NOISE, array(raw['model']['candidate']['C'], k, 'full native C')[index],
            color=COLORS['native'], lw=2, marker='D', ms=4, zorder=5)
    ax.plot(NOISE, array(roshan['model']['candidate']['C'], k, 'matched subset native C')[index],
            color=COLORS['roshan'], lw=1.8, linestyle=(0, (1, 2)), marker='^',
            ms=5, markerfacecolor='white', markeredgewidth=1.2, zorder=6)
    ax.set_title(info['classes'][index].capitalize(), loc='left', fontsize=13, weight='bold', pad=9)
    ax.set(xticks=NOISE, xlim=(66.7, 93.3), ylim=(0, 100), yticks=(0, 20, 40, 60, 80, 100),
           xlabel='Image noise (%)')
    ax.grid(axis='y', color='#dce1e5', lw=.7, alpha=.9)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#aeb8c1')
    ax.tick_params(color='#aeb8c1')


def summary(ax, tasks):
    ax.set_axis_off()
    ax.text(0, .99, 'The model stays frozen', transform=ax.transAxes,
            fontsize=13, weight='bold', va='top', color='#163f3a')
    ax.text(0, .86, 'Same circuit, same confidence map,\nthree archived native repeats.\nNo new fitting or simulation.',
            transform=ax.transAxes, fontsize=10.5, linespacing=1.5, va='top', color='#35414c')
    ax.text(0, .60, 'Human observations removed', transform=ax.transAxes,
            fontsize=11, weight='bold', va='top', color='#202731')
    lines = ['Invalid confidence: 0 in both tasks']
    for task, name in [('3class', '3 choices'), ('4class', '4 choices')]:
        counts = tasks[task]['counts']
        require(counts['invalid_C_count'] == 0, 'Expected no invalid confidence observations')
        total_images = counts['roshan_removed_images'] + counts['roshan_retained_images']
        lines.extend([
            f"{name}: Roshan {counts['roshan_removed_images']}/{total_images} images",
            f"Whole-trial: {counts['whole_trials_removed']}/{counts['original_trials']:,} trials",
        ])
    ax.text(0, .50, '\n'.join(lines).rstrip(), transform=ax.transAxes,
            fontsize=9.4, linespacing=1.35, va='top', color='#35414c')
    ax.text(0, .03, 'Roshan changes image composition;\nits model curve uses identical images.',
            transform=ax.transAxes, fontsize=9.4, linespacing=1.3, va='bottom', color=COLORS['roshan'])


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    require(not args.output.exists(), 'Choose a fresh output PNG; existing figures are preserved')
    require(args.output.suffix.lower() == '.png', 'Output must be a PNG file')
    report = json.loads(args.report.read_bytes())
    require(report['schema'] == 'threeway_human_preprocessing_frozen_native_comparison_v1',
            'Unexpected saved comparison schema')
    require(all(report[key] == 0 for key in ('new_native_paths', 'new_model_fits', 'new_observer_fits')),
            'Expected frozen native comparison without new fitting')
    tasks = report['tasks']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelsize': 10,
                         'xtick.labelsize': 9, 'ytick.labelsize': 9})
    fig, axes = plt.subplots(2, 4, figsize=(16.6, 9.1), sharey=True)
    for row, task in enumerate(('3class', '4class')):
        info = tasks[task]
        require(info['repeat_ids'] == [0, 1, 2] and info['confidence_map']['unchanged'] is True,
                'Unexpected native repeats or confidence calibration')
        for index in range(len(info['classes'])):
            panel(axes[row, index], info, index)
        axes[row, 0].set_ylabel(f"{len(info['classes'])} choices · {info['name']}\nMean confidence (0–100)",
                                fontsize=11, labelpad=12)
    summary(axes[0, 3], tasks)
    handles = [
        Line2D([], [], color=COLORS['raw'], lw=1.9, marker='o', ms=4,
               label='Human: raw = invalid-C-only'),
        Line2D([], [], color=COLORS['roshan'], lw=1.9, marker='o', ms=4,
               label='Human: Roshan image screen'),
        Line2D([], [], color=COLORS['whole'], lw=1.5, ls=(0, (4, 2)), marker='s',
               markerfacecolor='none', ms=5, label='Human: whole-trial screen'),
        Line2D([], [], color=COLORS['native'], lw=2, marker='D', ms=4,
               label='Native candidate: all images'),
        Line2D([], [], color=COLORS['roshan'], lw=1.8, ls=(0, (1, 2)), marker='^',
               markerfacecolor='white', ms=5, label='Native candidate: matched Roshan subset'),
    ]
    fig.suptitle('Confidence under three preprocessing rules', x=.065, y=.98, ha='left',
                 fontsize=22, weight='bold', color='#202731')
    fig.text(.065, .936, 'Same human cohort · Frozen Wang native R3 · Locked confidence calibration · No new fitting',
             fontsize=11, color='#53616d')
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.057, .904), ncol=3,
               frameon=False, fontsize=9.5, handlelength=2.6, columnspacing=2.1, labelspacing=.9)
    fig.text(.065, .059,
             'Shading: stored 95% intervals for raw and Roshan humans (people × source images), '
             'and full-corpus native candidate (actual R3 repeat blocks).',
             fontsize=9, color='#53616d')
    fig.text(.065, .035,
             'Intervals condition on fixed masks; whole-trial/subset lines show means. '
             'The same C-image mask is used; one t11 image lacks a unique native decision and confidence.',
             fontsize=9, color='#53616d')
    fig.subplots_adjust(left=.065, right=.983, top=.79, bottom=.13, hspace=.39, wspace=.21)
    fig.savefig(args.output, dpi=180, facecolor='white')
    plt.close(fig)
    print(str(args.output.resolve()))


if __name__ == '__main__':
    main()
