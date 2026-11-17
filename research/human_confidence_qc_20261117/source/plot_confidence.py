"""Display the aggregate confidence comparison; do not fit or select models."""
from pathlib import Path
import argparse
import json
import os
os.environ['MPLBACKEND'] = 'Agg'
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Preserve published figures; use a fresh output path')
    report = json.loads(args.report.read_bytes())
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharex=True, sharey=True)
    x = np.array([68, 74, 80, 86, 92])
    for row, task in enumerate(('3class', '4class')):
        item = report['tasks'][task]
        for column, name in enumerate(item['classes']):
            ax = axes[row, column]
            ax.plot(x, item['variants']['raw']['human_C'][column], 'o-', color='#24364b', label='Human: raw / DT-only', lw=2, ms=4)
            ax.plot(x, item['variants']['whole_trial']['human_C'][column], 'x--', color='#d58b13', label='Human: whole-trial removal', lw=1.8, ms=6)
            ax.plot(x, item['model_C']['candidate'][column], 's-', color='#008d98', label='Frozen native candidate + fixed C map', lw=2, ms=4)
            ax.plot(x, item['model_C']['reference'][column], ':', color='#8c93a0', label='Matched reference + same C map', lw=2)
            ax.set_title(f"{item['name']} | {name.title()}", fontsize=11)
            ax.set_ylim(0, 100)
            ax.set_xticks(x)
            ax.grid(alpha=.16)
            if column == 0:
                ax.set_ylabel('Mean confidence (0-100)')
            if row == 1:
                ax.set_xlabel('Gray-pixel noise (%)')
        if len(item['classes']) == 3:
            ax = axes[row, 3]
            ax.axis('off')
            lines = ['Confidence MAE (0-100)', 'DT-only -> whole-trial']
            for t in ('3class', '4class'):
                z = report['tasks'][t]
                a = z['variants']['DT_only']['metrics']['candidate']['C_mean_MAE_0_100']
                b = z['variants']['whole_trial']['metrics']['candidate']['C_mean_MAE_0_100']
                m = z['variants']['whole_trial']['C_human_human_margin']
                lines.extend(['', f"{z['name']}: {a:.2f} -> {b:.2f}", f'Human-human margin: {m:.2f}'])
            ax.text(.05, .82, '\n'.join(lines), va='top', fontsize=12, transform=ax.transAxes)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .93), ncol=2, frameon=False, fontsize=10)
    fig.suptitle('Confidence cleaning: whole-trial removal barely changes the mismatch', fontsize=16, y=.99)
    fig.text(.045, .035, 'All 25,200 original C ratings are finite and in range. The same 91 DT flags define whole-trial sensitivity. No new fitting.', fontsize=9)
    fig.text(.045, .01, 'Descriptive class-by-noise means; uncertainty is not re-estimated here. R3 candidates and confidence maps are unchanged. Neither task is fully accepted.', fontsize=9)
    fig.subplots_adjust(top=.78, bottom=.13, hspace=.3, wspace=.18)
    fig.savefig(args.output, dpi=140, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
