"""Plot independently verified nominal controls; no human-fit claim."""
from pathlib import Path
import argparse
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from tools.seal_nmda_charge_image_review import read, meta, write_new


def plot(review, output):
    cpu, tick = time.process_time(), time.monotonic()
    review, output = Path(review), Path(output)
    if output.exists(): raise FileExistsError('Preserve every figure export')
    proof = read(review)
    assert proof['status'] == 'verified_control_only'
    assert meta(proof['producer']['path']) == proof['producer']
    producer = read(proof['producer']['path']); output.mkdir()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), constrained_layout=True)
    colors = {False: '#176a9b', True: '#d16b30'}
    for column, task in enumerate(('3class', '4class')):
        for off in (False, True):
            case = next(c for c in producer['cases'] if c['task'] == task and c['recurrence_off'] == off)
            label = 'Recurrence OFF' if off else 'Recurrence ON'
            points = case['thresholds']; selected = case['selected']
            axes[0, column].plot([v['threshold_Hz'] for v in points],
                [5 * v['background_crossings'] for v in points], 'o-', color=colors[off], label=label)
            axes[1, column].plot([p['gain'] for p in selected['preferred']],
                [100 * p['preferred_accuracy'] for p in selected['preferred']], 'o-', color=colors[off],
                label=label + f" (threshold {selected['threshold_Hz']:g} Hz)")
        axes[0, column].axhline(5, color='#727272', linestyle=':', label='Allowed: at most 1/20')
        axes[0, column].set(title=task.replace('class', '-choice') + ': zero sensory input',
            xlabel='Decision threshold (Hz)', ylabel='Circuits crossing threshold (%)', ylim=(-2, 105))
        axes[0, column].set_xticks([10, 15, 20, 25, 30, 35, 40])
        axes[1, column].set(title='After label-free threshold calibration',
            xlabel='Nominal sensory gain (40 Hz reference)', ylabel='Preferred-option decisions (%)', ylim=(-2, 105))
        axes[1, column].set_xscale('log', base=4)
        axes[1, column].set_xticks([1, 4, 16, 64], labels=['1', '4', '16', '64'])
        for ax in axes[:, column]:
            ax.grid(alpha=.22); ax.legend(fontsize=8.5)
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Full 2,000-neuron Wang: recurrence control and fair readout checks\n'
        '400 native control paths; no images or human fitting; primary-model policy unchanged', fontsize=13)
    artifacts = []
    for ext in ('png', 'pdf', 'svg'):
        path = output / ('recurrence_nominal_readout.' + ext)
        fig.savefig(path, dpi=160, metadata={'Title': 'Verified label-free recurrence controls'})
        artifacts.append(meta(path))
    plt.close(fig)
    write_new(output / 'manifest.json', dict(status='exported_requires_visual_QA',
        independent_review=meta(review), artifacts=artifacts,
        axes='Percent axes show full0to100 with slight marker padding; four gain values use log spacing',
        no_human_fit_or_recurrence_necessity_claim=True,
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--review', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); plot(a.review, a.output)
