"""Plot independently reviewed paired choices, without inventing time/C fits."""
from pathlib import Path
import argparse
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from tools.seal_nmda_charge_image_review import read, meta, write_new
from tools.screen_class_mix_native import inputs
from behavioral.research.pooled_observation import make_target
from behavioral.pilot.observation import make_native


def plot(review, output):
    cpu, tick = time.process_time(), time.monotonic()
    review, output = Path(review), Path(output)
    if output.exists(): raise FileExistsError('Preserve every scientific figure export')
    proof = read(review)
    assert proof['status'] == 'verified' and meta(proof['producer']['path']) == proof['producer']
    report = read(proof['producer']['path'])
    reg, bank, fold, train, rows, scope = inputs(report['registration']['path'], report['native_bank']['path'])
    target = make_target(train, 4, norms=fold['norms'])
    models = {name: make_native(rr, 4) for name, rr in rows.items()}
    assert all(v.groups == target.groups for v in models.values())
    matrix = dict(human=target.matrix, **{k: v.matrix for k, v in models.items()})
    for name, values in matrix.items():
        np.testing.assert_allclose(values, report['response_matrices'][name], rtol=0, atol=1e-12)
    jobs = read(reg['jobs_manifest']['path'])
    classes = read(jobs['jobs'][0]['evidence_origin_manifest'])['classes']
    assert len(classes) == 4 and len(target.groups) == 20
    noise = sorted({g[0] for g in target.groups})
    colors = dict(human='#222222', reference='#2478aa', candidate='#cf6a2e')
    names = dict(human='Human', reference='Reference', candidate='Class mix')
    output.mkdir(parents=True)
    fig, ax = plt.subplots(2, 3, figsize=(13.5, 8.6), constrained_layout=True)
    for name, m in matrix.items():
        curve = [np.mean([m[i, label] for i, (level, label) in enumerate(target.groups) if level == n]) * 100 for n in noise]
        ax[0, 0].plot(noise, curve, 'o-', color=colors[name], label=names[name])
    ax[0, 0].set(xlabel='Noise level', ylabel='Correct choices (%)', ylim=(0, 102), title='Pooled psychometric curve')
    ax[0, 0].legend(fontsize=9); ax[0, 0].grid(alpha=.2)
    human_frequency = matrix['human'].mean(0)[:4]
    bias = {name: 100 * (matrix[name].mean(0)[:4] - human_frequency) for name in ('reference', 'candidate')}
    pos = np.arange(4)
    for offset, name in ((-.18, 'reference'), (.18, 'candidate')):
        ax[0, 1].bar(pos + offset, bias[name], width=.35, color=colors[name], label=names[name])
    span = max(5., np.ceil(max(np.abs(v).max() for v in bias.values()) / 5) * 5 + 1)
    ax[0, 1].set(xticks=pos, xticklabels=[c.title() for c in classes], ylim=(-span, span),
        ylabel='Response frequency minus human (pp)', title='Class-response bias')
    ax[0, 1].axhline(0, color='#555555', linewidth=.8); ax[0, 1].legend(fontsize=9)
    omissions = []
    for x, name in enumerate(('reference', 'candidate')):
        tie, timeout = matrix[name].mean(0)[4:] * 100
        ax[0, 2].bar(x, tie, color='#9471a6', label='Tie' if x == 0 else None)
        ax[0, 2].bar(x, timeout, bottom=tie, color='#b4b4b4', label='No decision' if x == 0 else None)
        omissions.append(tie+timeout)
        ax[0, 2].text(x, tie+timeout+.15, f'{tie+timeout:.2f}%', ha='center', fontsize=9)
    ax[0, 2].set(xticks=[0, 1], xticklabels=['Reference', 'Class mix'], ylabel='Native paths (%)',
        ylim=(0, max(5., 1.2 * max(omissions))), title='Unresolved native decisions')
    ax[0, 2].legend(fontsize=9)
    for column, name in enumerate(('human', 'reference', 'candidate')):
        m = np.stack([matrix[name][[i for i, (_, label) in enumerate(target.groups) if label == c]].mean(0) for c in range(4)])
        image = ax[1, column].imshow(m*100, vmin=0, vmax=100, cmap='Blues', aspect='auto')
        for y in range(4):
            for x in range(6):
                ax[1, column].text(x, y, f'{100*m[y,x]:.1f}', ha='center', va='center', fontsize=8,
                    color='white' if m[y,x] > .5 else '#222222')
        ax[1, column].set(xticks=np.arange(6), xticklabels=[c.title() for c in classes]+['Tie', 'None'],
            yticks=np.arange(4), yticklabels=[c.title() for c in classes],
            xlabel='Response', ylabel='Presented class', title=names[name] + ' response matrix (%)')
        ax[1, column].tick_params(axis='x', labelrotation=35)
    fig.colorbar(image, ax=ax[1, :], shrink=.8, label='Response probability (%)', pad=.025)
    passed = sum(report['choice_guards'].values())
    fig.suptitle('Frozen Vision -> full Wang: global evidence-mixing control\n'
        f'Source0 TRAIN:200noisy images,20people,R3; relative choice guards {passed}/5; no held/final fit', fontsize=13)
    artifacts = []
    for extension in ('png', 'pdf', 'svg'):
        path = output / ('K4_class_mix_native_choices.' + extension)
        fig.savefig(path, dpi=160, metadata={'Title': 'Reviewed TRAIN-only class-mix native choices'})
        artifacts.append(meta(path))
    plt.close(fig)
    write_new(output/'manifest.json', dict(status='exported_requires_visual_QA', independent_choice_review=meta(review),
        artifacts=artifacts, source0_TRAIN_only=True, no_new_time_or_confidence_fit=True,
        human_fit_accepted=False, goal_complete=False,
        actual_process_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-tick))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--review', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); plot(a.review, a.output)
