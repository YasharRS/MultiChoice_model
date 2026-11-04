"""Original five-noise stimuli, exact sensory inputs, and saved native Wang responses.

Read-only scientific export: no fitting, simulation, or human-outcome selection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools import export_best_fit_neural_figures as frozen

NOISES = (.68, .74, .80, .86, .92)


def prepare(output):
    output = Path(output).resolve()
    old = ROOT.parent / 'work/pooled_human_fit_20261104_v30/best_fit_neural_explanations_02'
    seal = frozen.read(ROOT / 'research/BEST_FIT_NEURAL_FIGURES_20261104_v30.json')
    manifest = frozen.read(frozen.bound(seal['manifest']['path'], seal['manifest']['sha256']))
    plan = frozen.read(frozen.bound(manifest['plan']['path'], manifest['plan']['sha256']))
    for task, spec in plan['tasks'].items():
        proof = frozen.read(frozen.bound(spec['spike_cache_proof']['path'], spec['spike_cache_proof']['sha256']))
        all_rows = frozen.read(frozen.bound(proof['splits']['test_noisy']['samples_path'],
                                            proof['splits']['test_noisy']['samples_sha256']))
        sources = {r['label']: r['source_id'] for r in spec['selected']}
        spec['selected'] = [next(r for r in all_rows if r['source_id'] == sources[c] and r['noise_level'] == n)
                            for c in range(len(spec['classes'])) for n in NOISES]
        if len({r['row_index'] for r in spec['selected']}) != 5 * len(spec['classes']):
            raise ValueError('Five different original noise stimuli required per source')
    plan.update(schema='five_original_noise_image_native_response_plan_v32',
                selection='Same outcome-independent SHA-ranked source per class as the sealed prior export; all five original noisy variants, no outcome selection.',
                source_example_manifest=seal['manifest'], source_export=str(old),
                attribution=None, new_fits=0, new_neural_paths=0, held_human_outcomes_read=False)
    output.mkdir(parents=True, exist_ok=False)
    frozen.write(output / 'plan.json', plan)
    # Reuse already preserved exact JPEGs; only missing three noise levels are fetched.
    prior = frozen.read(old / 'image_provenance.json')
    images = []
    import shutil
    wanted = {(t, r['row_index']) for t, s in plan['tasks'].items() for r in s['selected']}
    for im in prior['images']:
        if (im['task'], im['index']) in wanted:
            p = frozen.bound(im['path'], im['expected_sha256'])
            target = output / 'inputs' / im['task'] / p.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
            images.append(dict(im, path=str(target)))
    return dict(status='prepared', images=sum(len(v['selected']) for v in plan['tasks'].values()),
                preserved_JPEGs_reused=len(images))


def render(output):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from PIL import Image

    output = Path(output).resolve()
    if (output / 'manifest.json').exists():
        raise FileExistsError('Preserve earlier verified exports')
    plan = frozen.read(output / 'plan.json')
    frozen.bound(plan['protected_best']['path'], plan['protected_best']['sha256'])
    image_records = frozen.read(output / 'image_provenance.json')['images']
    image_lookup = {(im['task'], im['index']): im for im in image_records}
    colors = {'car': '#3769ae', 'cow': '#008b95', 'dog': '#e68a00',
              'horse': '#9850ac', 'cup': '#9352a3', 'pear': '#23834e'}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'savefig.facecolor': 'white'})
    results, arrays = {}, {}
    for task, spec in plan['tasks'].items():
        model, evidence_file, contrast, gain, model_source = frozen.mapping_for(task)
        with np.load(evidence_file, allow_pickle=False) as z:
            evidence = z['evidence'].copy()
        rates, image_checks = {}, []
        for row in spec['selected']:
            i = row['row_index']
            e = evidence[i]
            if e.shape != (30, len(spec['classes'])) or not np.isfinite(e).all() or np.any(e < 0):
                raise ValueError('Invalid frozen raw evidence')
            rates[i] = (contrast * e + (1-contrast) * e.mean(axis=1, keepdims=True)) * (40*gain/model.positive_scale95)
            im = image_lookup[task, i]
            path = frozen.bound(im['path'], im['expected_sha256'])
            if im['relative_path'].split('/')[-1] != path.name:
                raise ValueError('Original JPEG identity mismatch')
            image_checks.append(dict(index=i, source_id=row['source_id'], noise_level=row['noise_level'],
                                     original_JPEG=frozen.bind(path)))
        native = {}
        # Limit decoded full-batch memory while keeping exact native replay.
        for label in range(len(spec['classes'])):
            sub = dict(spec, selected=[r for r in spec['selected'] if r['label'] == label])
            native.update(frozen.native_rows(task, sub, rates))
        input_max = max(float(r.max()) for r in rates.values()) * 1.07
        output_max = max(25., max(float(n['rates'].max()) for n in native.values()) * 1.07)
        figures = []
        for label, cls in enumerate(spec['classes']):
            selected = [r for r in spec['selected'] if r['label'] == label]
            if tuple(r['noise_level'] for r in selected) != NOISES:
                raise ValueError('Noise order changed')
            fig = plt.figure(figsize=(18.5, 10.0))
            gs = fig.add_gridspec(3, 5, height_ratios=[1.25, 1, 1.35],
                                  left=.067, right=.985, top=.84, bottom=.14,
                                  hspace=.45, wspace=.25)
            for col, row in enumerate(selected):
                i = row['row_index']; n = native[i]; p = n['endpoint']
                path = image_lookup[task, i]['path']
                ax = fig.add_subplot(gs[0, col])
                with Image.open(path) as image:
                    ax.imshow(image.convert('RGB'))
                ax.set_axis_off()
                ax.set_title(f"{100*row['noise_level']:.0f}% noise", fontsize=14, weight='bold', pad=8)
                ax = fig.add_subplot(gs[1, col])
                ax.axvspan(50, 1050, color='#e9f2f4', zorder=0)
                for k, name in enumerate(spec['classes']):
                    ax.stairs(np.r_[0., rates[i][:, k], 0.], np.r_[0., n['boundaries'], 1200.],
                              color=colors[name], lw=1.6)
                ax.set(xlim=(0, 1200), ylim=(0, input_max), xticks=[0, 500, 1000])
                ax.grid(alpha=.18)
                ax.set_xlabel('Model time (ms)')
                if col == 0: ax.set_ylabel('Sensory input (Hz)')
                ax = fig.add_subplot(gs[2, col])
                ax.axvspan(50, 1050, color='#e9f2f4', zorder=0)
                for k, name in enumerate(spec['classes']):
                    ax.plot(n['clock'][::10], n['rates'][k, ::10], color=colors[name], lw=1.2)
                ax.axhline(20., color='#56616e', ls=':', lw=1.)
                pred = spec['classes'][p['choice']].title() if p['choice'] >= 0 else ('Tie' if p['tie'] else 'No decision')
                if p['L_s'] is not None:
                    ax.axvline(50+1000*p['L_s'], color='#253547', ls='--', lw=1.)
                    text = f"Choice: {pred}\nLatency: {1000*p['L_s']:.1f} ms"
                else:
                    text = pred
                ax.text(.98, .95, text, transform=ax.transAxes, ha='right', va='top', fontsize=9,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=.88, pad=2))
                ax.set(xlim=(0, 3000), ylim=(0, output_max), xticks=[0, 1000, 2000, 3000], xlabel='Simulation time (ms)')
                if col == 0: ax.set_ylabel('Wang population rate (Hz)')
                ax.grid(alpha=.18)
                key = f'{task}_{i}'
                arrays[key+'_sensory_Hz'] = rates[i]
                arrays[key+'_Wang_rate_Hz_1ms_display'] = n['rates'][:, ::10].astype(np.float32)
            source = selected[0]['source_id'].split('/')[-1]
            fig.suptitle(f'{len(spec["classes"])} choices | {cls.title()} | original image → input → Wang decision',
                         fontsize=19, weight='bold', y=.978)
            fig.text(.5, .935, f'Same source: {source} | all five original noise levels | same frozen class connections',
                     ha='center', color='#43556a', fontsize=12)
            handles = [Line2D([], [], color=colors[c], lw=2, label=c.title()) for c in spec['classes']]
            handles += [Line2D([], [], color='#56616e', ls=':', label='20 Hz threshold'),
                        Line2D([], [], color='#253547', ls='--', label='Decision time')]
            fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .917), ncol=len(handles), frameon=False)
            scope = 'human-TRAIN source_0 head; contrast 0.25; native R1' if task == '3class' else 'visual-TRAIN head; native R10 identity, repeat 0 shown'
            fig.text(.067, .075, f'Protected best: {scope}. Gain {gain:g}; fixed clean-TRAIN scale. No model or observer was refitted.\n'
                     'Shading: assumed sensory window 50–1050 ms. Input curves are Poisson rates per neuron (Hz), not electrical current (nA).\n'
                     'Wang: saved 2,000-neuron circuit; 240-neuron selective pools; 50 ms causal rate and 50 ms dwell. One real trajectory per image.\n'
                     'Dashed line marks the saved decision; latency is measured from sensory onset and is not human DT/RT. Shared axes within each task.',
                     fontsize=9, color='#43556a', va='top', linespacing=1.5)
            files = []
            for ext in ('png', 'svg'):
                path = output / f'{task}_{cls}_five_noise_image_input_Wang.{ext}'
                fig.savefig(path, dpi=160)
                files.append(frozen.bind(path))
            plt.close(fig)
            figures.append(dict(stimulus_class=cls, source_id=selected[0]['source_id'], files=files))
        results[task] = dict(classes=spec['classes'], frozen_connector=model_source,
                             gain=gain, contrast=contrast, static_q95=model.positive_scale95,
                             figures=figures, image_checks=image_checks,
                             native_examples=[dict(index=i, endpoint=n['endpoint'], proof=n['proof']) for i, n in native.items()],
                             actual_input_and_native_endpoint_replay_verified=True)
    import html
    gallery = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Image → input → Wang, all five noises</title>',
               '<style>body{font:16px system-ui;margin:25px;color:#233348}img{width:100%;max-width:1800px}section{margin-bottom:40px}a{color:#00858d}</style>',
               '<h1>Original five-noise images → sensory input → actual Wang response</h1>',
               '<p>Same source and frozen class weights across all five columns. Saved real native trajectories; no new training or simulation. Neither task is an accepted full human fit.</p>']
    for task, result in results.items():
        for f in result['figures']:
            image = next(p for p in f['files'] if p['path'].endswith('.png'))
            gallery.append('<section><h2>'+html.escape(task+' · '+f['stimulus_class'].title())+'</h2><img src="'+Path(image['path']).name+'"></section>')
    (output / 'index.html').write_text('\n'.join(gallery)+'\n</html>', encoding='utf-8')
    np.savez_compressed(output / 'display_arrays.npz', **arrays)
    result = dict(schema='five_noise_original_inputs_actual_Wang_export_v32', status='verified_exports',
                  plan=frozen.bind(output/'plan.json'), tasks=results, images=len(image_records),
                  display_arrays=frozen.bind(output/'display_arrays.npz'), source=frozen.bind(__file__),
                  new_fits=0, new_neural_paths=0, held_human_outcomes_read=False,
                  input_units='sensory Poisson Hz per selective neuron, not electrical current nA',
                  responses='One saved physical native repeat0 trajectory, not an estimated per-image choice probability',
                  human_fit_accepted=False, goal_complete=False)
    frozen.write(output / 'manifest.json', result)
    return dict(status=result['status'], figures=sum(len(t['figures']) for t in results.values()), images=len(image_records))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--action', choices=('prepare', 'download', 'render'), required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    fn = frozen.download if a.action == 'download' else globals()[a.action]
    print(json.dumps(fn(a.output), allow_nan=False))
