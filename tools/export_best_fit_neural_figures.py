"""Read-only explanations of the protected reviewed fits, not surrogate Grad-CAM.

Select examples by SHA256 among source-fold-0 held images, before reading any
model response. Read original pinned JPEGs, verified first-event caches, frozen
connectors and actual native Wang trajectories. No learning or simulation.
"""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
WORK = ROOT.parent / 'work'
B01 = WORK / 'pooled_human_fit_20261101'
HEAD3 = '9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591'
HEAD4 = '03ab44a8d98c7a2e80d1847a450060a20842b4130fb01264c744c8b1fd7bc14c'
RUN3 = '20261031t201300z-human-head-contrast-20261102t125721z'
RUN4 = '20261031t201300z-current-r10-20261101t213001z'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def bound(path, digest):
    path = Path(path).resolve()
    if sha(path) != digest:
        raise ValueError('Frozen source hash changed: ' + str(path))
    return path


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def write(path, obj):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)


def prepare(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    best_path = ROOT / 'research/CURRENT_BEST_FIT_DISPLAY_20261103.json'
    best = read(best_path)
    if (best['selected']['3class']['pipeline'] != 'current_confidence_pipeline'
            or best['selected']['4class']['pipeline'] != 'current_reference_R10_comparison_01'):
        raise ValueError('Protected reviewed fit identities changed')
    protocol_path = B01 / 'protocol_01.json'
    protocol = read(protocol_path)
    tasks = {}
    for task in ('3class', '4class'):
        proof_path = WORK / 'iterative_human_fit/20261031t201300z' / ('frozen_case_analysis_' + task) / 'verified/comparison.json'
        proof = read(proof_path)
        if proof['status'] != 'verified' or not proof['all_original_TEST_pixels_and_features_match']:
            raise ValueError('Verified original first-spike cache required')
        spec = proof['splits']['test_noisy']
        samples = read(bound(spec['samples_path'], spec['samples_sha256']))
        held = set(protocol['tasks'][task]['folds']['source'][0]['validation_ids'])
        selected = []
        for label, name in enumerate(proof['classes']):
            source = min((s for s in held if s.startswith(name + '/')),
                         key=lambda s: hashlib.sha256(('best-fit-figures-v1|' + s).encode()).hexdigest())
            for noise in (.68, .92):
                row = next(r for r in samples if r['source_id'] == source and r['noise_level'] == noise)
                if row['label'] != label:
                    raise ValueError('Original source/class mismatch')
                selected.append(row)
        run = WORK / 'kaggle_parallel_vision' / (RUN3 if task == '3class' else RUN4)
        endpoint = run / 'verified_01' / ('hhc-source_0-c0.25_endpoints.jsonl' if task == '3class' else '4class_endpoints.jsonl')
        expected_endpoint = ('a36268fa58649c0da65fd765b776fc1e88fc0f817f83339803707cece8d48ed0' if task == '3class'
                             else '43478151524cdf44b4913fec496b5bb1a8878fed657c1f96920b8a168e522a7c')
        bound(endpoint, expected_endpoint)
        tasks[task] = dict(classes=proof['classes'], selected=selected, spike_cache_proof=bind(proof_path),
                           endpoint=bind(endpoint), native_run=str(run), identity=proof['cases']['trained'])
    plan = dict(schema='protected_best_fit_explanation_plan_v1', protected_best=bind(best_path),
                protocol=bind(protocol_path), tasks=tasks,
                selection='One SHA256-ranked source per class from original source-fold-0 held sources; both 68% and 92% original noisy JPEGs. No response-dependent selection.',
                attribution='3x3 Conv3 feature-region deletion, all 400 channels/30 bins in a region removed. Frozen connector only; not pixel Grad-CAM or a simulated Wang decision intervention.',
                new_fits=0, new_neural_paths=0, held_human_outcomes_read=False)
    write(output / 'plan.json', plan)
    return dict(status='prepared', images=sum(len(t['selected']) for t in tasks.values()))


def download(output):
    """Fetch only 14 original small JPEGs, not a dataset archive; auth stays isolated."""
    from concurrent.futures import ThreadPoolExecutor
    from urllib.parse import urlsplit
    import requests
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
    from tools.kaggle_parallel_vision import account_client
    output = Path(output).resolve()
    plan = read(output / 'plan.json')
    pending, records = [], []
    with account_client(dict(account='yasharrs', profile='yasharrs')) as client:
        for task, value in plan['tasks'].items():
            folder = output / 'inputs' / task
            folder.mkdir(parents=True, exist_ok=True)
            prefix = '3-class_sim/3-class_sim/test_noisy/' if task == '3class' else '4-class/4-class/test_noisy/'
            for row in value['selected']:
                relative = prefix + row['input']['relative_path']
                path = folder / Path(relative).name
                spec = dict(task=task, index=row['row_index'], path=str(path), relative_path=relative,
                            expected_sha256=row['input']['image_sha256'])
                if path.exists():
                    bound(path, spec['expected_sha256']); records.append(spec); continue
                req = ApiDownloadDatasetRequest()
                req.owner_slug, req.dataset_slug = 'yasharrs', 'eth-animal'
                req.dataset_version_number, req.file_name, req.raw = 32, relative, True
                redirect = client.datasets.dataset_api_client.download_dataset(req)
                if urlsplit(redirect.url).scheme != 'https':
                    raise ValueError('HTTPS required')
                pending.append((spec, redirect.url))
    def one(pair):
        spec, url = pair
        raw = bytearray()
        with requests.get(url, stream=True, timeout=(20, 90)) as response:
            if response.status_code != 200:
                raise RuntimeError('Original-image read HTTP ' + str(response.status_code))
            for block in response.iter_content(65536):
                raw.extend(block)
                if len(raw) > 10 * 1024**2:
                    raise ValueError('Small JPEG only; dataset archive prohibited')
        if not raw.startswith(b'\xff\xd8') or hashlib.sha256(raw).hexdigest() != spec['expected_sha256']:
            raise ValueError('Original JPEG byte hash differs')
        with Path(spec['path']).open('xb') as stream:
            stream.write(raw)
        return spec
    with ThreadPoolExecutor(max_workers=2) as pool:
        for spec in pool.map(one, pending):
            records.append(spec)
    write(output / 'image_provenance.json', dict(dataset='yasharrs/eth-animal', version=32,
          images=records, credentials_logged=False, raw_human_data_read=False))
    return dict(status='original_JPEGs_verified', images=len(records))


def mapping_for(task):
    from bridge.cumulative_kernel import CumulativeKernelEvidenceModel
    import numpy as np
    if task == '3class':
        human_root = B01 / 'human_bridge_native_inputs_01/human_evidence'
        meta = read(human_root / 'manifest.json'); c = meta['contexts']['source_0']
        model = CumulativeKernelEvidenceModel.load(human_root.parent / 'evidence_inputs/mapping.npz')
        model.weights = np.load(bound(human_root / c['head_path'], HEAD3), allow_pickle=False)
        model.positive_scale95 = c['positive_scale95']
        evidence_file = bound(human_root / c['evidence_path'], c['evidence_sha256'])
        source = dict(basis=bind(human_root.parent / 'evidence_inputs/mapping.npz'),
                      output_head=bind(human_root / c['head_path']), supervision='human ownTRAIN, source_0 head')
        return model, evidence_file, .25, 16., source
    root = WORK / 'kaggle_parallel_vision' / RUN4 / '4class_portable/evidence_inputs'
    meta = read(root / 'manifest.json'); c = meta['cases']['causal-kernel']
    model = CumulativeKernelEvidenceModel.load(bound(root / c['mapping_relative_path'], HEAD4))
    evidence = c['splits']['test_noisy']
    return model, bound(root / evidence['relative_path'], evidence['sha256']), 1., 8., dict(
        basis=bind(root / c['mapping_relative_path']), output_head=bind(root / c['mapping_relative_path']),
        supervision='visual TRAIN only')


def cache_rows(spec):
    import numpy as np
    proof = read(bound(**{'path': spec['spike_cache_proof']['path'], 'digest': spec['spike_cache_proof']['sha256']}))
    wanted = {r['row_index']: r for r in spec['selected']}
    result, proofs = {}, []
    for chunk in proof['chunks']:
        rows = read(bound(chunk['rows_path'], chunk['rows_sha256']))
        keep = [(i, r) for i, r in enumerate(rows) if r['split'] == 'test_noisy' and r['row_index'] in wanted]
        if not keep:
            continue
        path = bound(chunk['array_path'], chunk['sha256'])
        with np.load(path, allow_pickle=False) as z:
            for pos, row in keep:
                if any(row[k] != wanted[row['row_index']][k] for k in ('source_id', 'label', 'noise_level', 'input')):
                    raise ValueError('Cache source/label/noise/image alignment changed')
                regional = z['trained__regional_sum'][pos].copy()
                global_sum = z['trained__global_sum'][pos].copy()
                if (regional.shape != (30, 400, 3, 3) or np.any(regional > 25)
                        or not np.array_equal(regional.sum(axis=(-1, -2)), global_sum)
                        or np.any(regional.sum(axis=0) > 25)):
                    raise ValueError('First events, temporal order or disjoint spatial geometry changed')
                result[row['row_index']] = regional
        proofs.append(dict(array=bind(path), rows=bind(chunk['rows_path'])))
    if set(result) != set(wanted):
        raise ValueError('All chosen original images need actual frozen events')
    return result, proofs


def native_rows(task, spec, evidence_rates):
    import numpy as np
    from behavioral.research.case_locked_readout import apply_policy, require_row_policy
    from decision.readout import causal_rates
    endpoint = bound(spec['endpoint']['path'], spec['endpoint']['sha256'])
    wanted = {r['row_index']: r for r in spec['selected']}
    selected = {}
    with endpoint.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['index'] in wanted and row['repeat'] == 0:
                if row['index'] in selected:
                    raise ValueError('Duplicate actual selected native path')
                selected[row['index']] = row
    policy = dict(rule='gated_sustained_same_winner', threshold_hz=20., margin_hz=0.,
                  dwell_ms=50., gate_fraction=.25 if task == '3class' else 0.)
    inventories = {}
    for path in (Path(spec['native_run']) / 'artifact_inventory').glob('*.json'):
        inv = read(path)
        if inv['version_number'] != 1 or not inv['backup_complete']:
            raise ValueError('Complete exact-v1 preserved native inventory required')
        inventories[inv['ref']] = {e['name']: e for e in inv['files']}
    results, checked_batches = {}, {}
    for index, row in selected.items():
        target = wanted[index]
        if any(row[k] != target[k] for k in ('source_id', 'label', 'noise_level')):
            raise ValueError('Actual trajectory belongs to another image')
        if row['setting']['mapping_sha256'] != (HEAD3 if task == '3class' else HEAD4):
            raise ValueError('Actual trajectory is not the protected best head')
        require_row_policy(row, policy)
        native = row['physical_native_path']; ref, batch, slot = native['ref'], native['batch'], native['slot']
        key = ref, batch
        if key not in checked_batches:
            prefix = f'human_outputs/batches/batch_{batch:04d}/'
            inv = inventories[ref]
            item = inv[prefix + 'batch.json']; metadata_path = bound(item['local_path'], item['sha256'])
            meta = read(metadata_path)
            item = inv[prefix + 'activity.npz']; path = bound(item['local_path'], item['sha256'])
            if (item['sha256'] != meta['artifacts']['activity.npz']['sha256']
                    or path.stat().st_size != meta['artifacts']['activity.npz']['bytes']):
                raise ValueError('Native activity does not match original batch metadata')
            with np.load(path, allow_pickle=False) as z:
                counts, clock = z['pool_counts'], z['time_ms']
                actual_input_hz = z['input_evidence'] * float(z['gain_hz'])
                if counts.shape != (20, int(task[0]), 30000) or not np.allclose(clock, np.arange(30000) * .1, rtol=0, atol=1e-8):
                    raise ValueError('Native full-circuit count geometry or .1ms clock changed')
                rates = causal_rates(counts, dt_ms=.1, pool_size=240, window_ms=50.)
            decoded = apply_policy(rates, clock, policy, window_ms=1000.)
            checked_batches[key] = meta, rates, clock, decoded, dict(metadata=bind(metadata_path), activity=bind(path)), actual_input_hz
        meta, rates, clock, decoded, proof, actual_input_hz = checked_batches[key]
        if any(meta['items'][slot][k] != row[k] for k in ('index', 'repeat', 'source_id', 'label', 'noise_level')):
            raise ValueError('Physical slot/image metadata changed')
        if meta['native_seed'] != row['native_seed'] or native['version'] != 1:
            raise ValueError('Original native random stream changed')
        val = lambda name: float(decoded[name][slot]) if np.isfinite(decoded[name][slot]) else None
        latency = val('neural_latency_ms'); latency = latency / 1000. if latency is not None else None
        gap = val('confidence_rate_gap_hz')
        if (int(decoded['choice'][slot]) != row['choice'] or bool(decoded['tie'][slot]) != row['tie']
                or bool(decoded['timeout'][slot]) != row['timeout'] or (latency is None) != (row['L_s'] is None)
                or (gap is None) != (row['gap_hz'] is None)):
            raise ValueError('Saved best-fit native endpoint was not reproduced')
        if latency is not None and (abs(latency-row['L_s']) > 1e-10 or abs(gap-row['gap_hz']) > 1e-10):
            raise ValueError('Saved best-fit latency/gap was not reproduced')
        # Input means use the real rounded 333/334-tick bin widths, not equal bins.
        widths = np.diff(meta['bin_boundaries_ms'])
        means = (evidence_rates[index] * widths[:,None]).sum(axis=0) / widths.sum()
        if (not np.allclose(evidence_rates[index], actual_input_hz[slot], rtol=1e-11, atol=1e-9)
                or not np.allclose(means, row['input_mean_hz'], rtol=1e-11, atol=1e-9)):
            raise ValueError('Frozen class evidence is not the actual saved native input')
        results[index] = dict(endpoint=row, rates=rates[slot].copy(), clock=clock.copy(),
                              boundaries=np.asarray(meta['bin_boundaries_ms']), proof=proof)
    if set(results) != set(wanted):
        raise ValueError('Selected original trajectories incomplete')
    return results


def render(output):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from PIL import Image
    output = Path(output).resolve(); tick = time.monotonic()
    plan = read(output / 'plan.json')
    bound(plan['protected_best']['path'], plan['protected_best']['sha256'])
    images = read(output / 'image_provenance.json')
    image_lookup = {(v['task'], v['index']): bound(v['path'], v['expected_sha256']) for v in images['images']}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10,
                         'axes.labelsize': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'savefig.facecolor': 'white'})
    colors = ['#007f8b', '#e49426', '#8654ae', '#4775b7']
    results, payload = {}, {}
    for task, spec in plan['tasks'].items():
        k = len(spec['classes']); selected = spec['selected']
        regional, cache_proofs = cache_rows(spec)
        model, evidence_file, contrast, gain, model_source = mapping_for(task)
        with np.load(evidence_file, allow_pickle=False) as z:
            frozen_evidence = z['evidence'].copy()
        rates, contributions, checks = {}, {}, []
        for row in selected:
            index = row['row_index']; x = regional[index]
            evidence = model.transform(x[None])[0]
            discrepancy = float(np.max(np.abs(evidence-frozen_evidence[index])))
            if not np.allclose(evidence, frozen_evidence[index], rtol=1e-11, atol=1e-11):
                raise ValueError('Regional replay did not reproduce saved frozen head evidence')
            # Raw nonnegative evidence, static clean visual TRAIN q95, mean-preserving contrast.
            hz = lambda e: (contrast*e + (1.-contrast)*e.mean(axis=-1, keepdims=True)) * (40.*gain/model.positive_scale95)
            base = hz(evidence); rates[index] = base
            boundaries = np.rint(np.linspace(500, 10500, 31)).astype(int)*.1
            widths_s = np.diff(boundaries)/1000.
            margin = lambda a: float((a*widths_s[:,None]).sum(axis=0)[row['label']]
                                     - np.delete((a*widths_s[:,None]).sum(axis=0), row['label']).max())
            effects = np.zeros((3, 3))
            for y in range(3):
                for xx in range(3):
                    masked = x.copy(); masked[:,:,y,xx] = 0
                    effects[y,xx] = margin(base) - margin(hz(model.transform(masked[None])[0]))
            contributions[index] = effects
            if np.any(model.transform(np.zeros_like(x)[None])):
                raise ValueError('Zero-input sensory evidence is not exactly zero')
            checks.append(dict(index=index, source_id=row['source_id'], noise=row['noise_level'],
                               baseline_evidence_max_abs_replay_error=discrepancy,
                               total_first_events=int(x.sum()), zero_input_exact=True))
        native = native_rows(task, spec, rates)
        fig = plt.figure(figsize=(16.5, 2.8*k+2.4))
        gs = fig.add_gridspec(k, 6, left=.065, right=.975, bottom=.125, top=.86,
                              wspace=.38, hspace=.32, width_ratios=[1.2,1,1,1.2,1,1])
        max_effect = max(float(np.abs(v).max()) for v in contributions.values())
        max_effect = max(max_effect, 1e-6)
        for ri, name in enumerate(spec['classes']):
            for ni, noise in enumerate((.68, .92)):
                row = next(r for r in selected if r['label'] == ri and r['noise_level'] == noise)
                index = row['row_index']; x=regional[index]; p=native[index]['endpoint']
                ax = fig.add_subplot(gs[ri, ni*3]); ax.imshow(Image.open(image_lookup[task,index]), cmap='gray', vmin=0, vmax=255); ax.axis('off')
                if ni == 0:
                    ax.text(-.11, .5, name.title(), transform=ax.transAxes, va='center', ha='right', rotation=90, weight='bold', fontsize=13)
                if ri == 0: ax.set_title(f'Original image | {noise:.0%} noise', pad=11)
                pred = spec['classes'][p['choice']].title() if p['choice'] >= 0 else ('Tie' if p['tie'] else 'No decision')
                ax.text(.5,-.05,f"Choice: {pred} | {'correct' if p['choice']==ri else 'error'}",transform=ax.transAxes,ha='center',fontsize=9)
                ax = fig.add_subplot(gs[ri, ni*3+1])
                im_activity = ax.imshow(x.sum(axis=(0,1))/(400*25)*100, cmap='viridis', vmin=0, vmax=100)
                ax.set_xticks([0,1,2], ['L','C','R']); ax.set_yticks([0,1,2], ['Top','Mid','Bottom'],fontsize=8)
                if ri == 0: ax.set_title('Conv3 first-spike activity',pad=11)
                for y in range(3):
                    for xx in range(3):
                        val=x.sum(axis=(0,1))[y,xx]/100
                        ax.text(xx,y,f'{val:.0f}%',ha='center',va='center',color='black' if val>55 else 'white',fontsize=9)
                ax = fig.add_subplot(gs[ri, ni*3+2])
                im_effect = ax.imshow(contributions[index], cmap='RdBu_r', norm=TwoSlopeNorm(0, -max_effect, max_effect))
                ax.set_xticks([0,1,2], ['L','C','R']); ax.set_yticks([])
                if ri == 0: ax.set_title('Region supports class evidence',pad=11)
                for y in range(3):
                    for xx in range(3):
                        v=contributions[index][y,xx]
                        ax.text(xx,y,f'{v:+.1f}',ha='center',va='center',color='white' if abs(v)>.6*max_effect else '#172633',fontsize=8)
                for ax in fig.axes[-2:]: ax.tick_params(length=0)
        cax = fig.add_axes([.115,.085,.28,.013]); fig.colorbar(im_activity,cax=cax,orientation='horizontal',label='Spatial neurons emitting a first spike (%)')
        cax = fig.add_axes([.575,.085,.28,.013]); fig.colorbar(im_effect,cax=cax,orientation='horizontal',label='Drop in true-class input margin after region deletion (Hz·s)')
        fig.suptitle(f'{k}-choice protected best | What fired, and which regions support the evidence?',fontsize=19,weight='bold',y=.975)
        scope = 'Human-TRAIN source_0 connector, contrast 0.25, native R1' if k==3 else 'Visual-TRAIN connector, native R10 identity; repeat 0 shown'
        fig.text(.5,.918,scope+' · one outcome-independent held source per class',ha='center',fontsize=11,color='#48586a')
        fig.text(.065,.018,'Maps are 3×3 cells on Conv3’s 15×15 grid, each containing 5×5 neurons/channel. Red supports the true-class margin; blue opposes it.\nFeature-region deletion explains the fixed connector, not pixel saliency or a rerun of Wang. Model and human data were not refitted.',fontsize=9,color='#48586a',linespacing=1.6)
        files=[]
        for ext in ('png','svg'):
            path=output/(task+'_spike_activity_and_region_influence.'+ext); fig.savefig(path,dpi=180); files.append(bind(path))
        plt.close(fig)

        fig=plt.figure(figsize=(16,3.1*k+2.3))
        gs=fig.add_gridspec(2*k,2,left=.065,right=.98,bottom=.09,top=.88,wspace=.16,hspace=.48,
                            height_ratios=[1.,1.35]*k)
        input_max=max(v.max() for v in rates.values())*1.08
        output_max=max(v['rates'].max() for v in native.values())*1.08
        for ri,name in enumerate(spec['classes']):
            for ni,noise in enumerate((.68,.92)):
                row=next(r for r in selected if r['label']==ri and r['noise_level']==noise)
                index=row['row_index']; n=native[index]; p=n['endpoint']
                ax=fig.add_subplot(gs[2*ri,ni]); ax.axvspan(50,1050,color='#ddeef0',alpha=.8,zorder=0)
                for c,cls in enumerate(spec['classes']):
                    ax.stairs(rates[index][:,c],n['boundaries'],color=colors[c],lw=1.35,label=cls.title())
                ax.set_xlim(0,1200); ax.set_ylim(0,input_max); ax.set_ylabel('Sensory rate (Hz)'); ax.grid(alpha=.16)
                ax.set_title(f'{name.title()} | {noise:.0%} noise | {Path(row["source_id"]).name}',loc='left',fontweight='bold')
                if ri==0 and ni==0: ax.legend(ncol=k,fontsize=8,loc='upper right',frameon=True)
                ax=fig.add_subplot(gs[2*ri+1,ni]);ax.axvspan(50,1050,color='#ddeef0',alpha=.8,zorder=0)
                for c,cls in enumerate(spec['classes']): ax.plot(n['clock'][::10],n['rates'][c,::10],color=colors[c],lw=1.1)
                ax.axhline(20,color='#626d79',ls=':',lw=1,label='20 Hz threshold')
                if p['L_s'] is not None:
                    decision=50+1000*p['L_s'];ax.axvline(decision,color='#1c2938',ls='--',lw=1)
                    text=f"Choice: {spec['classes'][p['choice']].title()} · latency {p['L_s']*1000:.1f} ms · gap {p['gap_hz']:.1f} Hz"
                else: text='Tie' if p['tie'] else 'No unique decision'
                ax.text(.985,.92,text,transform=ax.transAxes,ha='right',va='top',fontsize=8,
                        bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=2))
                ax.set_xlim(0,3000);ax.set_ylim(0,output_max);ax.set_ylabel('Wang rate (Hz)')
                if ri==k-1: ax.set_xlabel('Simulation time (ms)')
                ax.grid(alpha=.16)
        fig.suptitle(f'{k}-choice protected best | From temporal evidence to an actual neural decision',fontsize=18,weight='bold',y=.975)
        fig.text(.5,.93,'Frozen class-specific sensory schedules → full 2,000-neuron Wang circuit → 50 ms causal population rates',ha='center',fontsize=11,color='#48586a')
        fig.text(.065,.02,'Shading: assumed sensory window 50–1050 ms. Dashed line: actual unique decision; threshold 20 Hz plus the locked 50 ms dwell rule.\nOne saved native repeat/image; rates are per neuron in each 240-neuron selective pool. Neural latency is not human DT/RT. Neither task is an accepted full human fit.',fontsize=9,color='#48586a',linespacing=1.6)
        for ext in ('png','svg'):
            path=output/(task+'_input_and_Wang_dynamics.'+ext);fig.savefig(path,dpi=180);files.append(bind(path))
        plt.close(fig)
        for row in selected:
            index=row['row_index']; key=f'{task}_image_{index}'
            payload[key+'_regional_first_events']=regional[index]
            payload[key+'_region_deletion_effect']=contributions[index]
            payload[key+'_sensory_Hz']=rates[index]
            payload[key+'_Wang_rate_Hz']=native[index]['rates'].astype(np.float32)
        results[task]=dict(classes=spec['classes'], selected=selected, frozen_connector=model_source,
            static_clean_visual_TRAIN_q95=model.positive_scale95, gain=gain, contrast=contrast,
            checks=checks, cache_proofs=cache_proofs, native_examples=[dict(index=i,endpoint=n['endpoint'],proof=n['proof']) for i,n in native.items()],
            figures=files, actual_endpoint_replay_verified=True, baseline_evidence_replay_verified=True)
    np.savez_compressed(output/'display_arrays.npz',**payload)
    report=dict(schema='protected_best_neural_explanations_v1',status='verified_exports',plan=bind(output/'plan.json'),
        tasks=results, array_export=bind(output/'display_arrays.npz'), new_fits=0,new_neural_paths=0,
        source=bind(__file__),grad_CAM=False,attribution_scope=plan['attribution'],held_human_outcomes_read=False,
        native_outputs_from_region_deletion_simulated=False,human_fit_accepted=False,goal_complete=False,
        display_rates_float32_only_in_export=True,verification_used_float64=True,wall_seconds=time.monotonic()-tick)
    write(output/'manifest.json',report)
    html=['<!doctype html><meta charset="utf-8"><title>Protected best SNN → Wang explanations</title>',
          '<style>body{font:16px system-ui;max-width:1550px;margin:35px auto;color:#203044}img{width:100%;margin:15px 0}p{line-height:1.6}</style>',
          '<h1>Inside the best reviewed SNN → Wang fits</h1>',
          '<p>Original held images, actual first-spike caches and saved full-circuit trajectories. Coarse region deletion explains the frozen connector; it is not Grad-CAM. No model was trained or simulated for this export. Neither task passes every human-fit endpoint.</p>']
    for task,t in results.items():
        for f in t['figures']:
            if f['path'].endswith('.png'):html.append('<img src="'+Path(f['path']).name+'" alt="'+Path(f['path']).stem+'">')
    (output/'index.html').write_text('\n'.join(html),encoding='utf-8')
    return dict(status=report['status'],figures=8,examples=14,wall_seconds=report['wall_seconds'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--action',choices=('prepare','download','render'),required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    try:
        print(json.dumps(globals()[a.action](a.output),allow_nan=False))
    except Exception as exc:
        if a.action=='download':
            print(json.dumps(dict(status='image_read_failed',error=type(exc).__name__)),file=sys.stderr)
            raise SystemExit(1)
        raise
