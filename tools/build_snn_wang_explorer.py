"""Build a private, portable, read-only notebook from sealed native model exports.

No fitting, SNN extraction, new Wang paths, or human records are used. PCA is
descriptive and fitted on clean visual TRAIN. Spatial attribution intervenes on
cached Conv3 regions and explains the connector, not Wang or input pixels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / 'work'
sys.path.insert(0, str(ROOT))
from tools import export_best_fit_neural_figures as source


def stamp(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def prepare(output):
    import numpy as np
    import torch

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    data = output / 'explorer_data'
    data.mkdir()
    old = WORK / 'pooled_human_fit_20261105_v32/five_noise_image_input_Wang_01'
    manifest = source.read(old / 'manifest.json')
    assert manifest['status'] == 'verified_exports'
    assert manifest['new_fits'] == manifest['new_neural_paths'] == 0
    plan = source.read(source.bound(manifest['plan']['path'], manifest['plan']['sha256']))
    source.bound(plan['protected_best']['path'],plan['protected_best']['sha256'])
    native_arrays = np.load(source.bound(manifest['display_arrays']['path'], manifest['display_arrays']['sha256']), allow_pickle=False)
    images = {(im['task'], im['index']): im for im in source.read(old/'image_provenance.json')['images']}
    proof_records = [source.bind(old/'manifest.json'), source.bind(old/'plan.json')]
    meta = dict(schema='snn_wang_visual_explorer_v1', tasks={},
                purpose='Read-only explanation of protected reviewed best identities; neither is an accepted complete human fit.',
                raw_human_records=False, new_fits=0, new_neural_paths=0,
                neuron_PCA='400 Conv3 channel response profiles across clean visual TRAIN images; a channel is not a single spatial neuron.',
                image_PCA='30-bin total first-event counts per channel (400 dimensions); PCA fitted on clean visual TRAIN only.',
                attribution='Conv3 3x3 feature-region deletion; overlay is a schematic projection of feature-grid cells, not pixel Grad-CAM or receptive-field localization.',
                input_units='raw evidence dimensionless; fixed-TRAIN-scaled sensory Poisson rate Hz/neuron. No recorded electrical current nA.',
                wang='2000 neurons/replica; 1600 E + 400 I; selective pools 240 each; dt 0.1 ms, Euler, float64; saved actual native trajectories.',
                normalization='q95 from clean visual TRAIN is shared by all images/noises; no per-image or per-noise normalization is fed to Wang.')
    for task, spec in plan['tasks'].items():
        print('Exporting '+task, flush=True)
        model, evidence_file, contrast, gain, model_source = source.mapping_for(task)
        checkpoint = next((WORK/'kaggle_parallel_vision'/source.RUN4/'input_weights'/task).glob('*.net'))
        source.bound(checkpoint, spec['identity']['checkpoint_sha256'])
        # PyTorch's filename handling on Windows needs the extended absolute form.
        checkpoint_name = ('\\\\?\\'+str(checkpoint)) if os.name == 'nt' else str(checkpoint)
        state = torch.load(checkpoint_name, map_location='cpu', weights_only=True)
        arrays = {}
        for layer in (1, 2, 3):
            key = f'conv{layer}.weight'
            alias = f'stdp{layer}.conv_layer.weight'
            if alias in state:
                assert torch.equal(state[key], state[alias])
            arrays[f'conv{layer}'] = state[key].detach().cpu().numpy().copy()
            assert np.isfinite(arrays[f'conv{layer}']).all()
            assert np.all((arrays[f'conv{layer}']>=0)&(arrays[f'conv{layer}']<=1))
        proof_records.append(source.bind(checkpoint))
        proof = source.read(source.bound(spec['spike_cache_proof']['path'], spec['spike_cache_proof']['sha256']))
        wanted = {r['row_index']: r for r in spec['selected']}
        example_regions, sample_rows, global_events = {}, [], []
        # Read each sealed chunk once. Exclude augmented noisy TRAIN from PCA.
        for chunk in proof['chunks']:
            rows = source.read(source.bound(chunk['rows_path'], chunk['rows_sha256']))
            keep = [(i, r) for i, r in enumerate(rows)
                    if r['split'] in ('test_clean', 'test_noisy') or
                    (r['split'] == 'train_augmented' and r['noise_level'] == 0)]
            if not keep:
                continue
            path = source.bound(chunk['array_path'], chunk['sha256'])
            with np.load(path, allow_pickle=False) as z:
                g = z['trained__global_sum']
                for pos, row in keep:
                    global_events.append(g[pos].copy())
                    sample_rows.append({k: row[k] for k in ('split','row_index','source_id','label','noise_level')})
                examples = [(pos,r) for pos,r in keep if r['split']=='test_noisy' and r['row_index'] in wanted]
                if examples:
                    regional = z['trained__regional_sum']
                    for pos, row in examples:
                        target = wanted[row['row_index']]
                        assert all(row[k] == target[k] for k in ('source_id','label','noise_level','input'))
                        x = regional[pos].copy()
                        assert x.shape == (30,400,3,3)
                        assert np.array_equal(x.sum(axis=(-1,-2)), g[pos])
                        assert np.all(x.sum(axis=0) <= 25)
                        example_regions[row['row_index']] = x
            proof_records += [source.bind(path), source.bind(chunk['rows_path'])]
        assert set(example_regions) == set(wanted)
        order = sorted(range(len(sample_rows)), key=lambda i:(sample_rows[i]['split'],sample_rows[i]['row_index']))
        sample_rows = [sample_rows[i] for i in order]
        events = np.stack([global_events[i] for i in order]).astype(np.uint16)
        expected = (1122,108,540) if task=='3class' else (1496,144,720)
        counts = tuple(sum(r['split']==split for r in sample_rows) for split in ('train_augmented','test_clean','test_noisy'))
        assert counts == expected, (counts,expected)
        assert np.all(events.sum(axis=1) <= 225)
        arrays['channel_events'] = events
        arrays['connector_weights'] = model.weights
        arrays['inverse_rms'] = model.inverse_rms
        with np.load(evidence_file, allow_pickle=False) as z:
            saved_evidence = z['evidence']
        examples = []
        bounds = np.rint(np.linspace(500,10500,31)).astype(int)*.1
        for index, row in wanted.items():
            key = f'example_{index}'
            x = example_regions[index]
            e = model.transform(x[None])[0]
            assert np.allclose(e,saved_evidence[index],rtol=1e-11,atol=1e-11)
            e_contrast = contrast*e+(1-contrast)*e.mean(axis=1,keepdims=True)
            hz = 40*gain/model.positive_scale95*e_contrast
            assert np.allclose(hz,native_arrays[f'{task}_{index}_sensory_Hz'],rtol=1e-11,atol=1e-9)
            assert np.count_nonzero(model.transform(np.zeros_like(x)[None])) == 0
            # Exact connector replay under a region intervention. No Wang rerun.
            effects = np.empty((3,3,len(spec['classes'])))
            for y in range(3):
                for col in range(3):
                    deleted=x.copy(); deleted[:,:,y,col]=0
                    removed=model.transform(deleted[None])[0]
                    rate_removed=(contrast*removed+(1-contrast)*removed.mean(axis=1,keepdims=True))*40*gain/model.positive_scale95
                    effects[y,col]=((hz-rate_removed)*np.diff(bounds)[:,None]/1000).sum(axis=0)
            arrays[key+'_regional_events']=x
            arrays[key+'_raw_evidence']=e
            arrays[key+'_contrasted_evidence']=e_contrast
            arrays[key+'_rate_Hz']=hz
            arrays[key+'_Wang_Hz']=native_arrays[f'{task}_{index}_Wang_rate_Hz_1ms_display']
            arrays[key+'_region_effect_Hzs']=effects
            im=images[task,index]
            src=source.bound(im['path'],im['expected_sha256'])
            image_rel=f'images/{task}_{index}.jpg'
            (data/'images').mkdir(exist_ok=True)
            shutil.copyfile(src,data/image_rel)
            endpoint=next(n['endpoint'] for n in manifest['tasks'][task]['native_examples'] if n['index']==index)
            examples.append(dict(index=index,label=row['label'],source_id=row['source_id'],noise=row['noise_level'],
                                 image=image_rel,image_sha256=im['expected_sha256'],
                                 endpoint={k:endpoint[k] for k in ('choice','tie','timeout','L_s','gap_hz','native_seed','repeat','slot')},
                                 physical_native_path=endpoint['physical_native_path']))
        arrays['boundaries_ms']=bounds
        np.savez_compressed(data/(task+'.npz'),**arrays)
        stamp(data/(task+'_samples.json'),sample_rows)
        meta['tasks'][task]=dict(classes=spec['classes'],examples=examples,counts=dict(zip(('clean_visual_TRAIN','clean_TEST','noisy_TEST'),counts)),
            checkpoint_sha256=spec['identity']['checkpoint_sha256'],thresholds=spec['identity']['model_settings'],
            gamma=model.gamma,rff_seed=model.seed,static_q95=model.positive_scale95,gain=gain,contrast=contrast,
            connection_supervision=model_source['supervision'],
            mapping_sha256=model_source['output_head']['sha256'],
            checkpoint_tensor_shapes={f'conv{i}':list(arrays[f'conv{i}'].shape) for i in (1,2,3)},
            native_scope='K3 source_0 human-TRAIN fold head and R1' if task=='3class' else 'K4 visual-TRAIN reference R10 identity; repeat 0 displayed',
            rate_display_dt_ms=1.,native_dt_ms=.1,readout_threshold_Hz=20.,dwell_ms=50.,
            gate_fraction=.25 if task=='3class' else 0.)
        print(task+' verified '+str(counts)+' and '+str(len(examples))+' actual trajectories',flush=True)
    native_arrays.close()
    stamp(data/'manifest.json',meta)
    files={p.relative_to(data).as_posix():dict(sha256=source.sha(p),bytes=p.stat().st_size) for p in sorted(data.rglob('*')) if p.is_file()}
    stamp(data/'inventory.json',dict(schema='explorer_inventory_v1',files=files))
    archive=output/'snn_wang_explorer_data.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(data.rglob('*')):
            if p.is_file():z.write(p,'explorer_data/'+p.relative_to(data).as_posix())
    stamp(output/'local_provenance.json',dict(source_files=proof_records,archive=source.bind(archive),
          new_fits=0,new_neural_paths=0,raw_human_records_included=False,protected_models_unchanged=True))
    print(json.dumps(dict(status='verified_portable_data',bytes=archive.stat().st_size,sha256=source.sha(archive))),flush=True)


def build_notebook(output):
    from tools.snn_wang_explorer_notebook import cells
    output=Path(output).resolve()
    notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
                    language_info=dict(name='python',version='3.11'),title='Inside SNN to Wang: weights, evidence and decisions'),cells=cells())
    stamp(output/'SNN_Wang_Visual_Explorer.ipynb',notebook)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--action',choices=('data','notebook'),required=True)
    a=p.parse_args()
    prepare(a.output) if a.action=='data' else build_notebook(a.output)
