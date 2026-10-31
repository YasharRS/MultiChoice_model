"""Lock independently reviewed TRAIN kernels before reading evaluation features.

Retains an identical linear reference and adds causal nonnegative evidence, not
classifier probabilities. No human observations are read or uploaded.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,copy,json,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from bridge.activation_data import load_activation_test
from bridge.cumulative_kernel import CumulativeKernelEvidenceModel
from bridge.evidence_capsule import EvidenceCapsule
from bridge.kernel_capsule import KernelEvidenceCapsule


def independent_transform(model,array,chunk=64):
    result=[];features=len(model.inverse_rms)
    omega=np.random.default_rng(model.seed).standard_normal((features,128))*model.inverse_rms[:,None]
    for start in range(0,len(array),chunk):
        x=array[start:start+chunk].reshape(-1,30,features).astype(float)
        running=np.zeros((len(x),128));out=[]
        for t in range(30):
            running+=x[:,t]@omega
            angle=running*np.sqrt(2*model.gamma)
            basis=np.concatenate([np.cos(angle)-1,np.sin(angle)],axis=1)/np.sqrt(128)
            out.append(np.maximum(basis@model.weights,0.))
        result.append(np.stack(out,axis=1))
    return np.concatenate(result)


def prepare(round_id,parent,reviews,output):
    if output.exists():raise FileExistsError('Keep each sensory capsule immutable')
    started=time.monotonic()
    source=read(parent/'manifest.json');old={};selected={};models={};lock=dict(schema='locked_causal_train_selection_v1',
        selection={},test_used_for_selection=False,human_outcomes_used=False,
        source_round=source['round_id'],round_id=round_id,connector_revision='verified_causal_kernel_v1')
    for task in ('3class','4class'):
        proof=read(reviews/task/'comparison.json')
        if proof['status']!='verified' or not proof['eligible_for_native_comparison'] or proof['test_or_human_labels_read'] or proof['wang_simulated']:
            raise ValueError('Independently verified TRAIN-locked kernel required')
        path=Path(proof['model_path']);model=CumulativeKernelEvidenceModel.load(path)
        if sha(path)!=proof['model_sha256'] or sha(path.with_suffix('.json'))!=proof['model_metadata_sha256']:raise ValueError('TRAIN model changed')
        spec=source['tasks'][task];old[task]=EvidenceCapsule(parent,sha(parent/'manifest.json'),task,spec['checkpoint_sha256'])
        if model.classes!=old[task].classes or model.fit_manifest['provenance']['checkpoint_sha256']!=spec['checkpoint_sha256']:
            raise ValueError('Kernel/linear reference task or weights differ')
        name='activation-linear_temporal';baseline=spec['cases'][name]
        if any(model.fit_manifest['provenance'][key]!=baseline[key] for key in ('threshold','profile','activation_settings')):
            raise ValueError('Kernel and reference physical activations differ')
        reference=read(parent/'visual_train_selection.json')['selection'][task]['linear_temporal']
        entry=dict(model_sha256=sha(path),metadata_sha256=None,family=model.family,representation=model.representation,
            temporal=True,threshold=baseline['threshold'],mode='rectified_causal_cumulative_kernel_scores',
            training_review_sha256=sha(reviews/task/'comparison.json'),training_protocol_sha256=proof['protocol_sha256'])
        selected[task]=dict(proof=proof,path=path,entry=entry,baseline=baseline)
        models[task]=model
        lock['selection'][task]={'reference-global-temporal':copy.deepcopy(reference),'causal-kernel':entry}
    output.mkdir(parents=True)
    manifest=copy.deepcopy(source);manifest.update(round_id=round_id,source_round_id=source['round_id'],status='preparing',
        parent_sensory_manifest_sha256=sha(parent/'manifest.json'),sensory_family='frozen_gray_activation',
        connector_revision='verified_causal_kernel_v1',reference_case='reference-global-temporal',tasks={})
    # Materialize locked model bytes and wrappers BEFORE opening any TEST cache.
    for task,selection in selected.items():
        model=models[task];folder=output/task/'causal-kernel';folder.mkdir(parents=True)
        shutil.copyfile(selection['path'],folder/'mapping.npz')
        shutil.copyfile(selection['path'].with_suffix('.json'),folder/'original_training_mapping.json')
        meta=read(selection['path'].with_suffix('.json'));meta['fit_manifest']=dict(meta['fit_manifest'],
            training_data='clean_and_noisy_visual_TRAIN_only',drive_mode='rectified_causal_cumulative_kernel_scores',
            original_training_metadata_sha256=sha(selection['path'].with_suffix('.json')))
        write(folder/'mapping.json',meta);shutil.copyfile(reviews/task/'comparison.json',folder/'training_review.json')
        selection['entry']['metadata_sha256']=sha(folder/'mapping.json')
    write(output/'visual_train_selection.json',lock);manifest['selection_sha256']=sha(output/'visual_train_selection.json')
    for task,selection in selected.items():
        model=models[task];baseline=copy.deepcopy(selection['baseline']);cases={};old_name='activation-linear_temporal'
        relative=task+'/reference-global-temporal/';folder=output/relative;folder.mkdir(parents=True)
        for key,suffix in (('mapping_relative_path','mapping.npz'),):
            shutil.copyfile(parent/baseline[key],folder/suffix);baseline[key]=relative+suffix
        shutil.copyfile((parent/selection['baseline']['mapping_relative_path']).with_suffix('.json'),folder/'mapping.json')
        for split,entry in baseline['splits'].items():
            shutil.copyfile(parent/entry['relative_path'],folder/(split+'.npz'));entry['relative_path']=relative+split+'.npz'
        cases['reference-global-temporal']=baseline
        prefix=task+'/causal-kernel/';entry=dict(mapping_relative_path=prefix+'mapping.npz',mapping_sha256=sha(output/prefix/'mapping.npz'),
            mapping_metadata_sha256=sha(output/prefix/'mapping.json'),family=model.family,representation=model.representation,temporal=True,
            positive_scale95=model.positive_scale95,threshold=baseline['threshold'],profile=baseline['profile'],activation_settings=baseline['activation_settings'],
            drive_mode='rectified_causal_cumulative_kernel_scores',training_review_relative_path=prefix+'training_review.json',
            original_training_metadata_relative_path=prefix+'original_training_mapping.json',
            original_training_metadata_sha256=sha(output/prefix/'original_training_mapping.json'),
            training_review_sha256=sha(output/prefix/'training_review.json'),splits={})
        for split in ('test_clean','test_noisy'):
            if time.monotonic()-started>900:raise TimeoutError('Kernel capsule preparation exceeded900s')
            data=load_activation_test(Path(source['activation_test_proof']),task,split,model.representation)
            features=data['arrays'][model.representation]
            evidence=independent_transform(model,features)
            np.testing.assert_allclose(evidence,model.transform(features),rtol=1e-10,atol=1e-10)
            rows=data['samples'];expected=old[task].samples[split]
            canonical=lambda row:{key:row[key] for key in ('source_id','label','noise_level','split')}
            if list(map(canonical,rows))!=expected:raise ValueError('Kernel evaluation identities or ordering differ')
            if not np.isfinite(evidence).all() or np.any(evidence<0):raise ValueError('Invalid causal class evidence')
            p=output/prefix/(split+'.npz')
            np.savez_compressed(p,evidence=evidence,labels=np.array([r['label'] for r in rows]),
                noise=np.array([r['noise_level'] for r in rows]),source_ids=np.array([r['source_id'] for r in rows]))
            entry['splits'][split]=dict(relative_path=prefix+split+'.npz',sha256=sha(p),n=len(rows))
        cases['causal-kernel']=entry;manifest['tasks'][task]=dict(source['tasks'][task],cases=cases)
    manifest['status']='prepared';write(output/'manifest.json',manifest)
    for task in models:
        capsule=KernelEvidenceCapsule(output,sha(output/'manifest.json'),task,manifest['tasks'][task]['checkpoint_sha256'])
        for split in ('test_clean','test_noisy'):
            np.testing.assert_array_equal(capsule.arrays['reference-global-temporal'][split],old[task].arrays['activation-linear_temporal'][split])
    report=dict(status='prepared_not_submitted',manifest_sha256=sha(output/'manifest.json'),
        reference_arrays_exact=True,all_kernel_TEST_arrays_independently_reconstructed=True,
        test_used_for_selection=False,human_data_used=False,snn_training=False,wang_simulated=False,
        temporal_bins=30,zero_anchor=True,normalization='Fixed positive95percentile of clean visualTRAIN; no image/noise normalization')
    report['wall_seconds']=time.monotonic()-started
    write(output/'preparation.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--round-id',required=True)
    for key in ('parent','reviews','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();print(json.dumps(prepare(a.round_id,a.parent,a.reviews,a.output)))
