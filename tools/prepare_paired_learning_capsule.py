# Paired-learning adapter; preserved parent tools/prepare_frozen_case_capsule.py SHA256 c8b8b2b7e7bbff1298db21847b27404099b70a2d1cc311b83f2b86bb6bf2dab2.
"""Lock one reviewed SNN-case mapping before deriving full TEST Wang evidence."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import argparse,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from bridge.paired_learning_data import load_case
from bridge.cumulative_kernel import CumulativeKernelEvidenceModel
from bridge.paired_learning_capsule import PairedLearningEvidenceCapsule


def independent_evidence(model,data):
    f=len(model.inverse_rms);omega=np.random.default_rng(model.seed).standard_normal((f,128))*model.inverse_rms[:,None]
    result=[]
    for start in range(0,len(data['rows']),64):
        ids=np.arange(start,min(start+64,len(data['rows'])))
        x=data['matrices']['times'][(ids[:,None]*30+np.arange(30)).ravel()].toarray().reshape(len(ids),30,f)
        running=np.zeros((len(ids),128));out=[]
        for t in range(30):
            running+=x[:,t]@omega;angle=running*np.sqrt(2*model.gamma)
            features=np.concatenate([np.cos(angle)-1,np.sin(angle)],axis=1)/np.sqrt(128)
            out.append(np.maximum(features@model.weights,0.))
        result.append(np.stack(out,axis=1))
    return np.concatenate(result)


def prepare(review,cache,output):
    review,cache,output=map(lambda p:Path(p).resolve(),(review,cache,output))
    if output.exists():raise FileExistsError('Keep every per-SNN evidence capsule immutable')
    proof=read(review);source=read(cache);case=proof['case'];task=proof['task']
    if (proof['status']!='verified' or proof['schema']!='independently_verified_paired_learning_kernel_TRAIN_v1'
            or proof['test_or_human_labels_used_for_fitting'] or proof['wang_simulated']
            or proof['contexts_replayed']!=41 or proof['normal_equation_fits_checked']!=369
            or source['status']!='verified' or source['task']!=task or source['cases'][case]!=proof['case_identity']):
        raise ValueError('Independently reviewed matching case/readout required')
    model_path=Path(proof['model_path']);model=CumulativeKernelEvidenceModel.load(model_path)
    if sha(model_path)!=proof['model_sha256'] or sha(model_path.with_suffix('.json'))!=proof['model_metadata_sha256']:
        raise ValueError('TRAIN-fitted mapping changed')
    identity=source['cases'][case];provenance=model.fit_manifest['provenance']
    if provenance['case']!=case or provenance['proof_sha256']!=sha(cache) or any(provenance.get(key)!=v for key,v in identity.items()):
        raise ValueError('Checkpoint AND physical activation must match actual TRAIN features')
    zero_shape=(1,30,400,3,3) if model.representation=='regional_sum' else (1,30,400)
    if not np.array_equal(model.transform(np.zeros(zero_shape)),np.zeros((1,30,len(model.classes)))):
        raise ValueError('Empty spikes produced sensory input')
    output.mkdir(parents=True)
    for src,name in [(model_path,'mapping.npz'),(model_path.with_suffix('.json'),'mapping.json'),(review,'training_review.json')]:
        shutil.copyfile(src,output/name)
    lock=dict(schema='locked_paired_learning_case_visual_TRAIN_v1',case=case,task=task,identity=identity,
        model_sha256=sha(output/'mapping.npz'),metadata_sha256=sha(output/'mapping.json'),training_review_sha256=sha(output/'training_review.json'),
        case_nomination_scope='Conditional source-grouped visual TRAIN readout validation; no human outcomes',
        test_used_for_selection=False,human_outcomes_used=False)
    write(output/'visual_train_selection.json',lock)
    entry=dict(family=model.family,representation=model.representation,temporal=True,positive_scale95=model.positive_scale95,
        mapping_relative_path='mapping.npz',mapping_sha256=sha(output/'mapping.npz'),mapping_metadata_sha256=sha(output/'mapping.json'),
        training_review_sha256=sha(output/'training_review.json'),checkpoint_sha256=identity['checkpoint_sha256'],
        parameter_sha256=identity['parameter_sha256'],channel_threshold_sha256=identity['channel_threshold_sha256'],splits={})
    for split in ('test_clean','test_noisy'):
        data=load_case(cache,case,split,model.representation);rows=data['rows']
        actual=independent_evidence(model,data);direct=model.sparse_transform(data,np.arange(len(rows)))
        np.testing.assert_allclose(actual,direct,rtol=1e-10,atol=1e-10)
        path=output/(split+'.npz');np.savez_compressed(path,evidence=actual,
            labels=np.array([r['label'] for r in rows]),noise=np.array([r['noise_level'] for r in rows]),source_ids=np.array([r['source_id'] for r in rows]))
        entry['splits'][split]=dict(relative_path=path.name,sha256=sha(path),n=len(rows))
    manifest=dict(schema='prepared_paired_learning_case_evidence_v1',status='prepared',task=task,case=case,classes=list(model.classes),identity=identity,
        selection_sha256=sha(output/'visual_train_selection.json'),cases={'causal-kernel':entry},cache_proof_sha256=sha(cache),
        human_data_included=False,wang_simulated=False,snn_training=False,test_training=False,
        method='Causal cumulative first-spike kernel; nonnegative signed class evidence, not classifier probabilities',
        normalization='Frozen positive95percentile cleanTRAIN; no per-image/noise normalization',
        ordered_bins=30,spatial_pooling=model.representation,code_sha256=sha(__file__))
    write(output/'manifest.json',manifest)
    PairedLearningEvidenceCapsule(output,sha(output/'manifest.json'),task,identity['checkpoint_sha256'])
    write(output/'preparation.json',dict(status='prepared_not_submitted',manifest_sha256=sha(output/'manifest.json'),
        original_TEST_images_unchanged=True,all_evidence_independently_reconstructed=True,case=case,task=task,
        SNN_and_threshold_identity_explicit=True,human_data_used=False,goal_complete=False))
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('review','cache','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=prepare(a.review,a.cache,a.output);print(json.dumps({k:r[k] for k in ('status','task','case')}))
