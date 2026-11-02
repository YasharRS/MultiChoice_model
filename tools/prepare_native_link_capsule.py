"""Package independently reviewed K4 heads; never package human targets."""
from __future__ import annotations
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
import argparse,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from bridge.native_link_capsule import NativeLinkEvidenceCapsule,LEARNING
from tools.kaggle_parallel_vision import write_json


def binding(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def bound(spec):
    if binding(spec['path'])!=spec:raise ValueError('Reviewed source changed: '+spec['path'])
    return read(spec['path'])


def prepare(registration,output):
    registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Do not overwrite a transport preparation')
    reg=read(registration);seal=bound(reg['basis'])
    if (reg['task']!='4class' or seal['status']!='verified_CPU_surrogate_only_native_unverified'
            or seal['source_gates']!=5 or seal['subject_gates']!=5 or seal['actual_new_native_paths']!=0):
        raise ValueError('Exact independently qualified source/subject heads required')
    source_review=bound(seal['source_review']);subject_review=bound(seal['subject_review'])
    source_reg=bound(source_review['registration']);plan=bound(source_reg['feature_plan']);f=plan['features']
    if source_review['status']!=subject_review['status'] or source_review['status']!='verified':raise ValueError('Independent reviews required')
    for key in ('phi','clean_phi','prior','fixed_basis_manifest','fixed_visual_mapping'):
        if binding(f[key]['path'])!=f[key]:raise ValueError('Frozen feature provenance changed')
    original=Path(f['fixed_basis_manifest']['path']);base_manifest=read(original)
    if f['case_identity']['checkpoint_sha256']!=seal['checkpoint_sha256']:raise ValueError('Wrong frozen SNN checkpoint')
    phi=np.load(f['phi']['path'],mmap_mode='r');clean=np.load(f['clean_phi']['path'],mmap_mode='r')
    output.mkdir(parents=True);human=output/'human_evidence';human.mkdir()
    m=dict(schema='human_TRAIN_supervised_spike_evidence_v1',task='4class',classes=f['classes'],identity=f['case_identity'],
        reference_directory='evidence_inputs',reference_manifest_sha256=sha(original),contexts={},human_supervision_used=True,
        raw_human_records_included=False,human_response_targets_included=False,SNN_training=False,
        scope='Presented noisy stimuli; fold-specific human TRAIN supervision, not untouched visual TEST.',
        head_learning_method=LEARNING,surrogate_probabilities_are_sensory_input=False,native_input_transform='raw_rectified_evidence',
        independent_source_TRAIN_review_sha256=seal['source_review']['sha256'],independent_subject_TRAIN_review_sha256=seal['subject_review']['sha256'])
    for review,group in ((source_review,'source'),(subject_review,'subject')):
        result=bound(review['fitted_result'])
        for checked in review['contexts']:
            name=checked['name'];item=next(c for c in result['contexts'] if c['name']==name)
            if not checked['ownTRAIN_gate_qualified'] or not item['ownTRAIN_gate_qualified'] or item['status']!='converged':raise ValueError('Unqualified head')
            for key in ('model','evidence'):
                if binding(item[key]['path'])!=item[key]:raise ValueError('Reviewed payload changed')
            with np.load(item['model']['path']) as z:w=z['weights'].copy()
            with np.load(item['evidence']['path']) as z:e=z['evidence'].copy()
            np.testing.assert_allclose(e,np.maximum(phi@w,0),atol=1e-12,rtol=0)
            ce=np.maximum(clean@w,0);scale=float(np.quantile(ce[ce>0],.95))
            if scale!=item['positive_cleanTRAIN_scale95']:raise ValueError('Static cleanTRAIN95 differs')
            folder=human/name;folder.mkdir();np.save(folder/'head.npy',w)
            np.savez_compressed(folder/'evidence.npz',evidence=e,labels=np.array([s['label'] for s in f['samples']]),
                noise=np.array([s['noise_level'] for s in f['samples']]),source_ids=np.array([s['source_id'] for s in f['samples']]))
            m['contexts'][name]=dict(mapping_sha256=sha(folder/'head.npy'),head_path=name+'/head.npy',
                evidence_sha256=sha(folder/'evidence.npz'),evidence_path=name+'/evidence.npz',positive_scale95=scale,
                source_model_sha256=item['model']['sha256'],source_frozen_RFF_mapping_sha256=f['fixed_visual_mapping']['sha256'],
                independently_TRAIN_gate_qualified=True,held_responses_used_for_learning=False,grouping=group,outer_fold=int(name.split('_')[1]),
                ownTRAIN_signature_sha256=item['train_signature'],bias=False,output='relu_causal_linear_head',
                normalized_probabilities_are_sensory_input=False,head_learning_method=LEARNING,surrogate_temperature_used_as_native_parameter=False)
    if list(m['contexts'])!=reg['contexts']:raise ValueError('The registered context list changed')
    write_json(human/'manifest.json',m);shutil.copytree(original.parent,output/'evidence_inputs')
    cap=NativeLinkEvidenceCapsule(human,sha(human/'manifest.json'),'4class',seal['checkpoint_sha256'])
    for name in cap.human_contexts:
        np.testing.assert_array_equal(cap.arrays[name]['test_noisy'],np.maximum(phi@np.load(human/cap.cases[name]['head_path']),0.))
    proof=dict(status='prepared_not_uploaded',registration=binding(registration),seal=reg['basis'],manifest=binding(human/'manifest.json'),
        reference_manifest=binding(output/'evidence_inputs/manifest.json'),contexts=list(m['contexts']),new_native_data_paths=7200,
        raw_human_records_included=False,response_targets_included=False,diagnostic_probabilities_included=False,
        new_SNN_training=False,Wang_simulated=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'preparation.json',proof);return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=prepare(a.registration,a.output);print(json.dumps(dict(status=r['status'],contexts=len(r['contexts']),new_native_data_paths=r['new_native_data_paths'])))
