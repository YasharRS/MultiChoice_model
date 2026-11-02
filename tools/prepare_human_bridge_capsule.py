"""Prepare noisy-stimulus evidence for independently qualified human heads.

No fitting, extraction, upload or notebook submission. No human observations,
target probabilities, individual IDs or diagnostic probability arrays travel.
"""
from __future__ import annotations
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n] = '1'
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule
from tools.kaggle_parallel_vision import write_json


def binding(path):
    return dict(path=str(Path(path).resolve()),sha256=sha(path))


def prepare(review_path, fitted, output, task='3class'):
    review_path, fitted, output = map(lambda p:Path(p).resolve(),(review_path,fitted,output))
    if output.exists():
        raise FileExistsError('Preserve each transport preparation')
    review = read(review_path)
    if (task != '3class' or review['status'] != 'verified'
            or not review['tasks'][task]['ready_for_native_preparation']
            or review['held_evaluation_performed'] or review['own_context_held_outcomes_used']):
        raise ValueError('Independent TRAIN qualification before held evaluation required')
    if review['fitted_ledger'] != binding(fitted/'outer_ledger.json'):
        raise ValueError('Exact independently reviewed head bank required')
    plan = read(fitted/(task+'_worker_plan.json')); f = plan['features']
    original = Path(f['fixed_basis_manifest']['path'])
    if binding(original) != f['fixed_basis_manifest']:
        raise ValueError('Frozen baseline evidence manifest changed')
    result = read(fitted/task/'result.json')
    phi = np.load(f['phi']['path'],mmap_mode='r',allow_pickle=False)
    output.mkdir(parents=True); human = output/'human_evidence';human.mkdir()
    source = read(original)
    capsule = dict(schema='human_TRAIN_supervised_spike_evidence_v1',task=task,
        classes=f['classes'],identity=f['case_identity'],reference_directory='evidence_inputs',
        reference_manifest_sha256=sha(original),contexts={},human_supervision_used=True,
        raw_human_records_included=False,human_response_targets_included=False,SNN_training=False,
        scope='All actually presented noisy stimuli; fold-specific human-TRAIN supervision; not untouched visual TEST.',
        clean_TEST_human_heads_simulated=False,independent_TRAIN_review_sha256=sha(review_path))
    for checked in review['tasks'][task]['contexts']:
        if not checked.get('ownTRAIN_gate_qualified'):
            continue
        name = checked['name']; item = next(c for c in result['contexts'] if c['name'] == name)
        if item['model'] != checked['model'] or item['evidence'] != checked['evidence']:
            raise ValueError('Reviewed local head/evidence changed')
        for key in ('model','evidence'):
            if item[key] != binding(item[key]['path']):
                raise ValueError('Head source hash changed')
        with np.load(item['model']['path'],allow_pickle=False) as z:
            w = z['weights'].copy()
        with np.load(item['evidence']['path'],allow_pickle=False) as z:
            e = z['evidence'].copy()
        np.testing.assert_allclose(e,np.maximum(phi@w,0.),atol=1e-12,rtol=0)
        folder=human/name;folder.mkdir()
        np.save(folder/'head.npy',w)
        np.savez_compressed(folder/'evidence.npz',evidence=e,
            labels=np.array([s['label'] for s in f['samples']]),noise=np.array([s['noise_level'] for s in f['samples']]),
            source_ids=np.array([s['source_id'] for s in f['samples']]))
        capsule['contexts'][name]=dict(mapping_sha256=sha(folder/'head.npy'),head_path=name+'/head.npy',
            evidence_sha256=sha(folder/'evidence.npz'),evidence_path=name+'/evidence.npz',
            positive_scale95=item['clean_visual_TRAIN_positive_scale95'],source_model_sha256=item['model']['sha256'],
            source_frozen_RFF_mapping_sha256=f['fixed_visual_mapping']['sha256'],
            independently_TRAIN_gate_qualified=True,held_responses_used_for_learning=False,
            grouping=item['grouping'],outer_fold=item['fold'],ownTRAIN_signature_sha256=item['train_signature'],
            bias=False,output='relu_causal_linear_head',normalized_probabilities_are_sensory_input=False)
    if set(capsule['contexts']) != {'source_0','source_2','source_3','subject_4'}:
        raise ValueError('Only the independently qualified registered pipeline contexts may travel')
    write_json(human/'manifest.json',capsule)
    # A small same-bundle baseline is shared losslessly, not reclassified as
    # human-trained or overwritten. All original visual-only guards remain.
    import shutil
    shutil.copytree(original.parent,output/'evidence_inputs')
    cap=HumanBridgeEvidenceCapsule(human,sha(human/'manifest.json'),task,source['identity']['checkpoint_sha256'])
    for name in capsule['contexts']:
        np.testing.assert_array_equal(cap.arrays[name]['test_noisy'],np.maximum(phi@np.load(human/capsule['contexts'][name]['head_path']),0.))
    proof=dict(status='prepared_not_uploaded',task=task,manifest=binding(human/'manifest.json'),
        reference_manifest=binding(output/'evidence_inputs/manifest.json'),independent_review=binding(review_path),
        contexts=list(capsule['contexts']),new_native_data_paths=540*len(capsule['contexts']),
        all_evidence_reconstructed_from_reviewed_frozen_features=True,raw_human_records_included=False,
        response_targets_included=False,diagnostic_probabilities_included=False,new_SNN_training=False,
        Wang_simulated=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'preparation.json',proof)
    return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('review','fitted','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=prepare(a.review,a.fitted,a.output)
    print(json.dumps(dict(status=r['status'],contexts=r['contexts'],new_native_data_paths=r['new_native_data_paths'])))
