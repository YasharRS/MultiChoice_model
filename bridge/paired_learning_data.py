# Separate paired-learning adapter; preserved parent bridge/frozen_case_data.py SHA256 87ab63f71e2d0d5a1e0c2a19b529aff636a05b0b0e0f274db14c5f578a5b1168.
"""Torch-free sparse access to independently verified, matched SNN cases."""
from pathlib import Path
import json
import numpy as np
from scipy import sparse
from .data import sha256


def load_case(proof, case, split, representation):
    proof = Path(proof); manifest = json.loads(proof.read_text())
    if (manifest.get('schema') != 'verified_paired_learning_SNN_cases_v1' or manifest.get('status') != 'verified'
            or case not in ('original', 'physical_initial', 'sg', 'class_stdp') or case not in manifest['cases']
            or split not in ('train_augmented', 'test_clean', 'test_noisy')
            or representation not in ('global_sum', 'global_presence', 'regional_sum')):
        raise ValueError('A verified matched sensory case, split and spike representation are required')
    if (manifest.get('task') != '3class' or manifest.get('classes') != ['cow', 'dog', 'horse']
            or set(manifest['cases']) != {'original', 'physical_initial', 'sg', 'class_stdp'}
            or type(manifest.get('version')) is not int or manifest['version'] != 1
            or any(manifest.get(k) is not False for k in ('snn_training', 'classifier_fitting', 'human_fit_accepted', 'human_data_used'))
            or not all(manifest.get(k) is True for k in ('all_original_TEST_pixels_and_features_match', 'every_case_saw_identical_pixels', 'source_split_disjoint', 'both_GPU_activity_measured'))):
        raise ValueError('Separate four-case learning provenance and preserved TEST reproduction required')
    for name, key in [('jobs_manifest', 'jobs_manifest_sha256'), ('inventory', 'inventory_sha256'), ('input_audit', 'input_audit_sha256')]:
        if sha256(manifest[name]) != manifest[key]:
            raise ValueError('Verified sensory provenance changed: ' + name)
    spec = manifest['splits'][split]; samples = Path(spec['samples_path'])
    if sha256(samples) != spec['samples_sha256']:
        raise ValueError('Verified case sample ordering changed')
    rows = json.loads(samples.read_text()); blocks, positions = [], []
    features = 3600 if representation == 'regional_sum' else 400
    for chunk in manifest['chunks']:
        if sha256(chunk['rows_path']) != chunk['rows_sha256']:
            raise ValueError('Published image/noise chunk metadata changed')
        raw_rows = json.loads(Path(chunk['rows_path']).read_text())
        select = [i for i, row in enumerate(raw_rows) if row['split'] == split]
        if not select:
            continue
        if sha256(chunk['array_path']) != chunk['sha256']:
            raise ValueError('Published first-event array changed')
        with np.load(chunk['array_path'], allow_pickle=False) as a:
            array = a[case + '__' + ('global_sum' if representation == 'global_presence' else representation)][select]
            if representation == 'global_presence':
                array = array > 0
            if array.shape != (len(select), 30, 400, *((3, 3) if representation == 'regional_sum' else ())):
                raise ValueError('Sensory time/channel/region geometry differs')
            blocks.append(sparse.csr_matrix(array.reshape(len(select)*30, features), dtype=np.float64))
        positions.extend(raw_rows[i]['row_index'] for i in select)
    if len(positions) != spec['n'] or sorted(positions) != list(range(spec['n'])):
        raise ValueError('Missing or duplicated case rows')
    order = np.argsort(positions)
    times = sparse.vstack(blocks, format='csr')[(order[:, None]*30 + np.arange(30)).ravel()]
    coo = times.tocoo()
    totals = sparse.csr_matrix((coo.data, (coo.row // 30, coo.col)), shape=(len(rows), features))
    if len(rows) != spec['n'] or [r['row_index'] for r in rows] != list(range(len(rows))):
        raise ValueError('Original case row order changed')
    identity = manifest['cases'][case]
    provenance = dict(identity, case=case, task=manifest['task'], representation=representation,
        proof_sha256=sha256(proof), threshold=identity['model_settings']['conv3_t'],
        activation_settings={key: identity['model_settings'][key] for key in ('conv1_t', 'conv2_t')},
        source_origin=manifest['ref'] + '/1', identical_matched_pixels=True,
        input_audit_sha256=manifest['input_audit_sha256'], no_TEST_selection=True)
    return dict(rows=rows, classes=manifest['classes'], matrices=dict(times=times, totals=totals), provenance=provenance)
