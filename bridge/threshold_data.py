"""Torch-free loading of independently verified threshold caches, one setting at a time."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .data import sha256


def load_threshold_cache(proof,task,threshold,split):
    proof=Path(proof);manifest=json.loads(proof.read_text())
    if manifest.get('status')!='verified' or manifest.get('schema')!='verified_frozen_thresholds_v1' or threshold not in manifest['thresholds']:
        raise ValueError('A verified declared threshold is required')
    spec=manifest['tasks'][task]['splits'][split];samples=Path(spec['samples_path'])
    if sha256(samples)!=spec['samples_sha256']:raise ValueError('Threshold sample ordering changed')
    arrays={name:[] for name in ('regional_sum','global_sum')};offset=0;key='t'+f'{threshold:g}'.replace('.','p')+'_'
    for chunk in spec['chunks']:
        path=Path(chunk['local_path'])
        if sha256(path)!=chunk['sha256'] or chunk['start']!=offset:raise ValueError('Threshold chunk changed or coverage differs')
        with np.load(path,allow_pickle=False) as source:
            for name in arrays:arrays[name].append(source[key+name])
        offset=chunk['stop']
    if offset!=spec['n']:raise ValueError('Incomplete threshold split')
    return dict(arrays={name:np.concatenate(values) for name,values in arrays.items()},samples=json.loads(samples.read_text()),
        provenance=dict(task=task,threshold=threshold,proof_sha256=sha256(proof),checkpoint_sha256=manifest['tasks'][task]['checkpoint_sha256'],
            parameter_sha256=manifest['tasks'][task]['parameter_sha256'],profile='v31_reference',snn_training=False))
