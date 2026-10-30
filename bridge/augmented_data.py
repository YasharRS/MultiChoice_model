"""Hash-checked sparse visual TRAIN matrices; importing never loads Torch."""
from pathlib import Path
import json
from scipy.sparse import load_npz
from .data import sha256


def load_augmented(proof,task,threshold):
    proof=Path(proof);report=json.loads(proof.read_text());entry=report['tasks'][task]
    if report['schema']!='verified_augmented_train_csr_v1' or entry['status']!='verified':raise ValueError('A fully verified TRAIN task is required')
    p=Path(entry['samples_path'])
    if sha256(p)!=entry['samples_sha256']:raise ValueError('TRAIN sample metadata changed')
    rows=json.loads(p.read_text());matrices={}
    for name,spec in entry['designs'][str(float(threshold))].items():
        p=Path(spec['path'])
        if sha256(p)!=spec['sha256']:raise ValueError('Sparse TRAIN matrix changed')
        matrix=load_npz(p)
        if list(matrix.shape)!=spec['shape'] or matrix.nnz!=spec['nnz']:raise ValueError('Sparse TRAIN shape changed')
        matrices[name]=matrix
    if matrices['totals'].shape[0]!=len(rows) or matrices['times'].shape[0]!=len(rows)*30:raise ValueError('TRAIN temporal alignment differs')
    provenance=dict(proof_sha256=sha256(proof),task=task,threshold=float(threshold),representation=entry['representation'],checkpoint_sha256=entry['checkpoint_sha256'],parameter_sha256=entry['parameter_sha256'],source_origin=entry['source_origin'])
    for key in ('profile','activation_settings','reference_kind','activation_selection_sha256'):
        if key in entry:provenance[key]=entry[key]
    return dict(rows=rows,classes=entry['classes'],matrices=matrices,provenance=provenance)
