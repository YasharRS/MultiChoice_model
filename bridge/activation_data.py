"""Load only verified activation TEST arrays, keeping TRAIN selection independent."""
from pathlib import Path
import json
import numpy as np
from .data import sha256


def load_activation_test(proof,task,split,representation='global_sum'):
    proof=Path(proof);report=json.loads(proof.read_text(encoding='utf-8'));entry=report['tasks'][task]
    if report['schema']!='verified_activation_test_features_v1' or report['status']!='verified' or entry['status']!='verified' or report['test_used_for_selection'] or representation not in ('global_sum','regional_sum') or split not in ('test_clean','test_noisy'):raise ValueError('Verified evaluation-only activation TEST required')
    record=entry['splits'][split];samples=Path(record['samples_path'])
    if sha256(samples)!=record['samples_sha256']:raise ValueError('Activation TEST row metadata changed')
    rows=json.loads(samples.read_text(encoding='utf-8'));blocks=[];offset=0
    for chunk in record['chunks']:
        p=Path(chunk['local_path'])
        if sha256(p)!=chunk['sha256'] or chunk['start']!=offset:raise ValueError('Activation TEST feature chunk changed')
        with np.load(p,allow_pickle=False) as a:blocks.append(a[representation].copy())
        offset=chunk['stop']
    if offset!=record['n'] or len(rows)!=record['n']:raise ValueError('Incomplete activation TEST coverage')
    arrays=np.concatenate(blocks)
    if arrays.shape!=(len(rows),30,400,*((3,3) if representation=='regional_sum' else ())):raise ValueError('Activation spatial/time geometry differs')
    return dict(samples=rows,arrays={representation:arrays},classes=entry['classes'],provenance=dict(proof_sha256=sha256(proof),checkpoint_sha256=entry['checkpoint_sha256'],
        parameter_sha256=entry['parameter_sha256'],profile=entry['profile'],activation_settings=entry['activation_settings'],threshold=entry['threshold']))
