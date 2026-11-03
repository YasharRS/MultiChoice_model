"""Private immutable source and explicit human-prior coupling reconstruction."""
from pathlib import Path
import numpy as np
from behavioral.pilot.common import read,sha
from tools.drive_time_native_inventory import PrivateSourceInventory
from tools.incumbent_wang_inventory import CODE_ADDITIONS as PARENT_CODE,HEAD_ADDITIONS as PARENT_HEAD

CODE_ADDITIONS=PARENT_CODE+('bridge/native_aware_capsule.py',
    'behavioral/research/native_aware_plan.py','behavioral/research/native_aware_gpu.py',
    'behavioral/research/native_aware_validation.py')
COUPLING_ADDITIONS=('coupling_evidence/manifest.json',)+tuple(
    'coupling_evidence/'+case+'/'+name for case in ('coupling_positive','coupling_negative')
    for name in ('head.npy','mixing.npy','evidence.npz'))
DATA_ADDITIONS=PARENT_HEAD+COUPLING_ADDITIONS
ADDITIONS=CODE_ADDITIONS+DATA_ADDITIONS


def verified(spec):
    if sha(spec['path'])!=spec['sha256']:raise ValueError('Bound native-aware evidence provenance changed')
    return read(spec['path'])


def verify_evidence(job,capsule):
    from tools.review_human_native_evidence import verify_evidence as original_human_review
    design=job['native_aware_design'];registration=verified(design['directions_registration'])
    parent=verified(registration['protected_parent_jobs'])['jobs'][0]
    original=original_human_review(parent,capsule)
    plan=verified(registration['feature_plan']);f=plan['features']
    if sha(f['phi']['path'])!=f['phi']['sha256']:raise ValueError('Frozen causal feature basis changed')
    phi=np.load(f['phi']['path'],mmap_mode='r',allow_pickle=False)
    if sha(registration['base_head']['path'])!=registration['base_head']['sha256']:raise ValueError('Protected base head changed')
    base=np.load(registration['base_head']['path'],allow_pickle=False)
    checked=[]
    for name,record in capsule.coupling_manifest['cases'].items():
        root=capsule.root.parent/'coupling_evidence'
        matrix=np.load(root/record['mixing_path'],allow_pickle=False)
        head=np.load(root/record['head_path'],allow_pickle=False)
        np.testing.assert_array_equal(matrix[~np.eye(3,dtype=bool)],record['theta'])
        np.testing.assert_array_equal(head,base@matrix)
        np.testing.assert_array_equal(capsule.arrays[name]['test_noisy'],np.maximum(np.asarray(phi)@head,0.))
        if record['positive_scale95']!=capsule.cases['source_0']['positive_scale95']:raise ValueError('Original global scale changed')
        checked.append(dict(case=name,mapping_sha256=record['head_sha256'],raw_evidence_recomputed=True))
    if {x['case'] for x in checked}!={'coupling_positive','coupling_negative'}:raise ValueError('Undeclared coupling payload')
    return dict(status='verified',original_human_prior=original,coupling_cases=checked,
                human_supervision_used=True,new_supervised_training=False,
                human_targets_loaded=False,diagnostic_probabilities_used_as_input=False)
