"""Replay uploaded evidence from reviewed frozen features, without fitting."""
from pathlib import Path
import numpy as np
from behavioral.pilot.common import read,sha


def verify_evidence(job,capsule):
    from tools.collect_locked_full_pilot import sensory_reconstruction
    original_jobs=read(job['reference_R10_jobs'])
    reference_job=next(j for j in original_jobs['jobs'] if j['tasks']==job['tasks']
        and j['native_plan']['coverage']['shard_index']==0)
    original=sensory_reconstruction(reference_job,capsule.base)
    registration=read(job['human_bridge_registration']['path'])
    spec=registration['independent_TRAIN_review']
    if sha(spec['path'])!=spec['sha256']:raise ValueError('Independent TRAIN review changed')
    review=read(spec['path']);task=job['tasks'][0]
    if review['status']!='verified' or not review['tasks'][task]['ready_for_native_preparation']:
        raise ValueError('Independently eligible TRAIN bank required')
    root=Path(review['fitted_ledger']['path']).parent
    if sha(root/'outer_ledger.json')!=review['fitted_ledger']['sha256']:raise ValueError('Fit ledger changed')
    f=read(root/(task+'_worker_plan.json'))['features']
    for name in ('phi','clean_phi'):
        if sha(f[name]['path'])!=f[name]['sha256']:raise ValueError('Frozen features changed')
    phi=np.load(f['phi']['path'],mmap_mode='r',allow_pickle=False)
    checked=[]
    for name,c in capsule.human_contexts.items():
        record=next(x for x in review['tasks'][task]['contexts'] if x['name']==name)
        if not record.get('ownTRAIN_gate_qualified'):raise ValueError('Unqualified head entered native bank')
        if sha(record['model']['path'])!=record['model']['sha256']:raise ValueError('Reviewed head changed')
        with np.load(record['model']['path'],allow_pickle=False) as z:w=z['weights'].copy()
        np.testing.assert_array_equal(w,np.load(capsule.bound(c['head_path'],c['mapping_sha256']),allow_pickle=False))
        np.testing.assert_allclose(capsule.arrays[name]['test_noisy'],np.maximum(phi@w,0.),atol=1e-12,rtol=0)
        if c['positive_scale95']!=record['positive_cleanTRAIN_scale95']:
            raise ValueError('Reviewed static clean TRAIN scale changed')
        checked.append(name)
    if checked!=registration['contexts']:raise ValueError('Registered head pipeline differs')
    return dict(status='verified',original_visual_evidence=original,contexts=checked,
        actual_evidence_recomputed=True,held_scoring_performed=False,human_supervision_used=True,
        diagnostic_probabilities_used_as_input=False)
