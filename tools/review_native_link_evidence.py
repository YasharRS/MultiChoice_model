"""Independent evidence reconstruction for the native-link transport."""
from pathlib import Path
import numpy as np
from behavioral.pilot.common import read,sha


def bound(spec):
    if sha(spec['path'])!=spec['sha256']:raise ValueError('A sealed native-link input changed')
    return read(spec['path'])


def verify_evidence(job,capsule):
    from tools.collect_locked_full_pilot import sensory_reconstruction
    original_jobs=bound(dict(path=job['reference_R10_jobs'],sha256=job['reference_R10_jobs_sha256']))
    parent=next(j for j in original_jobs['jobs'] if j['tasks']==['4class'] and j['native_plan']['coverage']['shard_index']==0)
    original=sensory_reconstruction(parent,capsule.base)
    registration=bound(job['native_link_registration']);seal=bound(registration['basis'])
    if seal['status']!='verified_CPU_surrogate_only_native_unverified':raise ValueError('Wrong TRAIN review seal')
    source_review=bound(seal['source_review']);subject_review=bound(seal['subject_review'])
    source_reg=bound(source_review['registration']);f=bound(source_reg['feature_plan'])['features']
    for name in ('phi','clean_phi'):
        if sha(f[name]['path'])!=f[name]['sha256']:raise ValueError('Frozen spike features changed')
    phi=np.load(f['phi']['path'],mmap_mode='r');clean=np.load(f['clean_phi']['path'],mmap_mode='r');checked=[]
    for review,group in ((source_review,'source'),(subject_review,'subject')):
        if review['status']!='verified':raise ValueError('Independent TRAIN review required')
        result=bound(review['fitted_result'])
        for proof in review['contexts']:
            name=proof['name'];record=capsule.human_contexts[name]
            item=next(c for c in result['contexts'] if c['name']==name)
            if not item['ownTRAIN_gate_qualified'] or not proof['ownTRAIN_gate_qualified']:raise ValueError('Unqualified head uploaded')
            if sha(item['model']['path'])!=item['model']['sha256']:raise ValueError('Reviewed head changed')
            with np.load(item['model']['path']) as z:w=z['weights']
            np.testing.assert_array_equal(w,np.load(capsule.bound(record['head_path'],record['mapping_sha256'])))
            np.testing.assert_allclose(np.maximum(phi@w,0),capsule.arrays[name]['test_noisy'],rtol=0,atol=1e-12)
            ce=np.maximum(clean@w,0);scale=float(np.quantile(ce[ce>0],.95))
            if scale!=record['positive_scale95'] or scale!=item['positive_cleanTRAIN_scale95']:raise ValueError('Static cleanTRAIN95 changed')
            if group!=record['grouping'] or record['ownTRAIN_signature_sha256']!=item['train_signature']:raise ValueError('Fold learning provenance changed')
            checked.append(name)
    if checked!=registration['contexts']:raise ValueError('Registered head bank changed')
    return dict(status='verified',original_visual_evidence=original,contexts=checked,actual_evidence_recomputed=True,
        own_context_held_human_outcomes_used=False,human_supervision_used=True,diagnostic_probabilities_used_as_input=False,
        surrogate_temperature_used_as_native_parameter=False,source_and_subject_TRAIN_seals_checked=True)
