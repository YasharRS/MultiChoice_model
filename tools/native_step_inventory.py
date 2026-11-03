"""Private input provenance and explicit numerical human-TRAIN head replay."""
from pathlib import Path
import numpy as np
from behavioral.pilot.common import read,sha
from tools.drive_time_native_inventory import PrivateSourceInventory

ADDITIONS=('bridge/human_bridge_capsule.py','behavioral/research/human_bridge_plan.py',
    'behavioral/research/human_bridge_gpu.py','bridge/drive_time_capsule.py',
    'behavioral/research/drive_time_native_plan.py','behavioral/research/drive_time_native_gpu.py',
    'bridge/native_step_capsule.py','behavioral/research/native_step_plan.py',
    'behavioral/research/native_step_gpu.py')


def bound(spec):
    if sha(spec['path'])!=spec['sha256']:raise ValueError('Bound CPU provenance changed')
    return read(spec['path'])


def verify_evidence(job,capsule):
    from tools.collect_locked_full_pilot import sensory_reconstruction
    parents=read(job['reference_R10_jobs']);parent=next(j for j in parents['jobs'] if j['tasks']==job['tasks'] and j['native_plan']['coverage']['shard_index']==0)
    original=sensory_reconstruction(parent,capsule.base)
    design=job['human_bridge_design'];review=bound(design['TRAIN_review'])
    if review['status']!='verified' or review['algebraic_fits_checked']!=100 or review['outer_held_scoring']:
        raise ValueError('Independent original ownTRAIN residual review required')
    inputs=bound(review['inputs']);task=job['tasks'][0];source=bound(inputs['tasks'][task]);features=source['features']
    if not review['tasks'][task]['native_promotion_proxy_gate']:raise ValueError('CPU proxy gate not met')
    if sha(features['phi']['path'])!=features['phi']['sha256']:raise ValueError('Frozen causal features changed')
    phi=np.load(features['phi']['path'],mmap_mode='r',allow_pickle=False);checked=[]
    for name,c in capsule.human_contexts.items():
        record=next(r for r in review['records'] if r['task']==task and r['context']==c['context'])
        if not record['proxy_qualified']:raise ValueError('Unqualified head transported')
        fitted=bound(record['TRAIN_result']);head=fitted['final']['head'];direction=fitted['final']['direction']
        if sha(head['path'])!=head['sha256'] or sha(direction['path'])!=direction['sha256']:raise ValueError('Reviewed head/direction changed')
        with np.load(direction['path'],allow_pickle=False) as a:d=a['direction'].copy()
        np.testing.assert_array_equal(d,np.load(capsule.bound(c['direction_path'],c['direction_sha256']),allow_pickle=False))
        if c['gamma'] not in (.25,.5) or c['parent_gamma1_head_sha256']!=head['sha256']:raise ValueError('Wrong registered amplitude or parent head')
        priorref=features['prior']
        if sha(priorref['path'])!=priorref['sha256']:raise ValueError('Original visual head changed')
        prior=np.load(priorref['path'],allow_pickle=False);raw=prior+c['gamma']*features['baseline_scale95']*d
        expected=raw*(np.linalg.norm(prior)/np.linalg.norm(raw))
        w=np.load(capsule.bound(c['head_path'],c['mapping_sha256']),allow_pickle=False)
        np.testing.assert_allclose(w,expected,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(np.maximum(phi@w,0.),capsule.arrays[name]['test_noisy'])
        proof=fitted['TRAIN_proof']
        if (c['ownTRAIN_signature_sha256']!=proof['original_ownTRAIN_signature']
                or c['pilot_TRAIN_signature_sha256']!=proof['pilot_TRAIN_signature']
                or c['allowed_TRAIN_source_ids']!=proof['source_ids']
                or c['positive_scale95']!=features['baseline_scale95']
                or capsule.gain_hz(name,1.)!=40./features['baseline_scale95']):
            raise ValueError('OwnTRAIN origin or original q95 changed')
        checked.append(name)
    expected=design['tasks'][task]['registered_step_heads']
    if len(checked)!=expected:raise ValueError('Only the declared qualified bank may transport')
    return dict(status='verified',original_visual_evidence=original,contexts=checked,
        actual_evidence_recomputed=True,held_human_target_files_read=False,
        static_original_visual_scale95=features['baseline_scale95'],human_supervision_used=True,
        numerical_connector_learning_is_STDP=False,diagnostic_probabilities_used_as_input=False)
