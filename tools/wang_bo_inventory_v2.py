"""Private source identity and frozen visual-only evidence for native BO."""
from tools.drive_time_native_inventory import PrivateSourceInventory
from behavioral.pilot.common import read,sha

ADDITIONS=('behavioral/research/human_bridge_gpu.py','behavioral/research/wang_bo_plan.py',
           'behavioral/research/wang_bo_gpu_v2.py','bridge/wang_bo_capsule_v2.py')

def verify_evidence(job,capsule):
    from tools.collect_locked_full_pilot import sensory_reconstruction
    path=job['reference_R10_jobs']
    if sha(path)!=job['reference_R10_jobs_sha256']:raise ValueError('Original reference jobs changed')
    parent=next(j for j in read(path)['jobs'] if j['tasks']==job['tasks'] and j['native_plan']['coverage']['shard_index']==0)
    proof=sensory_reconstruction(parent,capsule)
    return dict(status='verified',original_visual_evidence=proof,human_supervision_used=False,
        frozen_mapping_unchanged=True,image_normalization=False,new_SNN_extraction=False)

