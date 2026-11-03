"""Private source lookup and explicitly human-TRAIN evidence reconstruction."""
from tools.drive_time_native_inventory import PrivateSourceInventory
from tools.review_human_native_evidence import verify_evidence

CODE_ADDITIONS=(
 'behavioral/research/human_bridge_gpu.py','behavioral/research/wang_bo_plan.py',
 'behavioral/research/native_critic_wang_plan.py','bridge/wang_bo_capsule_v2.py',
 'bridge/human_bridge_capsule.py','bridge/incumbent_wang_capsule.py',
 'behavioral/research/incumbent_wang_plan.py','behavioral/research/incumbent_wang_gpu.py',
 'behavioral/research/incumbent_wang_validation.py',
)
HEAD_ADDITIONS=('human_evidence/manifest.json','human_evidence/source_0/head.npy','human_evidence/source_0/evidence.npz')
ADDITIONS=CODE_ADDITIONS+HEAD_ADDITIONS
