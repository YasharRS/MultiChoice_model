"""Separate source/identity contract; retain every original physical proof."""
from behavioral.research.goal32_native_objective import NATIVE_SOURCES

BANK_SCHEMA='verified_class_shared_coupling_full_noisy_R1_v33'
SOURCE_CONTRACT=tuple(dict.fromkeys((*NATIVE_SOURCES,
    'bridge/class_shared_coupling_capsule.py',
    'behavioral/research/goal33_shared_coupling.py',
    'behavioral/research/class_shared_coupling_plan.py',
    'behavioral/research/class_shared_coupling_input.py',
    'behavioral/research/class_shared_coupling_gpu.py',
    'behavioral/research/class_shared_coupling_validation.py',
    'behavioral/research/class_shared_coupling_contract.py',
    'tools/class_shared_coupling_source.py',
    'tools/collect_class_shared_coupling.py')))
