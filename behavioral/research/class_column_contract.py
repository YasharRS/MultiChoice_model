"""Typed provenance contract for the new K3 subsetR3 intervention family."""
from behavioral.research.class_shared_coupling_contract import SOURCE_CONTRACT as PARENT

BANK_SCHEMA = 'verified_K3_class_column_pilot_repeat_shards_native_bank_v35'
SOURCE_CONTRACT = tuple(dict.fromkeys((*PARENT,
    'behavioral/research/class_column_transfer.py',
    'bridge/class_column_capsule.py',
    'behavioral/research/class_column_plan.py',
    'behavioral/research/class_column_input.py',
    'behavioral/research/class_column_gpu.py',
    'behavioral/research/class_column_validation.py',
    'behavioral/research/class_column_contract.py',
    'tools/class_column_sources.py',
    'tools/collect_class_column_native.py')))
