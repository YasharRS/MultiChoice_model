"""New physical intervention: separate provenance from connector-only scores."""
from behavioral.research.class_shared_coupling_contract import SOURCE_CONTRACT as OLD
BANK_SCHEMA='verified_incumbent_precision_full_noisy_R1_v34'
SOURCE_CONTRACT=tuple(dict.fromkeys((*OLD,
    'behavioral/research/incumbent_precision_plan.py',
    'behavioral/research/incumbent_precision_input.py',
    'behavioral/research/incumbent_precision_gpu.py',
    'behavioral/research/incumbent_precision_validation.py',
    'behavioral/research/incumbent_precision_contract.py',
    'tools/incumbent_precision_sources.py','tools/collect_incumbent_precision.py')))
