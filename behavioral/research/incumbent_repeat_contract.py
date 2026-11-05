"""Additional repetitions are a separate measurement bank, never new weights."""
from behavioral.research.class_shared_coupling_contract import SOURCE_CONTRACT as OLD
BANK_SCHEMA='verified_incumbent_additional_repeat_bank_v34'
SOURCE_CONTRACT=tuple(dict.fromkeys((*OLD,
    'behavioral/research/incumbent_repeat_plan.py','behavioral/research/incumbent_repeat_input.py',
    'behavioral/research/incumbent_repeat_gpu.py','behavioral/research/incumbent_repeat_validation.py',
    'behavioral/research/incumbent_repeat_contract.py','tools/incumbent_repeat_sources.py',
    'tools/collect_incumbent_repeat.py')))
