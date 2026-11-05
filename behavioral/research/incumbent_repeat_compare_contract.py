"""Separate fixed-a1/a1.5 native repetition provenance; no static-bank alias."""
from behavioral.research.incumbent_repeat_contract import SOURCE_CONTRACT as STATIC
from behavioral.research.incumbent_precision_contract import SOURCE_CONTRACT as PRECISION
BANK_SCHEMA='verified_incumbent_paired_precision_additional_repeat_bank_v34'
SOURCE_CONTRACT=tuple(dict.fromkeys((*STATIC,*PRECISION,
    'behavioral/research/incumbent_repeat_compare_plan.py',
    'behavioral/research/incumbent_repeat_compare_input.py',
    'behavioral/research/incumbent_repeat_compare_gpu.py',
    'behavioral/research/incumbent_repeat_compare_validation.py',
    'behavioral/research/incumbent_repeat_compare_contract.py',
    'tools/incumbent_repeat_compare_sources.py','tools/collect_incumbent_repeat_compare.py',
    'tools/review_incumbent_repeat_compare_nominal.py','behavioral/research/goal32_native_objective.py')))
