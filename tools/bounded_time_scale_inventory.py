"""Retained qualified evidence plus explicit additional validation/driver files."""
from copy import deepcopy
from tools.native_aware_inventory import (
    ADDITIONS as PREVIOUS_ADDITIONS,CODE_ADDITIONS as PREVIOUS_CODE,
    DATA_ADDITIONS as PREVIOUS_DATA,PrivateSourceInventory,
    verify_evidence as verify_qualified_evidence,
)
from behavioral.research.bounded_time_scale_validation import parameter_cases

NEW_CODE=('behavioral/research/bounded_time_scale_plan.py',
          'behavioral/research/bounded_time_scale_gpu.py',
          'behavioral/research/bounded_time_scale_native_validation.py',
          'behavioral/research/bounded_time_scale_validation.py')
TIME_FILES=tuple('validation_evidence/time_scale/'+n for n in
    ('report.json','fixture.npz',*(name+'.npz' for name in parameter_cases())))
CODE_ADDITIONS=PREVIOUS_CODE+NEW_CODE
DATA_ADDITIONS=PREVIOUS_DATA+TIME_FILES
ADDITIONS=PREVIOUS_ADDITIONS+NEW_CODE+TIME_FILES


def verify_evidence(job,capsule):
    original=deepcopy(job)
    original['native_aware_design']=job['qualified_parent_input_design']
    proof=verify_qualified_evidence(original,capsule)
    return dict(proof,fixed_qualified_link_for_intrinsic_study=True,
                original_qualified_input_design_reused=True,new_bridge_training=False)
